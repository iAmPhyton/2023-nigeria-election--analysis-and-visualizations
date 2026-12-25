"""
Compositional Four-Party Vote-Share Modeling & Residual Diagnostics Pipeline.

Note on data granularity in this workspace:
  No polling-unit-level CSV with per-PU registered voters, venue, and OCR flags
  is currently stored locally. The finest vote-bearing dataset available is the
  Mundx Analytics 774-LGA rollup (data_raw/mundx_map/lgas.json), enriched with:
    - Exact ward counts per LGA (data_raw/mundx_map/wards-index.json)
    - True LGA polygon area & PU density/km^2 (data_raw/geo/nigeria_adm2.geojson)
    - State-level 2023/2026 registered voters & growth (data_clean/voter_register_growth_t1.csv)
    - State-level OCR review & coverage metrics (data_raw/mundx/coverage.json)

  When `catboost` is installed, the pipeline trains a CatBoostClassifier
  (MultiClass softmax) on exact fractional party vote weights. Otherwise, it
  uses XGBoost (multi:softprob) with the identical weighted multinomial
  cross-entropy formulation so every predicted vector sums strictly to 1.0.
"""
from __future__ import annotations

import json
import os
import re
from difflib import get_close_matches
from typing import Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder

try:
    from catboost import CatBoostClassifier
    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False

import xgboost as xgb

# ─────────────────────────────────────────────────────────────────────────────
# Constants & Configuration
# ─────────────────────────────────────────────────────────────────────────────
PARTIES = ["APC", "PDP", "LP", "NNPP"]
PARTY_COLS = ["apc", "pdp", "lp", "nnpp"]
PARTY_COLORS = {
    "APC": "#15803D",
    "PDP": "#DC2626",
    "LP": "#2563EB",
    "NNPP": "#D97706",
}
ZONE_MAP = {
    "BENUE": "North Central", "KOGI": "North Central", "KWARA": "North Central",
    "NASARAWA": "North Central", "NIGER": "North Central", "PLATEAU": "North Central", "FCT": "North Central",
    "ADAMAWA": "North East", "BAUCHI": "North East", "BORNO": "North East",
    "GOMBE": "North East", "TARABA": "North East", "YOBE": "North East",
    "JIGAWA": "North West", "KADUNA": "North West", "KANO": "North West",
    "KATSINA": "North West", "KEBBI": "North West", "SOKOTO": "North West", "ZAMFARA": "North West",
    "ABIA": "South East", "ANAMBRA": "South East", "EBONYI": "South East",
    "ENUGU": "South East", "IMO": "South East",
    "AKWA IBOM": "South South", "BAYELSA": "South South", "CROSS RIVER": "South South",
    "DELTA": "South South", "EDO": "South South", "RIVERS": "South South",
    "EKITI": "South West", "LAGOS": "South West", "OGUN": "South West",
    "ONDO": "South West", "OSUN": "South West", "OYO": "South West",
}

OUTPUT_DIR = "outputs"
OUTPUT_HTML = os.path.join(OUTPUT_DIR, "party_share_residuals.html")
OUTPUT_LGA_CSV = os.path.join(OUTPUT_DIR, "lga_share_residuals.csv")
OUTPUT_STATE_CSV = os.path.join(OUTPUT_DIR, "state_share_residuals.csv")


# ─────────────────────────────────────────────────────────────────────────────
# Utility Helpers
# ─────────────────────────────────────────────────────────────────────────────
def norm_name(s: str) -> str:
    s = str(s).upper().strip()
    s = re.sub(r"[/\-_]", " ", s)
    s = re.sub(r"[^A-Z0-9 ]", "", s)
    s = re.sub(r"\s+", " ", s)
    aliases = {
        "ABUJA FEDERAL CAPITAL TERRITORY": "FCT",
        "FEDERAL CAPITAL TERRITORY": "FCT",
        "NASSARAWA": "NASARAWA",
    }
    return aliases.get(s, s)


def clean_lga_key(s: str) -> str:
    s = norm_name(s)
    for tok in (" MUNICIPAL", " AREA COUNCIL", " LOCAL GOVERNMENT"):
        s = s.replace(tok, "")
    s = s.replace("NORTH EAST", "NORTHEAST").replace("NORTH WEST", "NORTHWEST")
    s = s.replace("SOUTH EAST", "SOUTHEAST").replace("SOUTH WEST", "SOUTHWEST")
    return s.strip()


def clean_num(val) -> float:
    if pd.isna(val):
        return 0.0
    s = str(val).strip().lower().replace(",", "").replace("+", "").replace("%", "")
    return float(s)


def ring_area_km2(ring: list) -> float:
    """Approximate polygon ring area in km^2 via local equirectangular projection."""
    if len(ring) < 3:
        return 0.0
    coords = np.asarray(ring, dtype=float)
    lons, lats = coords[:, 0], coords[:, 1]
    lat0 = np.mean(lats)
    x = lons * 111.32 * np.cos(np.radians(lat0))
    y = lats * 110.57
    return 0.5 * abs(np.dot(x[:-1], y[1:]) - np.dot(x[1:], y[:-1]))


def geom_area_km2(geometry: dict) -> float:
    gtype = geometry.get("type")
    coords = geometry.get("coordinates", [])
    if gtype == "Polygon":
        outer = ring_area_km2(coords[0])
        holes = sum(ring_area_km2(h) for h in coords[1:])
        return max(outer - holes, 0.0)
    if gtype == "MultiPolygon":
        total = 0.0
        for poly in coords:
            outer = ring_area_km2(poly[0])
            holes = sum(ring_area_km2(h) for h in poly[1:])
            total += max(outer - holes, 0.0)
        return total
    return 0.0


# ─────────────────────────────────────────────────────────────────────────────
# 1. Data Loading, Enrichment & Compositional Validation
# ─────────────────────────────────────────────────────────────────────────────
def load_and_enrich_data() -> pd.DataFrame:
    """Load Mundx 774-LGA rollup and enrich with ward, voter-register, OCR, and area data."""
    df_lga = pd.DataFrame(json.load(open("data_raw/mundx_map/lgas.json", encoding="utf-8")))
    df_lga["state_norm"] = df_lga["state_name"].apply(norm_name)
    df_lga["lga_norm"] = df_lga["lga_name"].apply(norm_name)
    df_lga["zone"] = df_lga["state_norm"].map(ZONE_MAP)

    # Exact ward counts per LGA from wards-index.json
    df_wards = pd.DataFrame(json.load(open("data_raw/mundx_map/wards-index.json", encoding="utf-8")))
    ward_counts = (
        df_wards.groupby(["state_code", "lga_code"], as_index=False)["ward_code"]
        .nunique()
        .rename(columns={"ward_code": "wards_in_lga"})
    )
    df_lga = df_lga.merge(ward_counts, on=["state_code", "lga_code"], how="left")

    # State-level registered voters (2023 & 2026) and growth %
    df_vrg = pd.read_csv("data_clean/voter_register_growth_t1.csv")
    df_vrg["state_norm"] = df_vrg["State / FCT"].apply(norm_name)
    df_vrg["reg_2023_state"] = df_vrg["2023 register"].apply(clean_num)
    df_vrg["reg_2026_state"] = df_vrg["Latest reported"].apply(clean_num)
    df_vrg["reg_growth_pct_state"] = df_vrg["% increase"].apply(clean_num)
    df_lga = df_lga.merge(
        df_vrg[["state_norm", "reg_2023_state", "reg_2026_state", "reg_growth_pct_state"]],
        on="state_norm", how="left",
    )

    # State-level PU totals and OCR completeness from coverage.json
    cov_raw = json.load(open("data_raw/mundx/coverage.json", encoding="utf-8"))
    cov_rows = []
    for sc, d in cov_raw["byState"].items():
        u = max(d["units"], 1)
        cov_rows.append({
            "state_code": sc,
            "state_units_total": d["units"],
            "pres_ocr_rate": d["presidentialImported"] / u,
            "house_ocr_rate": d["houseImported"] / u,
            "senate_ocr_rate": d["senateImported"] / u,
            "assembly_match_rate": d["assemblyMatched"] / u,
        })
    df_lga = df_lga.merge(pd.DataFrame(cov_rows), on="state_code", how="left")

    # Compute state-scaled registered voters proxy for each LGA
    df_lga["state_voters_per_pu"] = df_lga["reg_2023_state"] / df_lga["state_units_total"]
    df_lga["est_reg_voters_lga"] = df_lga["inventory"] * df_lga["state_voters_per_pu"]
    df_lga["pu_share_of_state"] = df_lga["inventory"] / df_lga["state_units_total"]
    df_lga["pus_per_ward"] = df_lga["inventory"] / df_lga["wards_in_lga"].clip(lower=1)

    # Compute true LGA geographic area (km^2) from ADM2 GeoJSON
    adm2 = json.load(open("data_raw/geo/nigeria_adm2.geojson", encoding="utf-8"))
    geo_area = {}
    for feat in adm2["features"]:
        sn = feat["properties"]["shapeName"]
        geo_area[clean_lga_key(sn)] = geom_area_km2(feat["geometry"])

    keys = list(geo_area.keys())
    areas = []
    for _, r in df_lga.iterrows():
        k = clean_lga_key(r["lga_name"])
        a = geo_area.get(k)
        if a is None:
            cm = get_close_matches(k, keys, n=1, cutoff=0.58)
            a = geo_area[cm[0]] if cm else np.nan
        areas.append(a)
    df_lga["lga_area_km2"] = areas
    df_lga["lga_area_km2"] = df_lga["lga_area_km2"].fillna(df_lga.groupby("zone")["lga_area_km2"].transform("median"))
    df_lga["pu_density_per_km2"] = df_lga["inventory"] / df_lga["lga_area_km2"].clip(lower=1.0)
    df_lga["log_pu_density"] = np.log1p(df_lga["pu_density_per_km2"])
    df_lga["log_inventory"] = np.log1p(df_lga["inventory"])
    df_lga["log_area_km2"] = np.log1p(df_lga["lga_area_km2"])

    return df_lga


def validate_and_compute_shares(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Validate denominators strictly, flag & drop zero-vote or unreadable rows
    without imputing them as zeros, and compute compositional shares summing to 1.0.
    """
    df = df.copy()
    df["denom_four_party"] = df[PARTY_COLS].sum(axis=1)
    df["coverage_rate"] = np.where(
        df["inventory"] > 0, df["polling_units_included"] / df["inventory"], np.nan
    )

    valid_mask = (
        df["denom_four_party"].gt(0)
        & df["polling_units_included"].gt(0)
        & df["inventory"].gt(0)
        & df["coverage_rate"].gt(0)
        & df[PARTY_COLS].notna().all(axis=1)
    )

    dropped = df[~valid_mask].copy()
    valid = df[valid_mask].copy().reset_index(drop=True)

    for p, col in zip(PARTIES, PARTY_COLS):
        valid[f"actual_{p}"] = valid[col] / valid["denom_four_party"]

    share_sum = valid[[f"actual_{p}" for p in PARTIES]].sum(axis=1)
    max_dev = float(np.max(np.abs(share_sum - 1.0)))
    assert max_dev < 1e-9, f"Compositional shares do not sum to 1.0 (max dev={max_dev})"

    print(f"Denominator check: {len(valid)} valid rows kept, {len(dropped)} dropped (no zero-imputation).")
    if not dropped.empty:
        print("  Dropped rows:", dropped[["state_name", "lga_name", "four_party", "polling_units_included", "inventory"]].to_dict("records"))
    print(f"Compositional sum assertion passed (max |sum - 1.0| = {max_dev:.2e}).")
    return valid, dropped


# ─────────────────────────────────────────────────────────────────────────────
# 2. Structural Features & GroupKFold Compositional Baseline Model
# ─────────────────────────────────────────────────────────────────────────────
def build_model_features(df: pd.DataFrame) -> Tuple[np.ndarray, pd.DataFrame, list[str]]:
    """Build numeric + one-hot encoded structural metadata features (no raw state ID leakage)."""
    num_cols = [
        "log_inventory",
        "log_area_km2",
        "log_pu_density",
        "wards_in_lga",
        "pus_per_ward",
        "pu_share_of_state",
        "state_voters_per_pu",
        "reg_growth_pct_state",
        "coverage_rate",
        "pres_ocr_rate",
        "house_ocr_rate",
        "senate_ocr_rate",
        "assembly_match_rate",
    ]
    cat_cols = ["zone"]

    enc = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    X_cat = enc.fit_transform(df[cat_cols])
    cat_names = list(enc.get_feature_names_out(cat_cols))

    X_num = df[num_cols].astype(float).values
    X = np.hstack([X_num, X_cat])
    feat_names = num_cols + cat_names
    return X, df[num_cols + cat_cols].copy(), feat_names


def fit_groupkfold_compositional_model(
    df: pd.DataFrame,
    X: np.ndarray,
    n_splits: int = 8,
) -> Tuple[np.ndarray, str]:
    """
    Train GroupKFold (grouped by state_code) multinomial baseline regressor.
    Expands each training LGA into 4 class-labeled rows weighted by exact party
    vote counts so multi-class cross-entropy optimizes true compositional shares
    directly on the probability simplex.
    """
    groups = df["state_code"].values
    gkf = GroupKFold(n_splits=n_splits)
    n_rows = len(df)
    oof_preds = np.zeros((n_rows, len(PARTIES)), dtype=float)
    model_name = "CatBoost MultiClass (softmax)" if HAS_CATBOOST else "XGBoost multi:softprob (softmax)"

    y_votes = df[PARTY_COLS].values.astype(float)

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X, groups=groups), start=1):
        # Expand training rows for exact fractional soft-label optimization
        X_tr_exp = np.repeat(X[tr_idx], len(PARTIES), axis=0)
        y_tr_exp = np.tile(np.arange(len(PARTIES)), len(tr_idx))
        w_tr_exp = y_votes[tr_idx].reshape(-1)
        keep = w_tr_exp > 0
        X_tr_exp, y_tr_exp, w_tr_exp = X_tr_exp[keep], y_tr_exp[keep], w_tr_exp[keep]
        # Normalize weights inside each fold for numerical stability
        w_tr_exp = w_tr_exp / np.mean(w_tr_exp)

        if HAS_CATBOOST:
            clf = CatBoostClassifier(
                loss_function="MultiClass",
                iterations=350,
                depth=5,
                learning_rate=0.05,
                l2_leaf_reg=6.0,
                random_seed=42 + fold,
                verbose=0,
            )
            clf.fit(X_tr_exp, y_tr_exp, sample_weight=w_tr_exp)
            probs = clf.predict_proba(X[va_idx])
        else:
            clf = xgb.XGBClassifier(
                objective="multi:softprob",
                num_class=len(PARTIES),
                n_estimators=220,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.85,
                colsample_bytree=0.85,
                reg_alpha=0.5,
                reg_lambda=3.0,
                random_state=42 + fold,
                eval_metric="mlogloss",
                n_jobs=4,
            )
            clf.fit(X_tr_exp, y_tr_exp, sample_weight=w_tr_exp)
            probs = clf.predict_proba(X[va_idx])

        # Enforce exact simplex sum = 1.0 in float64
        probs = np.clip(probs.astype(np.float64), 1e-6, 1.0)
        probs = probs / probs.sum(axis=1, keepdims=True)
        oof_preds[va_idx] = probs

    # Verify simplex constraint across all OOF rows
    max_dev = float(np.max(np.abs(oof_preds.sum(axis=1) - 1.0)))
    assert max_dev < 1e-9, f"OOF predictions do not sum to 1.0 (max dev={max_dev})"
    print(f"Trained {model_name} with {n_splits}-fold GroupKFold (grouped by state_code).")
    print(f"OOF simplex assertion passed (max |sum - 1.0| = {max_dev:.2e}).")
    return oof_preds, model_name


# ─────────────────────────────────────────────────────────────────────────────
# 3. Out-of-Fold Residual Diagnostics & Outlier Detection
# ─────────────────────────────────────────────────────────────────────────────
def compute_residual_diagnostics(
    df: pd.DataFrame,
    oof_preds: np.ndarray,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Compute residuals, robust MAD z-scores, TVD, and vote-weighted state/zone summaries."""
    out = df.copy()
    for i, p in enumerate(PARTIES):
        out[f"pred_{p}"] = oof_preds[:, i]
        out[f"resid_{p}"] = out[f"actual_{p}"] - out[f"pred_{p}"]
        med = out[f"resid_{p}"].median()
        mad = np.median(np.abs(out[f"resid_{p}"] - med))
        scale = max(1.4826 * mad, 1e-6)
        out[f"z_{p}"] = (out[f"resid_{p}"] - med) / scale

    # Total Variation Distance between actual & predicted 4-party distributions
    resid_mat = out[[f"resid_{p}" for p in PARTIES]].values
    out["tvd"] = 0.5 * np.abs(resid_mat).sum(axis=1)
    out["max_abs_z"] = out[[f"z_{p}" for p in PARTIES]].abs().max(axis=1)
    out["outlier_party"] = out[[f"z_{p}" for p in PARTIES]].abs().idxmax(axis=1).str.replace("z_", "")
    out["is_notable_outlier"] = out["max_abs_z"] >= 2.0
    out["is_extreme_outlier"] = out["max_abs_z"] >= 3.0

    # Metrics (vote-weighted cross-entropy & per-party MAE / RMSE)
    y_actual = out[[f"actual_{p}" for p in PARTIES]].values
    weights = out["denom_four_party"].values
    eps = 1e-9
    p_clip = np.clip(oof_preds, eps, 1.0)
    ce_per_row = -(y_actual * np.log(p_clip)).sum(axis=1)
    metrics = {
        "weighted_logloss": float(np.average(ce_per_row, weights=weights)),
        "mean_tvd_pp": float(out["tvd"].mean() * 100),
        "weighted_tvd_pp": float(np.average(out["tvd"], weights=weights) * 100),
        "n_notable_lgas": int(out["is_notable_outlier"].sum()),
        "n_extreme_lgas": int(out["is_extreme_outlier"].sum()),
        "per_party_mae_pp": {
            p: float(np.average(np.abs(out[f"resid_{p}"]), weights=weights) * 100) for p in PARTIES
        },
        "per_party_rmse_pp": {
            p: float(np.sqrt(np.average(out[f"resid_{p}"] ** 2, weights=weights)) * 100) for p in PARTIES
        },
    }

    # Vote-weighted state / zone aggregation
    def agg_weighted(g: pd.DataFrame) -> pd.Series:
        w = g["denom_four_party"].values
        row = {
            "four_party": g["denom_four_party"].sum(),
            "lga_count": len(g),
            "pu_included": g["polling_units_included"].sum(),
            "pu_inventory": g["inventory"].sum(),
            "coverage_pct": g["polling_units_included"].sum() / max(g["inventory"].sum(), 1) * 100,
            "notable_lga_outliers": int(g["is_notable_outlier"].sum()),
        }
        if "zone" in g.columns:
            row["zone"] = g["zone"].iloc[0]
        for p in PARTIES:
            row[f"actual_{p}"] = np.average(g[f"actual_{p}"], weights=w)
            row[f"pred_{p}"] = np.average(g[f"pred_{p}"], weights=w)
            row[f"resid_{p}"] = row[f"actual_{p}"] - row[f"pred_{p}"]
        row["tvd"] = 0.5 * sum(abs(row[f"resid_{p}"]) for p in PARTIES)
        return pd.Series(row)

    df_state = out.groupby("state_name", as_index=False).apply(agg_weighted, include_groups=False)
    for p in PARTIES:
        med = df_state[f"resid_{p}"].median()
        mad = np.median(np.abs(df_state[f"resid_{p}"] - med))
        scale = max(1.4826 * mad, 1e-6)
        df_state[f"z_{p}"] = (df_state[f"resid_{p}"] - med) / scale
    df_state["max_abs_z"] = df_state[[f"z_{p}" for p in PARTIES]].abs().max(axis=1)
    df_state["outlier_party"] = df_state[[f"z_{p}" for p in PARTIES]].abs().idxmax(axis=1).str.replace("z_", "")
    df_state["is_notable_outlier"] = df_state["max_abs_z"] >= 2.0
    df_state["state_label"] = df_state["state_name"].str.title()

    df_zone = out.groupby("zone", as_index=False).apply(agg_weighted, include_groups=False)
    return out, df_state, df_zone, metrics


# ─────────────────────────────────────────────────────────────────────────────
# 4. Interactive Plotly HTML Visualization
# ─────────────────────────────────────────────────────────────────────────────
def build_interactive_report(
    df_state: pd.DataFrame,
    df_zone: pd.DataFrame,
    metrics: dict,
    model_name: str,
    dropped_count: int,
) -> None:
    """Build multi-panel interactive HTML report saved to outputs/party_share_residuals.html."""
    df_s = df_state.sort_values("tvd", ascending=True).reset_index(drop=True)
    df_z = df_zone.sort_values("tvd", ascending=True).reset_index(drop=True)

    fig = make_subplots(
        rows=2, cols=2,
        specs=[
            [{"colspan": 2, "type": "xy"}, None],
            [{"type": "xy"}, {"type": "ternary"}],
        ],
        row_heights=[0.50, 0.50],
        column_widths=[0.54, 0.46],
        subplot_titles=(
            "Actual vs. Predicted Four-Party Vote Share (Toggle States / Geopolitical Zones)",
            "State Residual Outliers: Actual − Predicted (Percentage Points, Sorted by TVD)",
            "Ternary Comparison: Actual vs. Predicted Baseline (APC / PDP / LP)",
        ),
        vertical_spacing=0.14,
        horizontal_spacing=0.07,
    )

    # Row 1: Stacked bar — States (Actual vs Predicted grouped via interleaved labels)
    state_labels_pair = []
    for _, r in df_s.iterrows():
        state_labels_pair.append(f"{r['state_label']} (Act)")
        state_labels_pair.append(f"{r['state_label']} (Pred)")

    state_trace_ids = []
    for p in PARTIES:
        y_vals = []
        hovers = []
        for _, r in df_s.iterrows():
            flag = " | OUTLIER" if abs(r[f"z_{p}"]) >= 2.0 else ""
            y_vals.append(r[f"actual_{p}"] * 100)
            hovers.append(
                f"<b>{r['state_label']} — Actual {p}{flag}</b><br>"
                f"Actual: {r[f'actual_{p}']*100:.1f}% | Predicted: {r[f'pred_{p}']*100:.1f}%<br>"
                f"Residual: {r[f'resid_{p}']*100:+.1f} pp (z={r[f'z_{p}']:+.2f})<br>"
                f"TVD: {r['tvd']*100:.1f} pp | Coverage: {r['coverage_pct']:.1f}%"
            )
            y_vals.append(r[f"pred_{p}"] * 100)
            hovers.append(
                f"<b>{r['state_label']} — Predicted {p}</b><br>"
                f"Predicted: {r[f'pred_{p}']*100:.1f}% | Actual: {r[f'actual_{p}']*100:.1f}%<br>"
                f"Residual: {r[f'resid_{p}']*100:+.1f} pp | Zone: {r['zone']}"
            )
        state_trace_ids.append(len(fig.data))
        fig.add_trace(go.Bar(
            name=p,
            x=state_labels_pair,
            y=y_vals,
            marker_color=PARTY_COLORS[p],
            hovertext=hovers,
            hovertemplate="%{hovertext}<extra></extra>",
            visible=False,
            legendgroup=p,
        ), row=1, col=1)

    # Row 1 (default visible): Geopolitical Zones (cleaner initial view)
    zone_labels_pair = []
    for _, r in df_z.iterrows():
        zone_labels_pair.append(f"{r['zone']}<br>(Actual)")
        zone_labels_pair.append(f"{r['zone']}<br>(Predicted)")

    zone_trace_ids = []
    for p in PARTIES:
        y_vals = []
        hovers = []
        for _, r in df_z.iterrows():
            y_vals.append(r[f"actual_{p}"] * 100)
            hovers.append(
                f"<b>{r['zone']} — Actual {p}</b><br>"
                f"Actual: {r[f'actual_{p}']*100:.1f}% | Predicted: {r[f'pred_{p}']*100:.1f}%<br>"
                f"Residual: {r[f'resid_{p}']*100:+.1f} pp | TVD: {r['tvd']*100:.1f} pp<br>"
                f"LGAs: {int(r['lga_count'])} | Notable LGA outliers: {int(r['notable_lga_outliers'])}"
            )
            y_vals.append(r[f"pred_{p}"] * 100)
            hovers.append(
                f"<b>{r['zone']} — Predicted {p}</b><br>"
                f"Predicted: {r[f'pred_{p}']*100:.1f}% | Actual: {r[f'actual_{p}']*100:.1f}%<br>"
                f"Four-party votes: {r['four_party']:,.0f}"
            )
        zone_trace_ids.append(len(fig.data))
        fig.add_trace(go.Bar(
            name=p,
            x=zone_labels_pair,
            y=y_vals,
            marker_color=PARTY_COLORS[p],
            hovertext=hovers,
            hovertemplate="%{hovertext}<extra></extra>",
            visible=True,
            legendgroup=p,
            showlegend=False,
        ), row=1, col=1)

    # Row 2, Col 1: Top 18 states by TVD — signed residual bars per party
    df_top = df_s.tail(18)
    resid_trace_ids = []
    for p in PARTIES:
        vals = df_top[f"resid_{p}"] * 100
        hovers = [
            f"<b>{r['state_label']} ({r['zone']}) — {p}</b><br>"
            f"Residual: <b>{r[f'resid_{p}']*100:+.1f} pp</b> (z = {r[f'z_{p}']:+.2f})<br>"
            f"Actual: {r[f'actual_{p}']*100:.1f}% | Predicted: {r[f'pred_{p}']*100:.1f}%<br>"
            f"Flag: {'<b>OUTLIER (|z| >= 2.0)</b>' if abs(r[f'z_{p}']) >= 2.0 else 'Within baseline'}<br>"
            f"TVD: {r['tvd']*100:.1f} pp | Notable LGAs: {int(r['notable_lga_outliers'])}/{int(r['lga_count'])}"
            for _, r in df_top.iterrows()
        ]
        resid_trace_ids.append(len(fig.data))
        fig.add_trace(go.Bar(
            name=f"{p} Resid.",
            x=vals,
            y=df_top["state_label"],
            orientation="h",
            marker_color=PARTY_COLORS[p],
            marker_line_color=["#0F172A" if abs(z) >= 2.0 else "rgba(0,0,0,0)" for z in df_top[f"z_{p}"]],
            marker_line_width=[1.6 if abs(z) >= 2.0 else 0 for z in df_top[f"z_{p}"]],
            hovertext=hovers,
            hovertemplate="%{hovertext}<extra></extra>",
            legendgroup=p,
            showlegend=False,
        ), row=2, col=1)

    # Row 2, Col 2: Ternary Plot (APC / PDP / LP) — Actual (circles) vs Predicted (diamonds)
    tri_act = df_s[["actual_APC", "actual_PDP", "actual_LP"]].sum(axis=1)
    tri_pred = df_s[["pred_APC", "pred_PDP", "pred_LP"]].sum(axis=1)
    tern_trace_ids = []
    tern_trace_ids.append(len(fig.data))
    fig.add_trace(go.Scatterternary(
        a=df_s["actual_APC"] / tri_act * 100,
        b=df_s["actual_PDP"] / tri_act * 100,
        c=df_s["actual_LP"] / tri_act * 100,
        mode="markers+text",
        text=[r["state_label"] if r["is_notable_outlier"] else "" for _, r in df_s.iterrows()],
        textposition="top center",
        textfont=dict(size=9, color="#0F172A"),
        marker=dict(
            size=np.clip(df_s["tvd"] * 120, 7, 26),
            color=[PARTY_COLORS[p] for p in df_s["outlier_party"]],
            line=dict(color="#0F172A", width=[2.0 if f else 0.7 for f in df_s["is_notable_outlier"]]),
            opacity=0.88,
        ),
        hovertext=[
            f"<b>{r['state_label']} (Actual)</b><br>"
            f"APC {r['actual_APC']*100:.1f}% | PDP {r['actual_PDP']*100:.1f}% | LP {r['actual_LP']*100:.1f}% | NNPP {r['actual_NNPP']*100:.1f}%<br>"
            f"Dominant outlier: <b>{r['outlier_party']}</b> (z={r['z_' + r['outlier_party']]:+.2f}) | TVD: {r['tvd']*100:.1f} pp"
            for _, r in df_s.iterrows()
        ],
        hovertemplate="%{hovertext}<extra></extra>",
        name="Actual (sized by TVD)",
    ), row=2, col=2)

    tern_trace_ids.append(len(fig.data))
    fig.add_trace(go.Scatterternary(
        a=df_s["pred_APC"] / tri_pred * 100,
        b=df_s["pred_PDP"] / tri_pred * 100,
        c=df_s["pred_LP"] / tri_pred * 100,
        mode="markers",
        marker=dict(size=6.5, symbol="diamond", color="#475569", opacity=0.65, line=dict(color="white", width=0.5)),
        hovertext=[
            f"<b>{r['state_label']} (Predicted Baseline)</b><br>"
            f"APC {r['pred_APC']*100:.1f}% | PDP {r['pred_PDP']*100:.1f}% | LP {r['pred_LP']*100:.1f}% | NNPP {r['pred_NNPP']*100:.1f}%"
            for _, r in df_s.iterrows()
        ],
        hovertemplate="%{hovertext}<extra></extra>",
        name="Predicted Baseline",
    ), row=2, col=2)

    # Dropdown to toggle Row 1 between Geopolitical Zones and all 37 States
    n_traces = len(fig.data)
    vis_zones = [False] * n_traces
    vis_states = [False] * n_traces
    for i in zone_trace_ids + resid_trace_ids + tern_trace_ids:
        vis_zones[i] = True
    for i in state_trace_ids + resid_trace_ids + tern_trace_ids:
        vis_states[i] = True

    fig.update_layout(
        barmode="relative",
        title=dict(
            text=(
                "<b>Expected vs. Actual Four-Party Vote Shares & Out-of-Fold Residuals</b><br>"
                f"<span style='font-size:12.5px;color:#475569'>"
                f"Model: {model_name} · 8-Fold GroupKFold by State · "
                f"OOF Weighted Log-Loss: {metrics['weighted_logloss']:.3f} · "
                f"Mean TVD: {metrics['mean_tvd_pp']:.1f} pp · "
                f"Notable LGA Outliers (|z|≥2): {metrics['n_notable_lgas']} · Dropped zero-vote rows: {dropped_count}"
                f"</span>"
            ),
            x=0.02, y=0.97, font=dict(size=18, color="#0F172A"),
        ),
        updatemenus=[dict(
            buttons=[
                dict(label="Top Chart: 6 Geopolitical Zones", method="update", args=[{"visible": vis_zones}]),
                dict(label="Top Chart: All 37 States & FCT", method="update", args=[{"visible": vis_states}]),
            ],
            direction="down", showactive=True,
            x=0.02, xanchor="left", y=0.905, yanchor="top",
            bgcolor="white", bordercolor="#CBD5E1", font=dict(size=12),
        )],
        ternary=dict(
            sum=100,
            aaxis=dict(title=dict(text="APC %", font=dict(color=PARTY_COLORS["APC"], size=11)), ticksuffix="%", gridcolor="#CBD5E1"),
            baxis=dict(title=dict(text="PDP %", font=dict(color=PARTY_COLORS["PDP"], size=11)), ticksuffix="%", gridcolor="#CBD5E1"),
            caxis=dict(title=dict(text="LP %", font=dict(color=PARTY_COLORS["LP"], size=11)), ticksuffix="%", gridcolor="#CBD5E1"),
            bgcolor="#F8FAFC",
        ),
        height=1040,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
        margin=dict(l=95, r=30, t=125, b=70),
        legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.04, font=dict(size=11)),
    )
    fig.update_yaxes(title_text="Vote Share (%)", range=[0, 100], ticksuffix="%", row=1, col=1)
    fig.update_xaxes(tickangle=-35, tickfont=dict(size=9.5), row=1, col=1)
    fig.update_xaxes(title_text="Residual (Actual − Predicted, pp)", zeroline=True, zerolinecolor="#0F172A", zerolinewidth=1.4, row=2, col=1)
    fig.update_yaxes(tickfont=dict(size=9.5), row=2, col=1)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    fig.write_html(OUTPUT_HTML, include_plotlyjs="cdn")
    print(f"Saved interactive residuals report to {OUTPUT_HTML}")


# ─────────────────────────────────────────────────────────────────────────────
# Main Entrypoint
# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:
    df_raw = load_and_enrich_data()
    df_valid, df_dropped = validate_and_compute_shares(df_raw)
    X, _, feat_names = build_model_features(df_valid)
    oof_preds, model_name = fit_groupkfold_compositional_model(df_valid, X, n_splits=8)
    df_lga_out, df_state_out, df_zone_out, metrics = compute_residual_diagnostics(df_valid, oof_preds)

    df_lga_out.to_csv(OUTPUT_LGA_CSV, index=False)
    df_state_out.to_csv(OUTPUT_STATE_CSV, index=False)

    print("\n=== OOF MODEL PERFORMANCE (8-FOLD GROUPKFOLD BY STATE) ===")
    print(f"Features ({len(feat_names)}): {', '.join(feat_names)}")
    print(f"Vote-weighted Log-Loss : {metrics['weighted_logloss']:.4f}")
    print(f"Mean TVD (LGAs)        : {metrics['mean_tvd_pp']:.2f} pp")
    print(f"Vote-weighted TVD      : {metrics['weighted_tvd_pp']:.2f} pp")
    print(f"Notable outliers |z|>=2: {metrics['n_notable_lgas']} LGAs | Extreme |z|>=3: {metrics['n_extreme_lgas']} LGAs")
    for p in PARTIES:
        print(f"  {p:4s} -> MAE: {metrics['per_party_mae_pp'][p]:.2f} pp | RMSE: {metrics['per_party_rmse_pp'][p]:.2f} pp")

    print("\n=== TOP 8 STATE OUTLIERS BY TOTAL VARIATION DISTANCE (TVD) ===")
    cols = ["state_label", "zone", "tvd", "outlier_party", "max_abs_z", "coverage_pct"]
    top_s = df_state_out.sort_values("tvd", ascending=False).head(8)[cols].copy()
    top_s["tvd"] = (top_s["tvd"] * 100).round(2)
    top_s["max_abs_z"] = top_s["max_abs_z"].round(2)
    top_s["coverage_pct"] = top_s["coverage_pct"].round(1)
    print(top_s.to_string(index=False))

    build_interactive_report(df_state_out, df_zone_out, metrics, model_name, len(df_dropped))


if __name__ == "__main__":
    main()
