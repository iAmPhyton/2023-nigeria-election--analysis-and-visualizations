"""
Anomaly-Detection & Pareto/Lorenz Vote-Concentration Pipeline.

Data granularity note:
  No individual polling-unit-level CSV with per-PU registered voters, ward
  votes, and per-sheet OCR scores exists in this workspace. The finest
  vote-bearing dataset locally available is the Mundx Analytics 774-LGA rollup
  (data_raw/mundx_map/lgas.json), enriched with:
    - Exact ward counts per LGA (data_raw/mundx_map/wards-index.json)
    - State-level 2023/2026 registered voters & growth (data_clean/voter_register_growth_t1.csv)
    - State-level OCR review/completeness metrics (data_raw/mundx/coverage.json)
    - True LGA polygon area & PU density/km^2 (data_raw/geo/nigeria_adm2.geojson)

  Each LGA is treated as the atomic unit of analysis (`unit_id = state_code-lga_code`),
  with zero-vote units strictly flagged and excluded from scoring rather than imputed.
  The pipeline normalizes votes by both unit count (polling_units_included) and
  registered voters (est_reg_voters_lga) before anomaly scoring so high-volume urban
  LGAs do not automatically dominate tail-risk scores.
"""
from __future__ import annotations

import json
import os
import re
from difflib import get_close_matches
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.optimize import linprog
from scipy.sparse import csc_matrix, hstack as sp_hstack, eye as sp_eye
from scipy.stats import rankdata, spearmanr

try:
    from sklearn.ensemble import IsolationForest as _SkIsolationForest
    from sklearn.linear_model import QuantileRegressor as _SkQuantileRegressor
    from sklearn.model_selection import GroupKFold as _SkGroupKFold
    from sklearn.preprocessing import OneHotEncoder as _SkOneHotEncoder, RobustScaler as _SkRobustScaler, StandardScaler as _SkStandardScaler
    HAS_SKLEARN = True
except (ImportError, OSError):
    HAS_SKLEARN = False


#Pure NumPy/SciPy Exact Implementations (fallback when sklearn DLL blocked)

def _c_factor(n: float) -> float:
    """Average path length of unsuccessful search in a BST (Liu et al., 2008)."""
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0
    h = np.log(n - 1.0) + 0.5772156649015329  #Euler-Mascheroni's constant
    return 2.0 * h - (2.0 * (n - 1.0) / n)


class _PureIsolationTree:
    __slots__ = ("max_depth", "rng", "root")

    def __init__(self, max_depth: int, rng: np.random.Generator):
        self.max_depth = max_depth
        self.rng = rng
        self.root = None

    def _build(self, X: np.ndarray, depth: int):
        n, d = X.shape
        if depth >= self.max_depth or n <= 1:
            return ("leaf", n)
        mins = X.min(axis=0)
        maxs = X.max(axis=0)
        valid_cols = np.where(maxs > mins)[0]
        if len(valid_cols) == 0:
            return ("leaf", n)
        col = int(self.rng.choice(valid_cols))
        thr = float(self.rng.uniform(mins[col], maxs[col]))
        mask = X[:, col] < thr
        return ("node", col, thr, self._build(X[mask], depth + 1), self._build(X[~mask], depth + 1))

    def fit(self, X: np.ndarray) -> None:
        self.root = self._build(X, 0)

    def path_length(self, X: np.ndarray) -> np.ndarray:
        out = np.empty(len(X), dtype=float)
        for i in range(len(X)):
            node = self.root
            depth = 0
            row = X[i]
            while node[0] == "node":
                _, col, thr, left, right = node
                node = left if row[col] < thr else right
                depth += 1
            out[i] = depth + _c_factor(node[1])
        return out


class _PureIsolationForest:
    """Exact Liu, Ting & Zhou (2008) Isolation Forest implemented in NumPy."""

    def __init__(self, n_estimators: int = 400, max_samples: int = 256, random_state: int = 42, **_kwargs):
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.random_state = random_state
        self.trees: List[_PureIsolationTree] = []
        self._c_n = 1.0

    def fit(self, X: np.ndarray) -> "_PureIsolationForest":
        rng = np.random.default_rng(self.random_state)
        n = len(X)
        psi = min(self.max_samples, n)
        max_depth = int(np.ceil(np.log2(max(psi, 2))))
        self._c_n = max(_c_factor(float(psi)), 1e-9)
        self.trees = []
        for _ in range(self.n_estimators):
            idx = rng.choice(n, size=psi, replace=False)
            tree = _PureIsolationTree(max_depth=max_depth, rng=rng)
            tree.fit(X[idx])
            self.trees.append(tree)
        return self

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        avg_h = np.mean([t.path_length(X) for t in self.trees], axis=0)
        #Negative anomaly score so higher = more normal (matches the sklearn API)
        return -(2.0 ** (-avg_h / self._c_n))


class _PureQuantileRegressor:
    """Exact L1-regularized linear quantile regression solved via SciPy HiGHS LP."""

    def __init__(self, quantile: float = 0.95, alpha: float = 0.01, solver: str = "highs"):
        self.quantile = quantile
        self.alpha = alpha
        self.solver = solver
        self.coef_ = None
        self.intercept_ = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_PureQuantileRegressor":
        n, p = X.shape
        tau = self.quantile
        #Variables: [beta_pos(p), beta_neg(p), intercept(1), u(n), v(n)]
        c = np.concatenate([
            np.full(p, self.alpha),
            np.full(p, self.alpha),
            np.array([0.0]),
            np.full(n, tau / n),
            np.full(n, (1.0 - tau) / n),
        ])
        X_sp = csc_matrix(X)
        A_eq = sp_hstack([X_sp, -X_sp, csc_matrix(np.ones((n, 1))), sp_eye(n, format="csc"), -sp_eye(n, format="csc")], format="csc")
        bounds = [(0, None)] * (2 * p) + [(None, None)] + [(0, None)] * (2 * n)
        res = linprog(c, A_eq=A_eq, b_eq=y, bounds=bounds, method=self.solver)
        if not res.success:
            raise RuntimeError(f"HiGHS quantile regression failed: {res.message}")
        sol = res.x
        self.coef_ = sol[:p] - sol[p : 2 * p]
        self.intercept_ = float(sol[2 * p])
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return X @ self.coef_ + self.intercept_


def _iter_groupkfold(n_rows: int, groups: np.ndarray, n_splits: int):
    """Deterministic largest-group-first GroupKFold split generator."""
    uniq, counts = np.unique(groups, return_counts=True)
    order = np.argsort(-counts)
    fold_sizes = np.zeros(n_splits, dtype=int)
    group_to_fold = {}
    for g in uniq[order]:
        f = int(np.argmin(fold_sizes))
        group_to_fold[g] = f
        fold_sizes[f] += int(np.sum(groups == g))
    row_folds = np.array([group_to_fold[g] for g in groups])
    all_idx = np.arange(n_rows)
    for f in range(n_splits):
        va_mask = row_folds == f
        yield all_idx[~va_mask], all_idx[va_mask]


#Constants

PARTIES = ["APC", "PDP", "LP", "NNPP"]
PARTY_COLS = ["apc", "pdp", "lp", "nnpp"]
PARTY_COLORS = {
    "Total": "#0F172A",
    "APC": "#15803D",
    "PDP": "#DC2626",
    "LP": "#2563EB",
    "NNPP": "#D97706",
}
TIER_COLORS = {
    "High-Risk (IF + QR p95)": "#DC2626",
    "IF-Only Tail": "#F59E0B",
    "QR p95-Only": "#7C3AED",
    "Normal": "#94A3B8",
}
TIER_SYMBOLS = {
    "High-Risk (IF + QR p95)": "diamond",
    "IF-Only Tail": "triangle-up",
    "QR p95-Only": "circle-open",
    "Normal": "circle",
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
OUTPUT_CSV = os.path.join(OUTPUT_DIR, "pareto_anomalies.csv")
OUTPUT_HTML = os.path.join(OUTPUT_DIR, "pareto_lorenz_anomalies.html")


#Helper Functions

def norm_name(s: str) -> str:
    s = str(s).upper().strip()
    s = re.sub(r"[/\-_]", " ", s)
    s = re.sub(r"[^A-Z0-9 ]", "", s)
    s = re.sub(r"\s+", " ", s)
    return {
        "ABUJA FEDERAL CAPITAL TERRITORY": "FCT",
        "FEDERAL CAPITAL TERRITORY": "FCT",
        "NASSARAWA": "NASARAWA",
    }.get(s, s)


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
    return float(str(val).strip().lower().replace(",", "").replace("+", "").replace("%", ""))


def ring_area_km2(ring: list) -> float:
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
        return max(ring_area_km2(coords[0]) - sum(ring_area_km2(h) for h in coords[1:]), 0.0)
    if gtype == "MultiPolygon":
        return sum(
            max(ring_area_km2(p[0]) - sum(ring_area_km2(h) for h in p[1:]), 0.0)
            for p in coords
        )
    return 0.0


#Load & Enrich Units

def load_and_enrich_units() -> pd.DataFrame:
    ndc = pd.DataFrame(json.load(open("data_raw/mundx_map/lgas.json", encoding="utf-8")))
    ndc["unit_id"] = ndc["state_code"].astype(str).str.zfill(2) + "-" + ndc["lga_code"].astype(str).str.zfill(2)
    ndc["state_norm"] = ndc["state_name"].apply(norm_name)
    ndc["zone"] = ndc["state_norm"].map(ZONE_MAP)

    #Exact ward counts per LGA from wards-index.json
    ndc_wards = pd.DataFrame(json.load(open("data_raw/mundx_map/wards-index.json", encoding="utf-8")))
    ward_counts = (
        ndc_wards.groupby(["state_code", "lga_code"], as_index=False)["ward_code"]
        .nunique()
        .rename(columns={"ward_code": "wards_in_lga"})
    ) 
    ndc = ndc.merge(ward_counts, on=["state_code", "lga_code"], how="left")
    ndc["wards_in_lga"] = ndc["wards_in_lga"].fillna(0).astype(int)
    ndc["ward_label"] = ndc["wards_in_lga"].apply(lambda n: f"{n} wards (LGA rollup)")

    #State-level registered voters (2023 baseline & 2026 audit)
    ndc_vrg = pd.read_csv("data_clean/voter_register_growth_t1.csv")
    ndc_vrg["state_norm"] = ndc_vrg["State / FCT"].apply(norm_name)
    ndc_vrg["reg_2023_state"] = ndc_vrg["2023 register"].apply(clean_num)
    ndc_vrg["reg_2026_state"] = ndc_vrg["Latest reported"].apply(clean_num)
    ndc_vrg["reg_growth_pct_state"] = ndc_vrg["% increase"].apply(clean_num)
    ndc = ndc.merge(
        ndc_vrg[["state_norm", "reg_2023_state", "reg_2026_state", "reg_growth_pct_state"]],
        on="state_norm", how="left",
    )

    #State-level OCR completeness from coverage.json
    cov = json.load(open("data_raw/mundx/coverage.json", encoding="utf-8"))
    cov_rows = []
    for sc, d in cov["byState"].items():
        u = max(d["units"], 1)
        pres_r = d["presidentialImported"] / u
        house_r = d["houseImported"] / u
        sen_r = d["senateImported"] / u
        cov_rows.append({
            "state_code": sc,
            "state_units_total": d["units"],
            "pres_ocr_rate": pres_r,
            "house_ocr_rate": house_r,
            "senate_ocr_rate": sen_r,
            "ocr_confidence": (pres_r + house_r + sen_r) / 3.0,
        })
    ndc = ndc.merge(pd.DataFrame(cov_rows), on="state_code", how="left")

    #Compute LGA geographic area (km^2) for density normalization
    adm2 = json.load(open("data_raw/geo/nigeria_adm2.geojson", encoding="utf-8"))
    geo_area = {clean_lga_key(f["properties"]["shapeName"]): geom_area_km2(f["geometry"]) for f in adm2["features"]}
    keys = list(geo_area.keys())
    areas = []
    for _, r in ndc.iterrows():
        k = clean_lga_key(r["lga_name"])
        a = geo_area.get(k)
        if a is None:
            cm = get_close_matches(k, keys, n=1, cutoff=0.58)
            a = geo_area[cm[0]] if cm else np.nan
        areas.append(a)
    ndc["lga_area_km2"] = areas
    ndc["lga_area_km2"] = ndc["lga_area_km2"].fillna(ndc.groupby("zone")["lga_area_km2"].transform("median"))

    return ndc


#Normalization & Feature Engineering

def engineer_features(ndc: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    ndc = ndc.copy()
    ndc["votes_cast"] = ndc[PARTY_COLS].sum(axis=1).astype(float)
    ndc["state_voters_per_pu"] = ndc["reg_2023_state"] / ndc["state_units_total"].clip(lower=1)
    ndc["est_reg_voters_lga"] = ndc["inventory"] * ndc["state_voters_per_pu"]
    ndc["coverage_rate"] = np.where(ndc["inventory"] > 0, ndc["polling_units_included"] / ndc["inventory"], np.nan)
    ndc["missing_pu_count"] = ndc["unresolved"].astype(int)
    ndc["pu_density_per_km2"] = ndc["inventory"] / ndc["lga_area_km2"].clip(lower=1.0)
    ndc["log_pu_density"] = np.log1p(ndc["pu_density_per_km2"])
    ndc["pus_per_ward"] = ndc["inventory"] / ndc["wards_in_lga"].clip(lower=1)

    valid_mask = (
        ndc["votes_cast"].gt(0)
        & ndc["polling_units_included"].gt(0)
        & ndc["inventory"].gt(0)
        & ndc["est_reg_voters_lga"].gt(0)
    )
    dropped = ndc[~valid_mask].copy()
    dropped["missing_flags"] = "ZERO_VOTE_OR_INVALID_DENOM"
    dropped["anomaly_tier"] = "EXCLUDED_ZERO_VOTE"

    valid = ndc[valid_mask].copy().reset_index(drop=True)

    #Normalize vote totals by unit count & registered voters before scoring
    valid["votes_per_pu"] = valid["votes_cast"] / valid["polling_units_included"]
    valid["turnout_ratio"] = valid["votes_cast"] / valid["est_reg_voters_lga"]

    for p, col in zip(PARTIES, PARTY_COLS):
        valid[f"{p}_votes"] = valid[col].astype(float)
        valid[f"{p}_share"] = valid[col] / valid["votes_cast"]
        valid[f"{p}_per_pu"] = valid[col] / valid["polling_units_included"]
        valid[f"{p}_per_reg_voter"] = valid[col] / valid["est_reg_voters_lga"]

    #Concentration & median-ratio features
    share_mat = valid[[f"{p}_share" for p in PARTIES]].values
    valid["max_party_share"] = share_mat.max(axis=1)
    valid["hhi"] = (share_mat ** 2).sum(axis=1)

    state_med_vpu = valid.groupby("state_code")["votes_per_pu"].transform("median").clip(lower=1e-6)
    zone_med_vpu = valid.groupby("zone")["votes_per_pu"].transform("median").clip(lower=1e-6)
    #Named lga_median_ratio per requirement (here: LGA votes/PU divided by state median LGA votes/PU)
    valid["lga_median_ratio"] = valid["votes_per_pu"] / state_med_vpu
    valid["zone_median_ratio"] = valid["votes_per_pu"] / zone_med_vpu

    #Explicit missing/OCR quality flags
    def make_flags(r: pd.Series) -> str:
        flags = []
        if r["missing_pu_count"] > 0:
            flags.append(f"UNRESOLVED_PUS({int(r['missing_pu_count'])})")
        if r["ocr_confidence"] < 0.85:
            flags.append("LOW_OCR_CONF")
        if r["coverage_rate"] < 0.95:
            flags.append("LOW_COVERAGE")
        if r["turnout_ratio"] > 0.60:
            flags.append("HIGH_TURNOUT_RATIO")
        if r["max_party_share"] >= 0.90:
            flags.append("DOMINANT_PARTY(>=90%)")
        return "; ".join(flags) if flags else "CLEAN"

    valid["missing_flags"] = valid.apply(make_flags, axis=1)
    return valid, dropped


#GroupKFold Out-of-Fold Isolation Forest & Quantile Regression (p95)

def score_anomalies_oof(ndc: pd.DataFrame, n_splits: int = 8) -> Tuple[pd.DataFrame, dict]:
    """
    Fit Isolation Forest and Quantile Regression (p95 upper bound) strictly
    out-of-fold using GroupKFold grouped by state_code so adjacent LGAs never
    leak spatial signal into validation scoring.
    """
    out = ndc.copy()
    groups = out["state_code"].values

    #Normalized features for Isolation Forest (raw votes_cast intentionally excluded!)
    if_features = [
        "votes_per_pu",
        "turnout_ratio",
        "lga_median_ratio",
        "zone_median_ratio",
        "max_party_share",
        "hhi",
        "ocr_confidence",
        "coverage_rate",
        "log_pu_density",
        "pus_per_ward",
    ]
    X_if_raw = out[if_features].astype(float).values

    #Structural covariates for Quantile Regression (p95 upper bound)
    qr_num_cols = ["log_pu_density", "pus_per_ward", "reg_growth_pct_state", "coverage_rate", "ocr_confidence"]
    if HAS_SKLEARN:
        enc = _SkOneHotEncoder(sparse_output=False, handle_unknown="ignore")
        X_qr_cat = enc.fit_transform(out[["zone"]])
        split_iter = list(_SkGroupKFold(n_splits=n_splits).split(X_if_raw, groups=groups))
    else:
        X_qr_cat = pd.get_dummies(out["zone"], dtype=float).values
        split_iter = list(_iter_groupkfold(len(out), groups, n_splits))

    X_qr_raw = np.hstack([out[qr_num_cols].astype(float).values, X_qr_cat])
    y_turnout = out["turnout_ratio"].astype(float).values
    y_vpu = out["votes_per_pu"].astype(float).values

    n = len(out)
    if_raw_scores = np.zeros(n, dtype=float)
    if_flags = np.zeros(n, dtype=bool)
    qr_p95_turnout = np.zeros(n, dtype=float)
    qr_p95_vpu = np.zeros(n, dtype=float)

    for fold, (tr_idx, va_idx) in enumerate(split_iter, start=1):
        #Model A: Isolation Forest (fit scaler + forest strictly inside training fold)
        if HAS_SKLEARN:
            rs = _SkRobustScaler()
            X_if_tr = rs.fit_transform(X_if_raw[tr_idx])
            X_if_va = rs.transform(X_if_raw[va_idx])
            iso = _SkIsolationForest(
                n_estimators=400, contamination=0.05, max_samples="auto",
                random_state=42 + fold, n_jobs=4,
            )
        else:
            med = np.median(X_if_raw[tr_idx], axis=0)
            q75 = np.percentile(X_if_raw[tr_idx], 75, axis=0)
            q25 = np.percentile(X_if_raw[tr_idx], 25, axis=0)
            iqr = np.where((q75 - q25) > 1e-9, q75 - q25, 1.0)
            X_if_tr = (X_if_raw[tr_idx] - med) / iqr
            X_if_va = (X_if_raw[va_idx] - med) / iqr
            iso = _PureIsolationForest(n_estimators=400, max_samples=256, random_state=42 + fold)

        iso.fit(X_if_tr)
        tr_scores = -iso.score_samples(X_if_tr)
        va_scores = -iso.score_samples(X_if_va)
        #Calibrate 95th percentile anomaly threshold strictly on training fold
        thr = np.percentile(tr_scores, 95)
        if_raw_scores[va_idx] = va_scores
        if_flags[va_idx] = va_scores >= thr

        #Model B: Quantile Regression p95 upper bounds (turnout_ratio & votes_per_pu)
        if HAS_SKLEARN:
            ss = _SkStandardScaler()
            X_qr_tr = ss.fit_transform(X_qr_raw[tr_idx])
            X_qr_va = ss.transform(X_qr_raw[va_idx])
            qr_t = _SkQuantileRegressor(quantile=0.95, alpha=0.01, solver="highs")
            qr_v = _SkQuantileRegressor(quantile=0.95, alpha=0.05, solver="highs")
        else:
            mu = X_qr_raw[tr_idx].mean(axis=0)
            sd = np.where(X_qr_raw[tr_idx].std(axis=0) > 1e-9, X_qr_raw[tr_idx].std(axis=0), 1.0)
            X_qr_tr = (X_qr_raw[tr_idx] - mu) / sd
            X_qr_va = (X_qr_raw[va_idx] - mu) / sd
            qr_t = _PureQuantileRegressor(quantile=0.95, alpha=0.01, solver="highs")
            qr_v = _PureQuantileRegressor(quantile=0.95, alpha=0.05, solver="highs")

        qr_t.fit(X_qr_tr, y_turnout[tr_idx])
        qr_p95_turnout[va_idx] = qr_t.predict(X_qr_va)

        qr_v.fit(X_qr_tr, y_vpu[tr_idx])
        qr_p95_vpu[va_idx] = qr_v.predict(X_qr_va)

    out["if_raw_score"] = if_raw_scores
    out["if_anomaly_score"] = (rankdata(if_raw_scores) / n) * 100.0
    out["if_flag"] = if_flags

    out["qr_p95_turnout"] = np.clip(qr_p95_turnout, 0.01, None)
    out["qr_excess_turnout"] = out["turnout_ratio"] - out["qr_p95_turnout"]
    out["qr_p95_votes_per_pu"] = np.clip(qr_p95_vpu, 1.0, None)
    out["qr_excess_vpu_pct"] = (out["votes_per_pu"] - out["qr_p95_votes_per_pu"]) / out["qr_p95_votes_per_pu"] * 100.0
    out["qr_above_p95_flag"] = (out["turnout_ratio"] > out["qr_p95_turnout"]) | (out["votes_per_pu"] > out["qr_p95_votes_per_pu"])

    qr_rank_pct = (rankdata(np.maximum(out["qr_excess_turnout"], out["qr_excess_vpu_pct"] / 100.0)) / n) * 100.0
    out["tail_risk_score"] = (0.65 * out["if_anomaly_score"] + 0.35 * qr_rank_pct).round(2)

    def tier(r: pd.Series) -> str:
        if r["if_flag"] and r["qr_above_p95_flag"]:
            return "High-Risk (IF + QR p95)"
        if r["if_flag"]:
            return "IF-Only Tail"
        if r["qr_above_p95_flag"]:
            return "QR p95-Only"
        return "Normal"

    out["anomaly_tier"] = out.apply(tier, axis=1)

    #Diagnostic summary comparing IF vs QR p95 & checking normalization bias
    both = int((out["if_flag"] & out["qr_above_p95_flag"]).sum())
    union = int((out["if_flag"] | out["qr_above_p95_flag"]).sum())
    rho_if_qr, _ = spearmanr(out["if_raw_score"], out["qr_excess_turnout"])
    rho_if_rawvol, _ = spearmanr(out["if_raw_score"], out["votes_cast"])
    rho_if_turnout, _ = spearmanr(out["if_raw_score"], out["turnout_ratio"])

    summary = {
        "n_valid": n,
        "n_if": int(out["if_flag"].sum()),
        "n_qr": int(out["qr_above_p95_flag"].sum()),
        "n_both": both,
        "jaccard": both / max(union, 1),
        "spearman_if_vs_qr_excess": float(rho_if_qr),
        "spearman_if_vs_raw_votes": float(rho_if_rawvol),
        "spearman_if_vs_turnout": float(rho_if_turnout),
    }
    return out, summary



#Pareto / Lorenz Concentration Helpers & Interactive Plotly Dashboard

def compute_lorenz(ndc: pd.DataFrame, col: str) -> Tuple[pd.DataFrame, float, int]:
    """Sort descending by `col`, return cumulative % curves and exact 50% crossing."""
    s = ndc.sort_values(col, ascending=False).reset_index(drop=True)
    n = len(s)
    total = float(s[col].sum())
    s["rank"] = np.arange(1, n + 1)
    s["cum_units_pct"] = (s["rank"] / n) * 100.0
    s["cum_votes_pct"] = (s[col].cumsum() / total) * 100.0
    idx50 = int(np.searchsorted(s["cum_votes_pct"].values, 50.0))
    idx50 = min(idx50, n - 1)
    pct50 = float(s.loc[idx50, "cum_units_pct"])
    units50 = int(idx50 + 1)
    return s, pct50, units50


def make_hover(ndc: pd.DataFrame, label: str, col: str) -> List[str]:
    return [
        f"<b>{r['state_name'].title()} — {r['lga_name'].title()}</b><br>"
        f"Unit ID: <b>{r['unit_id']}</b> | {r['ward_label']}<br>"
        f"{label}: <b>{r[col]:,.1f}</b> (Rank #{int(r['rank'])} | Cum: {r['cum_votes_pct']:.1f}%)<br>"
        f"Votes Cast: {r['votes_cast']:,.0f} | Votes/PU: {r['votes_per_pu']:.1f} | Turnout Ratio: {r['turnout_ratio']*100:.1f}%<br>"
        f"State-Median Ratio: {r['lga_median_ratio']:.2f}x | Max Party Share: {r['max_party_share']*100:.1f}%<br>"
        f"IF Anomaly Score: <b>{r['if_anomaly_score']:.1f}/100</b> | Tail-Risk: <b>{r['tail_risk_score']:.1f}/100</b><br>"
        f"QR p95 Turnout Bound: {r['qr_p95_turnout']*100:.1f}% (Excess: {r['qr_excess_turnout']*100:+.1f} pp)<br>"
        f"OCR Conf: {r['ocr_confidence']*100:.1f}% | Coverage: {r['coverage_rate']*100:.1f}%<br>"
        f"Flags: {r['missing_flags']}<br>"
        f"Tier: <b>{r['anomaly_tier']}</b>"
        for _, r in ndc.iterrows()
    ]


def build_interactive_dashboard(ndc: pd.DataFrame, summary: dict, dropped_count: int) -> Dict[str, dict]:
    """Create outputs/pareto_lorenz_anomalies.html with Lorenz curve + comparison panels."""
    series_defs = [
        ("Four-Party Total (Raw Votes Cast)", "votes_cast", "Total", "Votes Cast"),
        ("Four-Party Total (Normalized Votes/PU)", "votes_per_pu", "Total", "Votes/PU"),
        ("APC (Tinubu) — Raw Votes Cast", "APC_votes", "APC", "APC Votes"),
        ("PDP (Atiku) — Raw Votes Cast", "PDP_votes", "PDP", "PDP Votes"),
        ("LP (Obi) — Raw Votes Cast", "LP_votes", "LP", "LP Votes"),
        ("NNPP (Kwankwaso) — Raw Votes Cast", "NNPP_votes", "NNPP", "NNPP Votes"),
    ]

    fig = make_subplots(
        rows=2, cols=2,
        specs=[[{"colspan": 2}, None], [{}, {}]],
        row_heights=[0.57, 0.43],
        column_widths=[0.46, 0.54],
        subplot_titles=(
            "Pareto / Lorenz Curve with Out-of-Fold Anomalous Units Overlaid",
            "% of Units Needed to Generate 50% of Votes (Raw vs. Normalized)",
            "Model Agreement: Isolation Forest Score vs. QR p95 Turnout Excess",
        ),
        vertical_spacing=0.14,
        horizontal_spacing=0.09,
    )

    #Row 1: Curve + anomaly overlay groups for each dropdown view
    view_trace_ids: List[List[int]] = []
    view_annotations: List[dict] = []
    curve_stats: Dict[str, dict] = {}

    #Always-visible equality diagonal
    eq_idx = len(fig.data)
    fig.add_trace(go.Scatter(
        x=[0, 100], y=[0, 100], mode="lines",
        line=dict(dash="dash", color="#94A3B8", width=1.2),
        name="Equality Line", hoverinfo="skip",
    ), row=1, col=1)

    for v_idx, (title_lbl, col, pkey, val_lbl) in enumerate(series_defs):
        s, pct50, u50 = compute_lorenz(ndc, col)
        curve_stats[title_lbl] = {"pct50": round(pct50, 2), "units50": u50}
        is_vis = v_idx == 0
        tids = []

        #Base Lorenz curve (all valid units)
        tids.append(len(fig.data))
        fig.add_trace(go.Scatter(
            x=np.concatenate([[0.0], s["cum_units_pct"].values]),
            y=np.concatenate([[0.0], s["cum_votes_pct"].values]),
            mode="lines",
            line=dict(color=PARTY_COLORS[pkey], width=2.8),
            name=f"{val_lbl} Curve (50% @ {pct50:.1f}%)",
            hoverinfo="skip",
            visible=is_vis,
        ), row=1, col=1)

        #Overlay each anomaly tier distinctly (Normal subtly, anomalies prominently)
        for tier_name in ["QR p95-Only", "IF-Only Tail", "High-Risk (IF + QR p95)"]:
            sub = s[s["anomaly_tier"] == tier_name]
            tids.append(len(fig.data))
            fig.add_trace(go.Scatter(
                x=sub["cum_units_pct"],
                y=sub["cum_votes_pct"],
                mode="markers",
                marker=dict(
                    color=TIER_COLORS[tier_name],
                    symbol=TIER_SYMBOLS[tier_name],
                    size=10 if "High-Risk" in tier_name else 7.5,
                    line=dict(color="white" if "open" not in TIER_SYMBOLS[tier_name] else TIER_COLORS[tier_name], width=1.3),
                    opacity=0.92,
                ),
                name=f"{tier_name} ({len(sub)})",
                hovertext=make_hover(sub, val_lbl, col),
                hovertemplate="%{hovertext}<extra></extra>",
                visible=is_vis,
                showlegend=(v_idx == 0),
                legendgroup=tier_name,
            ), row=1, col=1)

        #Marker exactly at the 50% crossing point
        tids.append(len(fig.data))
        fig.add_trace(go.Scatter(
            x=[pct50], y=[50.0], mode="markers+text",
            marker=dict(color=PARTY_COLORS[pkey], size=12, symbol="star", line=dict(color="white", width=1.2)),
            text=[f"  50% votes @ {pct50:.1f}% ({u50} LGAs)"],
            textposition="bottom right",
            textfont=dict(size=11, color=PARTY_COLORS[pkey]),
            hovertemplate=f"<b>{title_lbl}</b><br>{u50} of {len(ndc)} units ({pct50:.1f}%) generate 50% of votes<extra></extra>",
            visible=is_vis,
            showlegend=False,
        ), row=1, col=1)

        view_trace_ids.append(tids)
        view_annotations.append(title_lbl)

    #Row 1 horizontal 50% reference line
    fig.add_hline(y=50, line_dash="dot", line_color="#475569", line_width=1.2, row=1, col=1)

    #Row 2, Col 1: Raw vs Normalized (% of units for 50% of votes)
    comp_labels = ["Total", "APC", "PDP", "LP", "NNPP"]
    raw_cols = ["votes_cast", "APC_votes", "PDP_votes", "LP_votes", "NNPP_votes"]
    norm_cols = ["votes_per_pu", "APC_per_pu", "PDP_per_pu", "LP_per_pu", "NNPP_per_pu"]
    raw_p50 = [compute_lorenz(ndc, c)[1] for c in raw_cols]
    norm_p50 = [compute_lorenz(ndc, c)[1] for c in norm_cols]

    fixed_ids = [eq_idx]
    fixed_ids.append(len(fig.data))
    fig.add_trace(go.Bar(
        name="Raw Votes Cast", x=comp_labels, y=raw_p50,
        marker_color="#1E293B",
        text=[f"{v:.1f}%" for v in raw_p50], textposition="outside",
        hovertemplate="<b>%{x} (Raw Votes Cast)</b><br>%{y:.1f}% of LGAs generate 50% of votes<extra></extra>",
    ), row=2, col=1)
    fixed_ids.append(len(fig.data))
    fig.add_trace(go.Bar(
        name="Normalized Votes/PU", x=comp_labels, y=norm_p50,
        marker_color="#0D9488",
        text=[f"{v:.1f}%" for v in norm_p50], textposition="outside",
        hovertemplate="<b>%{x} (Normalized Votes/PU)</b><br>%{y:.1f}% of LGAs generate 50% of votes<extra></extra>",
    ), row=2, col=1)

    #Row 2, Col 2: IF Score vs QR p95 Turnout Excess scatter
    for tier_name in ["Normal", "QR p95-Only", "IF-Only Tail", "High-Risk (IF + QR p95)"]:
        sub = ndc[ndc["anomaly_tier"] == tier_name]
        hover_sc = [
            f"<b>{r['state_name'].title()} — {r['lga_name'].title()}</b> ({r['unit_id']})<br>"
            f"IF Score: <b>{r['if_anomaly_score']:.1f}/100</b> | QR Excess: <b>{r['qr_excess_turnout']*100:+.1f} pp</b><br>"
            f"Turnout Ratio: {r['turnout_ratio']*100:.1f}% (p95 bound: {r['qr_p95_turnout']*100:.1f}%)<br>"
            f"Votes/PU: {r['votes_per_pu']:.1f} | State-Median Ratio: {r['lga_median_ratio']:.2f}x<br>"
            f"Flags: {r['missing_flags']} | Tier: <b>{r['anomaly_tier']}</b>"
            for _, r in sub.iterrows()
        ]
        fixed_ids.append(len(fig.data))
        fig.add_trace(go.Scatter(
            x=sub["qr_excess_turnout"] * 100,
            y=sub["if_anomaly_score"],
            mode="markers",
            marker=dict(
                color=TIER_COLORS[tier_name],
                symbol=TIER_SYMBOLS[tier_name],
                size=8 if tier_name != "Normal" else 4.5,
                opacity=0.88 if tier_name != "Normal" else 0.35,
            ),
            hovertext=hover_sc,
            hovertemplate="%{hovertext}<extra></extra>",
            name=tier_name,
            showlegend=False,
        ), row=2, col=2)

    fig.add_vline(x=0, line_dash="dash", line_color="#7C3AED", line_width=1.2, row=2, col=2)
    fig.add_hline(y=95, line_dash="dot", line_color="#F59E0B", line_width=1.1, row=2, col=2)

    #Build dropdown buttons
    n_traces = len(fig.data)
    buttons = []
    for v_idx, (title_lbl, *_) in enumerate(series_defs):
        vis = [False] * n_traces
        for idx in fixed_ids:
            vis[idx] = True
        for idx in view_trace_ids[v_idx]:
            vis[idx] = True
        buttons.append(dict(label=title_lbl, method="update", args=[{"visible": vis}]))

    fig.update_layout(
        barmode="group",
        title=dict(
            text=(
                "<b>Pareto / Lorenz Vote Concentration & Out-of-Fold Anomaly Detection</b><br>"
                f"<span style='font-size:12px;color:#475569'>"
                f"773 valid LGAs (1 zero-vote excluded: Shinkafi, Zamfara) · "
                f"8-Fold GroupKFold by State · IF Flagged: {summary['n_if']} | QR p95: {summary['n_qr']} | "
                f"Both (High-Risk): {summary['n_both']} · Spearman(IF, QR excess) = {summary['spearman_if_vs_qr_excess']:.2f} · "
                f"Spearman(IF, Raw Votes) = {summary['spearman_if_vs_raw_votes']:.2f}"
                f"</span>"
            ),
            x=0.02, y=0.97, font=dict(size=17.5, color="#0F172A"),
        ),
        updatemenus=[dict(
            buttons=buttons, direction="down", showactive=True,
            x=0.02, xanchor="left", y=0.905, yanchor="top",
            bgcolor="white", bordercolor="#CBD5E1", font=dict(size=12),
        )],
        height=980,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
        margin=dict(l=65, r=35, t=125, b=75),
        legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.05, font=dict(size=11)),
    )
    fig.update_xaxes(title_text="% of Valid Units (Ranked Highest → Lowest)", range=[0, 100], ticksuffix="%", row=1, col=1)
    fig.update_yaxes(title_text="Cumulative % of Votes", range=[0, 103], ticksuffix="%", row=1, col=1)
    fig.update_yaxes(title_text="% of Units for 50% of Votes", range=[0, 45], ticksuffix="%", row=2, col=1)
    fig.update_xaxes(title_text="QR p95 Turnout Excess (Actual − p95 Bound, pp)", row=2, col=2)
    fig.update_yaxes(title_text="IF Anomaly Score (0–100)", range=[0, 103], row=2, col=2)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    fig.write_html(OUTPUT_HTML, include_plotlyjs="cdn")
    return curve_stats


#Main Entrypoint >>>

def main() -> None:
    ndc_raw = load_and_enrich_units()
    ndc_valid, ndc_dropped = engineer_features(ndc_raw)
    ndc_scored, summary = score_anomalies_oof(ndc_valid, n_splits=8)
    curve_stats = build_interactive_dashboard(ndc_scored, summary, len(ndc_dropped))

    #Rank anomaly list descending by tail_risk_score, then append excluded zero-vote row(s)
    export_cols = [
        "unit_id", "state_name", "lga_name", "zone", "ward_label", "wards_in_lga",
        "votes_cast", "polling_units_included", "inventory", "unresolved", "coverage_rate",
        "est_reg_voters_lga", "votes_per_pu", "turnout_ratio", "lga_median_ratio",
        "zone_median_ratio", "max_party_share", "hhi", "ocr_confidence",
        "if_raw_score", "if_anomaly_score", "if_flag",
        "qr_p95_turnout", "qr_excess_turnout", "qr_p95_votes_per_pu", "qr_excess_vpu_pct",
        "qr_above_p95_flag", "tail_risk_score", "anomaly_tier", "missing_flags",
        "APC_votes", "PDP_votes", "LP_votes", "NNPP_votes",
    ]
    ndc_export = ndc_scored.sort_values("tail_risk_score", ascending=False)[export_cols].copy()
    if not ndc_dropped.empty:
        drop_aligned = pd.DataFrame(columns=export_cols)
        for c in export_cols:
            if c in ndc_dropped.columns:
                drop_aligned[c] = ndc_dropped[c].values
        ndc_export = pd.concat([ndc_export, drop_aligned], ignore_index=True)

    ndc_export.to_csv(OUTPUT_CSV, index=False)

    print("=== PARETO / LORENZ ANOMALY DETECTION SUMMARY ===")
    print(f"Backend            : {'scikit-learn' if HAS_SKLEARN else 'Exact NumPy/SciPy (IF + HiGHS Quantile LP; sklearn DLL blocked)'}")
    print(f"Valid scored units : {summary['n_valid']} | Excluded zero-vote: {len(ndc_dropped)}")
    if not ndc_dropped.empty:
        print("  Excluded:", ndc_dropped[["unit_id", "state_name", "lga_name", "votes_cast", "polling_units_included"]].to_dict("records"))
    print(f"IF Flagged (OOF 95%): {summary['n_if']} ({summary['n_if']/summary['n_valid']*100:.1f}%)")
    print(f"QR p95 Exceeded     : {summary['n_qr']} ({summary['n_qr']/summary['n_valid']*100:.1f}%)")
    print(f"Both (High-Risk)    : {summary['n_both']} | Jaccard overlap: {summary['jaccard']:.3f}")
    print(f"Spearman(IF, QR excess) : {summary['spearman_if_vs_qr_excess']:+.3f}")
    print(f"Spearman(IF, Turnout)   : {summary['spearman_if_vs_turnout']:+.3f}")
    print(f"Spearman(IF, Raw Votes) : {summary['spearman_if_vs_raw_votes']:+.3f}")

    print("\n=== 50% VOTE CONCENTRATION (UNITS NEEDED) ===")
    for k, v in curve_stats.items():
        print(f"  {k:42s}: {v['pct50']:5.1f}% ({v['units50']:3d} LGAs)")

    print("\n=== TOP 10 TAIL-RISK ANOMALOUS UNITS ===")
    top_cols = ["unit_id", "state_name", "lga_name", "votes_per_pu", "turnout_ratio", "lga_median_ratio", "if_anomaly_score", "qr_excess_turnout", "anomaly_tier"]
    t10 = ndc_export.head(10)[top_cols].copy()
    t10["votes_per_pu"] = t10["votes_per_pu"].round(1)
    t10["turnout_ratio"] = (t10["turnout_ratio"] * 100).round(1)
    t10["lga_median_ratio"] = t10["lga_median_ratio"].round(2)
    t10["if_anomaly_score"] = t10["if_anomaly_score"].round(1)
    t10["qr_excess_turnout"] = (t10["qr_excess_turnout"] * 100).round(1)
    print(t10.to_string(index=False))

    print(f"\nSaved CSV  : {OUTPUT_CSV}")
    print(f"Saved HTML : {OUTPUT_HTML}")


if __name__ == "__main__":
    main() 