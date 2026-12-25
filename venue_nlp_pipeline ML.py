"""
NLP Venue-Name Standardization & Turnout/Leader Analysis Pipeline.

Uses 969 real, messy Nigerian polling-unit venue descriptions sampled directly
from Mundx Analytics' public directory API (data_raw/mundx_pu_sample.csv),
aligned with Mundx's official 15-category national polling-place briefing
(data_clean/polling_place_t0.csv & polling_place_t1.csv).

Outputs:
  - outputs/venue_confusion_matrix.png  (High-DPI confusion matrix plot)
  - outputs/venue_type_analysis.html    (Interactive Plotly grouped bar dashboard)
  - outputs/venue_sample_classified.csv (Audit trail of raw -> cleaned -> predicted labels)
"""
from __future__ import annotations

import os
import re
from typing import Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

OUTPUT_DIR = "outputs"
OUT_CM_PNG = os.path.join(OUTPUT_DIR, "venue_confusion_matrix.png")
OUT_HTML = os.path.join(OUTPUT_DIR, "venue_type_analysis.html")
OUT_AUDIT_CSV = os.path.join(OUTPUT_DIR, "venue_sample_classified.csv")

PARTY_COLORS = {
    "APC": "#15803D",
    "PDP": "#DC2626",
    "LP": "#2563EB",
    "NNPP": "#D97706",
}

#Text Cleaning & Deterministic Regex Weak-Label Bootstrapping

ABBREV_MAP = [
    (r"\b(?:prms|prmises|prems|prims)\b", "premises"),
    (r"\b(?:pri|pry|prim|p)\s*\.?\s*(?=sch|school)", "primary "),
    (r"\b(?:sec|s)\s*\.?\s*(?=sch|school)", "secondary "),
    (r"\bsch\.?\b", "school"),
    (r"\buniv\.?\b", "university"),
    (r"\bpoly\.?\b", "polytechnic"),
    (r"\bcoll\.?\b", "college"),
    (r"\bhosp\.?\b", "hospital"),
    (r"\bdisp\.?\b", "dispensary"),
    (r"\bphc\b", "primary health centre"),
    (r"\bctr\.?\b", "centre"),
    (r"\brds?\.?\b", "road"),
    (r"\bst\.?\b", "street"),
    (r"\bjct\.?\b", "junction"),
    (r"\bung\.?\b", "unguwa"),
    (r"\bmkt\.?\b", "market"),
    (r"\bisl\.?\b", "islamiyya"),
    (r"\bqtrs\.?\b", "quarters"),
    (r"\bcompd\.?\b", "compound"),
]

#Ordered rules aligned with Mundx's polling_place_t2.csv definitions.
#Higher-specificity infrastructure classes appear before generic street/village names.
VENUE_RULES = [
    ("University / polytechnic / college", r"\b(university|polytechnic|college of education|college of agriculture|college)\b"),
    ("Islamiyya / tsangaya",               r"\b(islamiyya|islamiya|tsangaya|madrasa|makaranta)\b"),
    ("Police / barracks",                  r"\b(police|barracks|barrack|army|military|station)\b"),
    ("Mosque",                             r"\b(mosque|masjid|masalaci|masallaci)\b"),
    ("Church",                             r"\b(church|chapel|catholic|anglican|baptist|methodist|pentecostal|assemblies|ecwa|cocin|apostolic)\b"),
    ("Stadium / playground",               r"\b(stadium|playground|play ground|field|pitch)\b"),
    ("Hospital / health centre",           r"\b(hospital|health centre|health center|clinic|dispensary|maternity|asibiti|health post|phc)\b"),
    ("Market",                             r"\b(market|kasuwa|kanti)\b"),
    ("Gate / kofar",                       r"\b(kofar|kofa|gate)\b"),
    ("Hall / palace / court",              r"\b(town hall|council hall|civic hall|community hall|civic centre|social centre|hall|palace|fada|court|secretariat)\b"),
    ("School",                             r"\b(primary school|secondary school|school|lgea|gdss|gss|ggss|nursery|academy|u b e|ube)\b"),
    ("Open space / square",                r"\b(open space|square|roundabout|round about|under tree|tree|junction|transformer)\b"),
    ("Compound / house / quarters",        r"\b(compound|quarters|house|gidan|estate|extension|layout)\b"),
    ("Street / junction / road",           r"\b(street|avenue|crescent|close|lane|road|way)\b"),
]


def clean_venue_text(raw: str) -> str:
    """Normalize messy Nigerian polling-unit strings for TF-IDF & rule matching."""
    s = str(raw).lower().strip()
    #Replacing separators with spaces
    s = re.sub(r"[/\-_,.;:()\[\]'\"]+", " ", s)
    #Removing trailing Roman numerals/numeric polling-point suffixes
    s = re.sub(r"\b(?:[ivxlcdm]{1,5}|\d{1,3})\s*$", "", s.strip())
    #Expanding common Nigerian polling-unit abbreviations
    for pat, repl in ABBREV_MAP:
        s = re.sub(pat, repl, s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def bootstrap_label(cleaned: str) -> str:
    """Assign weak deterministic venue label aligned with Mundx categories."""
    for label, pattern in VENUE_RULES:
        if re.search(pattern, cleaned):
            return label
    return "Village / neighbourhood name"


def clean_num(val) -> float:
    if pd.isna(val):
        return 0.0
    s = str(val).strip().lower().replace(",", "").replace("+", "").replace("%", "")
    if s.endswith("m"):
        return float(s[:-1]) * 1_000_000
    if s.endswith("k"):
        return float(s[:-1]) * 1_000
    return float(s)



#Building & Evaluating TF-IDF (Word + Char N-grams) Balanced Linear Classifier

def build_nlp_pipeline() -> Pipeline:
    features = FeatureUnion([
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)),
    ])
    clf = LogisticRegression(
        class_weight="balanced",
        C=3.5,
        max_iter=1500,
        random_state=42,
    )
    return Pipeline([("tfidf", features), ("clf", clf)])


def save_confusion_matrix_png(cm: np.ndarray, labels: list[str], macro_f1: float, acc: float) -> None:
    """Save crisp, row-normalized + raw-count confusion matrix PNG."""
    cm_f = cm.astype(float)
    row_sums = cm_f.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm_f, row_sums, out=np.zeros_like(cm_f), where=row_sums > 0)
    short_labels = [l.replace(" / ", "/").replace("University/polytechnic/college", "Univ/Poly/Coll")
                     .replace("Hospital/health centre", "Hospital/Clinic")
                     .replace("Village/neighbourhood name", "Village/Nbhd")
                     .replace("Compound/house/quarters", "Compound/Qtrs")
                     .replace("Street/junction/road", "Street/Road")
                     .replace("Open space/square", "Open Space/Sq")
                     .replace("Hall/palace/court", "Hall/Palace")
                     .replace("Stadium/playground", "Stadium/Play")
                     .replace("Islamiyya/tsangaya", "Islamiyya")
                     .replace("Police/barracks", "Police/Bks") for l in labels]

    fig, ax = plt.subplots(figsize=(11.8, 9.2), dpi=200)
    fig.patch.set_facecolor("#FFFFFF")
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto")

    n = len(labels)
    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(short_labels, rotation=40, ha="right", fontsize=8.5, color="#0F172A")
    ax.set_yticklabels(short_labels, fontsize=8.5, color="#0F172A")

    for i in range(n):
        for j in range(n):
            cnt = int(cm[i, j])
            pct = cm_norm[i, j] * 100
            if cnt > 0:
                txt_color = "white" if cm_norm[i, j] > 0.55 else "#0F172A"
                ax.text(j, i, f"{cnt}\n({pct:.0f}%)", ha="center", va="center", fontsize=6.7, color=txt_color, fontweight="bold" if i == j else "normal")

    cbar = fig.colorbar(im, ax=ax, fraction=0.036, pad=0.03)
    cbar.set_label("Row-Normalized Recall", fontsize=9.5, color="#334155")

    ax.set_xlabel("Predicted Venue Category", fontsize=10.5, fontweight="bold", color="#0F172A", labelpad=8)
    ax.set_ylabel("Bootstrapped True Venue Category", fontsize=10.5, fontweight="bold", color="#0F172A", labelpad=8)
    ax.set_title(
        "Polling-Unit Venue NLP Confusion Matrix (Holdout Split)",
        fontsize=13.5, fontweight="bold", color="#0F172A", loc="left", pad=26,
    )
    ax.text(
        0.0, 1.018,
        f"TF-IDF (word 1–2 + char_wb 3–5) + Balanced LogisticRegression · Accuracy: {acc*100:.1f}% · Macro-F1: {macro_f1:.3f} · n = {cm.sum()} holdout PUs",
        transform=ax.transAxes, fontsize=9, color="#475569",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    plt.savefig(OUT_CM_PNG, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved confusion matrix plot -> {OUT_CM_PNG}")


#Interactive Plotly Grouped Bar Dashboard (Validated Venue Categories)

def build_venue_analysis_html(
    ndc_nat: pd.DataFrame,
    class_f1: dict,
    sample_stats: pd.DataFrame,
    macro_f1: float,
    acc: float,
    n_sample: int,
    conf_thresh: float,
) -> None:
    """Pair validated NLP venue buckets with Mundx's official national venue statistics."""
    ndc = ndc_nat.copy()
    ndc["nlp_f1"] = ndc["Place"].map(class_f1).fillna(0.0)
    ndc = ndc.merge(sample_stats, left_on="Place", right_on="pred_label", how="left")
    ndc["sample_hi_conf"] = ndc["sample_hi_conf"].fillna(0).astype(int)
    ndc["mean_conf"] = ndc["mean_conf"].fillna(0.0)
    ndc = ndc.sort_values("PUs", ascending=False).reset_index(drop=True)

    #Filtering to validated/high-confidence categories (F1 >= 0.40 or strong sample support)
    ndc_val = ndc[(ndc["nlp_f1"] >= 0.40) | (ndc["sample_hi_conf"] >= 5)].copy().reset_index(drop=True)
    nat_avg_turnout = float(np.average(ndc_val["Turnout_pct"], weights=ndc_val["PUs"]))

    fig = make_subplots(
        rows=2, cols=2,
        specs=[[{"colspan": 2}, None], [{}, {}]],
        row_heights=[0.56, 0.44],
        column_widths=[0.54, 0.46],
        subplot_titles=(
            "Four-Party Vote Share (%) Across Validated Venue Categories (Toggle Metric)",
            "Average Turnout Proxy (%) vs. Weighted Baseline (Colored by Leading Party)",
            "NLP Validation Quality (Holdout F1) vs. National Polling-Unit Count",
        ),
        vertical_spacing=0.18,
        horizontal_spacing=0.10,
    )

    #Row 1: Grouped bars — Share % (default) & Votes Millions & PU Count
    share_ids, vote_ids = [], []
    for p in ["APC", "PDP", "LP", "NNPP"]:
        share_ids.append(len(fig.data))
        fig.add_trace(go.Bar(
            name=p,
            x=ndc_val["Place"],
            y=ndc_val[f"{p}_pct"],
            marker_color=PARTY_COLORS[p],
            hovertemplate=(
                f"<b>%{{x}}</b><br>{p} Share: <b>%{{y:.1f}}%</b><br>"
                "Leader: %{customdata[0]} | Turnout: %{customdata[1]:.0f}%<br>"
                "National PUs: %{customdata[2]:,} | NLP F1: %{customdata[3]:.2f}"
                "<extra></extra>"
            ),
            customdata=np.stack([ndc_val["Leader"], ndc_val["Turnout_pct"], ndc_val["PUs"], ndc_val["nlp_f1"]], axis=-1),
            visible=True,
            legendgroup=p,
        ), row=1, col=1)

    for p in ["APC", "PDP", "LP", "NNPP"]:
        vote_ids.append(len(fig.data))
        fig.add_trace(go.Bar(
            name=p,
            x=ndc_val["Place"],
            y=ndc_val[f"{p}_v"] / 1_000_000,
            marker_color=PARTY_COLORS[p],
            hovertemplate=(
                f"<b>%{{x}}</b><br>{p} Votes: <b>%{{y:.2f}}M</b><br>"
                "Leader: %{customdata[0]} | Turnout: %{customdata[1]:.0f}%"
                "<extra></extra>"
            ),
            customdata=np.stack([ndc_val["Leader"], ndc_val["Turnout_pct"]], axis=-1),
            visible=False,
            showlegend=False,
            legendgroup=p,
        ), row=1, col=1)

    #Row 2, Col 1: Turnout proxy % colored by leading party
    t_id = len(fig.data)
    fig.add_trace(go.Bar(
        x=ndc_val["Turnout_pct"],
        y=ndc_val["Place"],
        orientation="h",
        marker_color=[PARTY_COLORS.get(lp, "#64748B") for lp in ndc_val["Lead_Party"]],
        text=ndc_val.apply(lambda r: f"{r['Turnout_pct']:.0f}% ({r['Lead_Party']} {int(r['Lead_Pct'])}%)", axis=1),
        textposition="outside",
        hovertemplate="<b>%{y}</b><br>Turnout Proxy: <b>%{x:.0f}%</b><br>Leader: %{customdata[0]}<br>National PUs: %{customdata[1]:,}<extra></extra>",
        customdata=np.stack([ndc_val["Leader"], ndc_val["PUs"]], axis=-1),
        showlegend=False,
    ), row=2, col=1)
    fig.add_vline(
        x=nat_avg_turnout, line_dash="dash", line_color="#0F172A", line_width=1.3, row=2, col=1,
        annotation_text=f"Weighted avg: {nat_avg_turnout:.1f}%", annotation_position="top right",
    )

    #Row 2, Col 2: NLP F1 vs National PU Count (log x)
    q_id = len(fig.data)
    fig.add_trace(go.Scatter(
        x=ndc_val["PUs"],
        y=ndc_val["nlp_f1"],
        mode="markers+text",
        text=ndc_val["Place"].apply(lambda s: s.split("/")[0].strip()),
        textposition="top center",
        textfont=dict(size=8.5, color="#0F172A"),
        marker=dict(
            size=np.clip(ndc_val["sample_hi_conf"] * 0.7, 9, 28),
            color=[PARTY_COLORS.get(lp, "#64748B") for lp in ndc_val["Lead_Party"]],
            line=dict(color="white", width=1.2),
            opacity=0.88,
        ),
        hovertemplate=(
            "<b>%{customdata[0]}</b><br>"
            "National PUs: %{x:,}<br>Holdout F1: <b>%{y:.3f}</b><br>"
            f"High-conf sample PUs (≥{conf_thresh:.2f}): %{{customdata[1]}}<br>"
            "Mean confidence: %{customdata[2]:.1f}%<extra></extra>"
        ),
        customdata=np.stack([ndc_val["Place"], ndc_val["sample_hi_conf"], ndc_val["mean_conf"] * 100], axis=-1),
        showlegend=False,
    ), row=2, col=2)

    #Dropdown toggles in Row 1
    n_t = len(fig.data)
    vis_share = [False] * n_t
    vis_votes = [False] * n_t
    for i in share_ids + [t_id, q_id]:
        vis_share[i] = True
    for i in vote_ids + [t_id, q_id]:
        vis_votes[i] = True

    fig.update_layout(
        barmode="group",
        title=dict(
            text=(
                "<b>Polling-Unit Venue Standardization (NLP) — Turnout & Party Leaders</b><br>"
                f"<span style='font-size:12px;color:#475569'>"
                f"Trained on {n_sample} real Mundx PU names · Accuracy: {acc*100:.1f}% · Macro-F1: {macro_f1:.3f} · "
                f"Showing {len(ndc_val)} validated venue buckets paired with Mundx national 2023 polling-place statistics"
                f"</span>"
            ),
            x=0.02, y=0.97, font=dict(size=17.5, color="#0F172A"),
        ),
        updatemenus=[dict(
            buttons=[
                dict(label="Top Chart: Four-Party Vote Share (%)", method="update",
                     args=[{"visible": vis_share}, {"yaxis.title.text": "Four-Party Vote Share (%)"}]),
                dict(label="Top Chart: Total Votes (Millions)", method="update",
                     args=[{"visible": vis_votes}, {"yaxis.title.text": "Total Votes (Millions)"}]),
            ],
            direction="down", showactive=True,
            x=0.02, xanchor="left", y=0.905, yanchor="top",
            bgcolor="white", bordercolor="#CBD5E1", font=dict(size=12),
        )],
        height=980,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
        margin=dict(l=145, r=40, t=125, b=75),
        legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.04, font=dict(size=11)),
    )
    fig.update_xaxes(tickangle=-30, tickfont=dict(size=9.5), row=1, col=1)
    fig.update_yaxes(title_text="Four-Party Vote Share (%)", row=1, col=1)
    fig.update_xaxes(title_text="Avg Turnout Proxy (%)", range=[0, 42], row=2, col=1)
    fig.update_yaxes(autorange="reversed", tickfont=dict(size=9), row=2, col=1)
    fig.update_xaxes(title_text="National Polling-Unit Count (Log Scale)", type="log", row=2, col=2)
    fig.update_yaxes(title_text="Holdout F1 Score", range=[0, 1.08], row=2, col=2)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    fig.write_html(OUT_HTML, include_plotlyjs="cdn")
    print(f"Saved interactive venue analysis -> {OUT_HTML}")


#Main Entrypoint >>>

def main() -> None:
    ndc = pd.read_csv("data_raw/mundx_pu_sample.csv")
    ndc["clean_name"] = ndc["name"].apply(clean_venue_text)
    ndc["weak_label"] = ndc["clean_name"].apply(bootstrap_label)

    print("=== RAW SAMPLE CLEANING & BOOTSTRAPPED CLASS COUNTS ===")
    print(f"Loaded {len(ndc)} unique real polling-unit names across {ndc['stateName'].nunique()} states.")
    print("\nSample Raw -> Cleaned -> Weak Label:")
    print(ndc[["name", "clean_name", "weak_label"]].head(6).to_string(index=False))
    print("\nBootstrapped Class Distribution:")
    vc = ndc["weak_label"].value_counts()
    print(vc.to_string())

    #Keeping classes with >= 4 examples for stratified train/test splitting
    valid_classes = vc[vc >= 4].index.tolist()
    ndc_model = ndc[ndc["weak_label"].isin(valid_classes)].copy().reset_index(drop=True)
    dropped_rare = len(ndc) - len(ndc_model)
    if dropped_rare > 0:
        print(f"\nExcluded {dropped_rare} ultra-rare rows (<4 samples) from stratified split.")

    X_train, X_test, y_train, y_test, idx_tr, idx_te = train_test_split(
        ndc_model["clean_name"],
        ndc_model["weak_label"],
        ndc_model.index,
        test_size=0.25,
        stratify=ndc_model["weak_label"],
        random_state=42,
    )

    pipe = build_nlp_pipeline()
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    probs_test = pipe.predict_proba(X_test)
    max_prob_test = probs_test.max(axis=1)

    labels_sorted = sorted(valid_classes)
    acc = float((y_test.values == y_pred).mean())
    macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))

    print("\n=== CLASSIFICATION REPORT (25% STRATIFIED HOLDOUT) ===")
    report_txt = classification_report(y_test, y_pred, labels=labels_sorted, digits=3, zero_division=0)
    print(report_txt)

    report_dict = classification_report(y_test, y_pred, labels=labels_sorted, output_dict=True, zero_division=0)
    class_f1 = {lbl: report_dict[lbl]["f1-score"] for lbl in labels_sorted}

    cm = confusion_matrix(y_test, y_pred, labels=labels_sorted)
    save_confusion_matrix_png(cm, labels_sorted, macro_f1, acc)

    #Full-sample predictions + confidence audit trail
    full_probs = pipe.predict_proba(ndc["clean_name"])
    ndc["pred_label"] = pipe.classes_[full_probs.argmax(axis=1)]
    ndc["pred_confidence"] = full_probs.max(axis=1)
    conf_thresh = 0.45
    ndc["is_high_conf"] = ndc["pred_confidence"] >= conf_thresh
    ndc.to_csv(OUT_AUDIT_CSV, index=False)

    print(f"\n=== MANUAL VERIFICATION HOLDOUT SAMPLE (12 rows, conf_thresh={conf_thresh:.2f}) ===")
    audit = ndc_model.loc[idx_te, ["name", "weak_label"]].copy()
    audit["pred_label"] = y_pred
    audit["conf"] = (max_prob_test * 100).round(1)
    audit["match"] = audit["weak_label"] == audit["pred_label"]
    print(audit.sample(min(12, len(audit)), random_state=7).to_string(index=False))

    #High-confidence summary per predicted venue category
    hi = ndc[ndc["is_high_conf"]].copy()
    sample_stats = (
        hi.groupby("pred_label", as_index=False)
        .agg(sample_hi_conf=("code", "count"), mean_conf=("pred_confidence", "mean"))
    )
    print(f"\nHigh-confidence retention (>= {conf_thresh:.2f}): {len(hi)} / {len(ndc)} ({len(hi)/len(ndc)*100:.1f}%)")

    #Load Mundx national 15-category venue stats
    ndc_pp0 = pd.read_csv("data_clean/polling_place_t0.csv")
    ndc_pp1 = pd.read_csv("data_clean/polling_place_t1.csv")
    ndc_nat = pd.concat([ndc_pp0, ndc_pp1], ignore_index=True)
    ndc_nat["PUs"] = ndc_nat["Polling units"].apply(clean_num)
    for p in ["APC", "LP", "PDP", "NNPP"]:
        ndc_nat[f"{p}_v"] = ndc_nat[p].apply(clean_num)
    ndc_nat["Total_v"] = ndc_nat[["APC_v", "LP_v", "PDP_v", "NNPP_v"]].sum(axis=1)
    for p in ["APC", "LP", "PDP", "NNPP"]:
        ndc_nat[f"{p}_pct"] = (ndc_nat[f"{p}_v"] / ndc_nat["Total_v"] * 100).round(1)
    ndc_nat["Turnout_pct"] = ndc_nat["Turnout"].apply(clean_num)
    ndc_nat["Lead_Party"] = ndc_nat["Leader"].apply(lambda s: s.split(",")[0].strip())
    ndc_nat["Lead_Pct"] = ndc_nat["Leader"].apply(lambda s: clean_num(s.split(",")[1]))

    build_venue_analysis_html(ndc_nat, class_f1, sample_stats, macro_f1, acc, len(ndc_model), conf_thresh)


if __name__ == "__main__":
    main() 