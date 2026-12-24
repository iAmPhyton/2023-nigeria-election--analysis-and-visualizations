"""
Nigeria's electoral datasets from Mundx Analytics (2023-2026) and Ekpa et al. (2023).
"""
import json
import os
import re
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from scipy.interpolate import PchipInterpolator

os.makedirs("outputs", exist_ok=True)

#Shared palette & metadata
PARTY_COLORS = {
    "APC": "#15803D",
    "PDP": "#DC2626",
    "LP":  "#2563EB",
    "NNPP": "#D97706",
}
PARTY_FILLS = {
    "APC": "rgba(21, 128, 61, 0.14)",
    "PDP": "rgba(220, 38, 38, 0.14)",
    "LP":  "rgba(37, 99, 235, 0.14)",
    "NNPP": "rgba(217, 119, 6, 0.14)",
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

def clean_num(val):
    if pd.isna(val):
        return 0.0
    s = str(val).strip().lower().replace(",", "").replace("+", "").replace("%", "")
    if s.endswith("m"):
        return float(s[:-1]) * 1_000_000
    if s.endswith("k"):
        return float(s[:-1]) * 1_000
    return float(s)

def norm_name(s):
    s = str(s).upper().strip()
    s = re.sub(r"[/\-_]", " ", s)
    s = re.sub(r"[^A-Z0-9 ]", "", s)
    s = re.sub(r"\s+", " ", s)
    #Common spelling variants between geoBoundaries and INEC/Mundx
    aliases = {
        "ABUJA FEDERAL CAPITAL TERRITORY": "FCT",
        "FEDERAL CAPITAL TERRITORY": "FCT",
        "NASARAWA": "NASARAWA",
        "NASSARAWA": "NASARAWA",
        "AKWA IBOM": "AKWA IBOM",
        "CROSS RIVER": "CROSS RIVER",
    }
    return aliases.get(s, s)

#Loading raw datasets
states_raw = json.load(open("data_raw/mundx_map/states.json", encoding="utf-8"))
lgas_raw = json.load(open("data_raw/mundx_map/lgas.json", encoding="utf-8"))
wards_raw = json.load(open("data_raw/mundx_map/wards-index.json", encoding="utf-8"))
coverage_raw = json.load(open("data_raw/mundx/coverage.json", encoding="utf-8"))
adm1_geo = json.load(open("data_raw/geo/nigeria_adm1.geojson", encoding="utf-8"))
adm2_geo = json.load(open("data_raw/geo/nigeria_adm2.geojson", encoding="utf-8"))

states = pd.DataFrame(states_raw)
states["state_norm"] = states["state_name"].apply(norm_name)
states["zone"] = states["state_norm"].map(ZONE_MAP)
states["coverage_pct"] = (states["polling_units_included"] / states["inventory"] * 100).round(2)
for p in ["apc", "lp", "pdp", "nnpp"]:
    states[f"{p}_pct"] = (states[p] / states["four_party"] * 100).round(2)

#Merging voter register growth (2023 -> 2026)
vrg = pd.read_csv("data_clean/voter_register_growth_t1.csv")
vrg["state_norm"] = vrg["State / FCT"].apply(norm_name)
vrg["reg_2023"] = vrg["2023 register"].apply(clean_num)
vrg["reg_2026"] = vrg["Latest reported"].apply(clean_num)
vrg["net_increase"] = vrg["Net increase"].apply(clean_num)
vrg["pct_increase"] = vrg["% increase"].apply(clean_num)

states = states.merge(
    vrg[["state_norm", "reg_2023", "reg_2026", "net_increase", "pct_increase", "Rank"]],
    on="state_norm", how="left"
)
states["voters_per_pu"] = (states["reg_2026"] / states["inventory"]).round(0)
states["winner_pct"] = states[["apc_pct", "lp_pct", "pdp_pct", "nnpp_pct"]].max(axis=1)

#Mapping geoBoundaries ADM1 shapeName
adm1_name_map = {}
for feat in adm1_geo["features"]:
    sn = feat["properties"]["shapeName"]
    adm1_name_map[norm_name(sn)] = sn
states["geo_name"] = states["state_norm"].map(adm1_name_map)
assert states["geo_name"].isna().sum() == 0, f"Unmatched states: {states[states['geo_name'].isna()]['state_name'].tolist()}"

print(f"Loaded {len(states)} states (all matched to ADM1 GeoJSON).")

#INTERACTIVE CHOROPLETH MAP — STATE LEVEL (with metric dropdown)
hover_state = (
    "<b>%{customdata[0]}</b> (%{customdata[1]})<br>"
    "Leading Party: <b>%{customdata[2]}</b> (%{customdata[3]:.1f}%)<br>"
    "APC: %{customdata[4]:.1f}% | PDP: %{customdata[5]:.1f}% | LP: %{customdata[6]:.1f}% | NNPP: %{customdata[7]:.1f}%<br>"
    "2026 Registered Voters: %{customdata[8]:,.0f} (+%{customdata[9]:.2f}% vs 2023)<br>"
    "Polling Units: %{customdata[10]:,} / %{customdata[11]:,} (%{customdata[12]:.1f}% cov.)"
    "<extra></extra>"
)
cd_state = np.stack([
    states["state_name"].str.title(),
    states["zone"],
    states["winner"],
    states["winner_pct"],
    states["apc_pct"],
    states["pdp_pct"],
    states["lp_pct"],
    states["nnpp_pct"],
    states["reg_2026"],
    states["pct_increase"],
    states["polling_units_included"],
    states["inventory"],
    states["coverage_pct"],
], axis=-1)

metrics = [
    ("Voter Register Growth % (2023→2026)", states["pct_increase"], "YlOrRd", "Growth %", "%{z:.1f}%"),
    ("Polling-Unit Inventory (Count)", states["inventory"], "Viridis", "Total PUs", "%{z:,}"),
    ("Voters per Polling Unit (2026)", states["voters_per_pu"], "Plasma", "Voters/PU", "%{z:,.0f}"),
    ("APC Vote Share % (2023 Rollup)", states["apc_pct"], "Greens", "APC %", "%{z:.1f}%"),
    ("PDP Vote Share % (2023 Rollup)", states["pdp_pct"], "Reds", "PDP %", "%{z:.1f}%"),
    ("LP Vote Share % (2023 Rollup)", states["lp_pct"], "Blues", "LP %", "%{z:.1f}%"),
    ("NNPP Vote Share % (2023 Rollup)", states["nnpp_pct"], "Oranges", "NNPP %", "%{z:.1f}%"),
]

fig1 = go.Figure()
for idx, (label, vals, cscale, cbtitle, _) in enumerate(metrics):
    fig1.add_trace(go.Choropleth(
        geojson=adm1_geo,
        featureidkey="properties.shapeName",
        locations=states["geo_name"],
        z=vals,
        colorscale=cscale,
        colorbar=dict(title=cbtitle, thickness=16, len=0.72),
        marker_line_color="white",
        marker_line_width=1.0,
        customdata=cd_state,
        hovertemplate=hover_state,
        visible=(idx == 0),
        name=label,
    ))

#Adding Leading Party categorical view as trace index 7 (4 separate traces)
party_trace_indices = {}
for party in ["APC", "PDP", "LP", "NNPP"]:
    sub = states[states["winner"] == party]
    t_idx = len(fig1.data)
    party_trace_indices[party] = t_idx
    fig1.add_trace(go.Choropleth(
        geojson=adm1_geo,
        featureidkey="properties.shapeName",
        locations=sub["geo_name"],
        z=[1] * len(sub),
        colorscale=[[0, PARTY_COLORS[party]], [1, PARTY_COLORS[party]]],
        showscale=False,
        marker_line_color="white",
        marker_line_width=1.2,
        customdata=cd_state[states["winner"] == party],
        hovertemplate=hover_state,
        visible=False,
        name=f"{party} Lead ({len(sub)} states)",
        showlegend=True,
    ))

buttons = []
n_traces = len(fig1.data)
for idx, (label, *_) in enumerate(metrics):
    vis = [False] * n_traces
    vis[idx] = True
    buttons.append(dict(
        label=label,
        method="update",
        args=[{"visible": vis},
              {"title.text": f"<b>Nigeria State Choropleth: {label}</b><br><span style='font-size:13px;color:#475569'>36 States & FCT · Sources: Mundx Analytics (2023 Presidential Rollup & 2026 Voter Register Audit)</span>"}]
    ))

vis_party = [False] * n_traces
for p_i in party_trace_indices.values():
    vis_party[p_i] = True
buttons.append(dict(
    label="Leading Party (Winner Map)",
    method="update",
    args=[{"visible": vis_party},
          {"title.text": "<b>Nigeria State Choropleth: 2023 Four-Party Leader</b><br><span style='font-size:13px;color:#475569'>APC: 14 | LP: 13 | PDP: 9 | NNPP: 1 · Source: Mundx Analytics 2023 Polling-Unit Rollup</span>"}]
))

fig1.update_geos(fitbounds="locations", visible=False, bgcolor="#F8FAFC")
fig1.update_layout(
    title=dict(
        text="<b>Nigeria State Choropleth: Voter Register Growth % (2023→2026)</b><br><span style='font-size:13px;color:#475569'>36 States & FCT · Sources: Mundx Analytics (2023 Presidential Rollup & 2026 Voter Register Audit)</span>",
        x=0.03, y=0.95, font=dict(size=18, color="#0F172A")
    ),
    updatemenus=[dict(
        buttons=buttons, direction="down", showactive=True,
        x=0.03, xanchor="left", y=0.88, yanchor="top",
        bgcolor="white", bordercolor="#CBD5E1", font=dict(size=12, color="#0F172A")
    )],
    margin=dict(l=10, r=10, t=95, b=30),
    paper_bgcolor="#F8FAFC",
    height=700,
    legend=dict(orientation="h", x=0.5, xanchor="center", y=0.02, font=dict(size=12)),
)
fig1.write_html("outputs/01_nigeria_state_choropleth.html", include_plotlyjs="cdn")
print("Saved outputs/01_nigeria_state_choropleth.html")

#INTERACTIVE CHOROPLETH MAP — LGA LEVEL (774 LGAs)

lgas = pd.DataFrame(lgas_raw)
lgas["state_norm"] = lgas["state_name"].apply(norm_name)
lgas["lga_norm"] = lgas["lga_name"].apply(norm_name)
lgas["zone"] = lgas["state_norm"].map(ZONE_MAP)
lgas["coverage_pct"] = (lgas["polling_units_included"] / lgas["inventory"] * 100).round(2)
for p in ["apc", "lp", "pdp", "nnpp"]:
    lgas[f"{p}_pct"] = np.where(lgas["four_party"] > 0, lgas[p] / lgas["four_party"] * 100, 0).round(1)
lgas["winner_pct"] = lgas[["apc_pct", "lp_pct", "pdp_pct", "nnpp_pct"]].max(axis=1)

#Matching ADM2 shapeName to Mundx LGA names
from difflib import get_close_matches

def clean_lga_key(s):
    s = norm_name(s)
    s = s.replace(" MUNICIPAL", "").replace(" AREA COUNCIL", "").replace(" LOCAL GOVERNMENT", "")
    s = s.replace("NORTH EAST", "NORTHEAST").replace("NORTH WEST", "NORTHWEST")
    s = s.replace("SOUTH EAST", "SOUTHEAST").replace("SOUTH WEST", "SOUTHWEST")
    return s.strip()

lga_lookup_exact = {}
lga_lookup_clean = {}
for idx, row in lgas.iterrows():
    lga_lookup_exact[row["lga_norm"]] = idx
    lga_lookup_clean[clean_lga_key(row["lga_norm"])] = idx

matched_rows = []
unmatched_geo = []
all_clean_keys = list(lga_lookup_clean.keys())
for feat in adm2_geo["features"]:
    sn = feat["properties"]["shapeName"]
    kn = norm_name(sn)
    kc = clean_lga_key(sn)
    idx = lga_lookup_exact.get(kn)
    if idx is None:
        idx = lga_lookup_clean.get(kc)
    if idx is None:
        cm = get_close_matches(kc, all_clean_keys, n=1, cutoff=0.58)
        if cm:
            idx = lga_lookup_clean[cm[0]]
    if idx is not None:
        r = lgas.loc[idx].to_dict()
        r["geo_name"] = sn
        r["shapeID"] = feat["properties"]["shapeID"]
        matched_rows.append(r)
    else:
        unmatched_geo.append(sn)

lga_map = pd.DataFrame(matched_rows)
print(f"LGA GeoJSON match: {len(lga_map)} / {len(adm2_geo['features'])} features matched ({len(unmatched_geo)} unmatched: {unmatched_geo[:10]})")

hover_lga = (
    "<b>%{customdata[0]}</b> — %{customdata[1]}<br>"
    "Leader: <b>%{customdata[2]}</b> (%{customdata[3]:.1f}%)<br>"
    "APC: %{customdata[4]:.1f}% | PDP: %{customdata[5]:.1f}% | LP: %{customdata[6]:.1f}% | NNPP: %{customdata[7]:.1f}%<br>"
    "Four-party votes: %{customdata[8]:,}<br>"
    "PUs: %{customdata[9]:,} / %{customdata[10]:,} (%{customdata[11]:.1f}% cov.)"
    "<extra></extra>"
)
cd_lga = np.stack([
    lga_map["geo_name"],
    lga_map["state_name"].str.title(),
    lga_map["winner"],
    lga_map["winner_pct"],
    lga_map["apc_pct"],
    lga_map["pdp_pct"],
    lga_map["lp_pct"],
    lga_map["nnpp_pct"],
    lga_map["four_party"],
    lga_map["polling_units_included"],
    lga_map["inventory"],
    lga_map["coverage_pct"],
], axis=-1)

fig1b = go.Figure()
for party in ["APC", "PDP", "LP", "NNPP"]:
    mask = (lga_map["winner"] == party).values
    sub = lga_map[mask]
    #Intensity encodes winner share (40% to 95%)
    fig1b.add_trace(go.Choropleth(
        geojson=adm2_geo,
        featureidkey="properties.shapeID",
        locations=sub["shapeID"],
        z=sub["winner_pct"],
        zmin=30, zmax=95,
        colorscale=[[0, "#E2E8F0"], [0.35, PARTY_COLORS[party]], [1, PARTY_COLORS[party]]],
        showscale=False,
        marker_line_color="rgba(255,255,255,0.45)",
        marker_line_width=0.35,
        customdata=cd_lga[mask],
        hovertemplate=hover_lga,
        name=f"{party} ({len(sub)} LGAs)",
        showlegend=True,
    ))

fig1b.add_trace(go.Choropleth(
    geojson=adm2_geo,
    featureidkey="properties.shapeID",
    locations=lga_map["shapeID"],
    z=lga_map["inventory"],
    colorscale="Viridis",
    colorbar=dict(title="PUs", thickness=15, len=0.72),
    marker_line_color="rgba(255,255,255,0.35)",
    marker_line_width=0.3,
    customdata=cd_lga,
    hovertemplate=hover_lga,
    visible=False,
    name="PU Inventory",
))

fig1b.update_geos(fitbounds="locations", visible=False, bgcolor="#F8FAFC")
fig1b.update_layout(
    title=dict(
        text="<b>Nigeria 774-LGA Choropleth: Leading Party & Polling-Unit Density</b><br><span style='font-size:13px;color:#475569'>2023 Four-Party Polling-Unit Rollup · Shade strength reflects winning vote share · Source: Mundx Analytics</span>",
        x=0.03, y=0.95, font=dict(size=18, color="#0F172A")
    ),
    updatemenus=[dict(
        buttons=[
            dict(label="Leading Party (774 LGAs)", method="update", args=[{"visible": [True, True, True, True, False]}]),
            dict(label="Polling-Unit Inventory (Count)", method="update", args=[{"visible": [False, False, False, False, True]}]),
        ],
        direction="down", x=0.03, xanchor="left", y=0.88, yanchor="top",
        bgcolor="white", bordercolor="#CBD5E1", font=dict(size=12)
    )],
    margin=dict(l=10, r=10, t=95, b=30),
    paper_bgcolor="#F8FAFC",
    height=720,
    legend=dict(orientation="h", x=0.5, xanchor="center", y=0.02, font=dict(size=12)),
)
fig1b.write_html("outputs/01_nigeria_lga_choropleth.html", include_plotlyjs="cdn")
print("Saved outputs/01_nigeria_lga_choropleth.html")

#POLLING-UNIT COVERAGE & MISSING DATA HEATMA

code_to_state = dict(zip(states["state_code"], states["state_name"].str.title()))
cov_rows = []
for sc, d in coverage_raw["byState"].items():
    u = d["units"]
    cov_rows.append({
        "State": code_to_state.get(sc, sc),
        "Units": u,
        "Presidential OCR": round(d["presidentialImported"] / u * 100, 1),
        "House OCR": round(d["houseImported"] / u * 100, 1),
        "Senate OCR": round(d["senateImported"] / u * 100, 1),
        "Assembly Match": round(d["assemblyMatched"] / u * 100, 1),
        "House Match": round(d["houseMatched"] / u * 100, 1),
        "Senate Match": round(d["senateMatched"] / u * 100, 1),
    })
cov = pd.DataFrame(cov_rows)
cov["Avg Completeness"] = cov[["Presidential OCR", "House OCR", "Senate OCR", "Assembly Match", "House Match", "Senate Match"]].mean(axis=1)
cov = cov.sort_values("Avg Completeness", ascending=True)

metric_cols = ["Presidential OCR", "House OCR", "Senate OCR", "Assembly Match", "House Match", "Senate Match"]

fig2 = make_subplots(
    rows=1, cols=2, column_widths=[0.66, 0.34],
    subplot_titles=("State × Election Data Completeness (% of Polling Units)", "National OCR & Result-Sheet Status"),
    horizontal_spacing=0.10,
)

fig2.add_trace(go.Heatmap(
    z=cov[metric_cols].values,
    x=metric_cols,
    y=cov["State"],
    colorscale=[[0.0, "#7F1D1D"], [0.45, "#EF4444"], [0.75, "#FDE68A"], [0.92, "#34D399"], [1.0, "#065F46"]],
    zmin=0, zmax=100,
    text=np.round(cov[metric_cols].values, 1),
    texttemplate="%{text:.0f}%",
    textfont=dict(size=9.5),
    colorbar=dict(title="% Units", x=0.62, thickness=14, len=0.88),
    hovertemplate="<b>%{y}</b><br>%{x}: <b>%{z:.1f}%</b><extra></extra>",
), row=1, col=1)

#Right panel: National OCR breakdown from coverage.json
ocr = coverage_raw["ocr"]
cards = coverage_raw["portalHistory"]["cards"]
contests = ["Presidential", "House", "Senate", "Governor*", "Assembly*"]
checked = [ocr["presidential"]["ocr-checked"], 0, 0, cards["governor"]["document-available"], cards["assembly"]["document-available"]]
needs_rev = [ocr["presidential"]["needs-review"], ocr["house"]["needs-review"], ocr["senate"]["needs-review"], 0, 0]
unavail = [ocr["presidential"]["unavailable"], ocr["house"]["unavailable"], ocr["senate"]["unavailable"], cards["governor"]["unavailable"], cards["assembly"]["unavailable"]]

fig2.add_trace(go.Bar(name="OCR-Checked / Doc Avail.", x=contests, y=checked, marker_color="#059669",
                      hovertemplate="%{x}: %{y:,} units<extra>OCR-Checked / Doc Avail.</extra>"), row=1, col=2)
fig2.add_trace(go.Bar(name="Needs Review (OCR)", x=contests, y=needs_rev, marker_color="#F59E0B",
                      hovertemplate="%{x}: %{y:,} units<extra>Needs Review</extra>"), row=1, col=2)
fig2.add_trace(go.Bar(name="Unavailable / Missing", x=contests, y=unavail, marker_color="#DC2626",
                      hovertemplate="%{x}: %{y:,} units<extra>Unavailable</extra>"), row=1, col=2)

fig2.update_layout(
    barmode="stack",
    title=dict(
        text="<b>Polling-Unit Coverage & Missing OCR Result-Sheet Audit</b><br><span style='font-size:13px;color:#475569'>176,846 polling units across 36 states & FCT (8,809 wards) · *Gov/Assembly track IReV document availability · Source: Mundx Analytics</span>",
        x=0.03, y=0.96, font=dict(size=18, color="#0F172A")
    ),
    height=920,
    paper_bgcolor="#FFFFFF",
    plot_bgcolor="#F8FAFC",
    margin=dict(l=110, r=30, t=105, b=65),
    legend=dict(orientation="h", x=0.68, xanchor="center", y=-0.06, font=dict(size=11)),
)
fig2.update_yaxes(tickfont=dict(size=10), row=1, col=1)
fig2.update_yaxes(title_text="Polling Units", row=1, col=2)
fig2.write_html("outputs/02_pu_coverage_ocr_heatmap.html", include_plotlyjs="cdn")
print("Saved outputs/02_pu_coverage_ocr_heatmap.html")

#Abia LGA missing-data spotlight (the only state with <100% PU representation in 2023 rollup)
abia = lgas[lgas["state_name"] == "ABIA"].sort_values("coverage_pct")
fig2b = go.Figure(data=[
    go.Bar(name="Represented PUs", y=abia["lga_name"].str.title(), x=abia["polling_units_included"],
           orientation="h", marker_color="#0D9488", text=abia["coverage_pct"].apply(lambda v: f"{v:.1f}%"), textposition="inside"),
    go.Bar(name="Missing / Unresolved PUs", y=abia["lga_name"].str.title(), x=abia["unresolved"],
           orientation="h", marker_color="#DC2626", text=abia["unresolved"], textposition="outside"),
])
fig2b.update_layout(
    barmode="stack",
    title=dict(
        text="<b>Reporting Blind Spot Spotlight: Abia State's 17 LGAs (437 Missing PUs)</b><br><span style='font-size:13px;color:#475569'>Abia is the only state below 100% coverage in the 2023 four-party rollup (3,625 / 4,062 = 89.2%) · Source: Mundx Analytics</span>",
        x=0.03, y=0.95, font=dict(size=17, color="#0F172A")
    ),
    xaxis_title="Number of Polling Units",
    paper_bgcolor="#FFFFFF", plot_bgcolor="#F8FAFC",
    height=600, margin=dict(l=160, r=60, t=95, b=50),
    legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.12),
)
fig2b.write_html("outputs/02_pu_coverage_abia_lgas.html", include_plotlyjs="cdn")
print("Saved outputs/02_pu_coverage_abia_lgas.html")

#PARTY VOTE-SHARE TERNARY PLOT (APC vs PDP vs LP)

tern = states.copy()
tri_total = tern["apc"] + tern["pdp"] + tern["lp"]
tern["apc_tri"] = (tern["apc"] / tri_total * 100).round(2)
tern["pdp_tri"] = (tern["pdp"] / tri_total * 100).round(2)
tern["lp_tri"] = (tern["lp"] / tri_total * 100).round(2)

fig3 = px.scatter_ternary(
    tern,
    a="apc_tri", b="pdp_tri", c="lp_tri",
    color="winner",
    color_discrete_map=PARTY_COLORS,
    size="four_party",
    size_max=34,
    hover_name=tern["state_name"].str.title(),
    hover_data={
        "zone": True,
        "apc_pct": ":.1f",
        "pdp_pct": ":.1f",
        "lp_pct": ":.1f",
        "nnpp_pct": ":.1f",
        "four_party": ":,",
        "apc_tri": False, "pdp_tri": False, "lp_tri": False, "winner": False,
    },
    text=tern["state_name"].apply(lambda s: s.title() if s in ["ANAMBRA", "ENUGU", "KANO", "LAGOS", "RIVERS", "BORNO", "KADUNA", "BAUCHI", "PLATEAU", "FCT", "OSUN", "EKITI", "KATSINA"] else ""),
    labels={"apc_tri": "APC Share", "pdp_tri": "PDP Share", "lp_tri": "LP Share"},
)
fig3.update_traces(textposition="top center", textfont=dict(size=10, color="#0F172A"), marker=dict(line=dict(width=1.2, color="white")))
fig3.update_layout(
    title=dict(
        text="<b>Party Vote-Share Ternary Plot: APC vs PDP vs LP Across 36 States & FCT</b><br><span style='font-size:13px;color:#475569'>Normalized to top-3 parties · Bubble size = total 4-party votes · Hover shows NNPP share · Source: Mundx Analytics 2023 Rollup</span>",
        x=0.03, y=0.95, font=dict(size=17, color="#0F172A")
    ),
    ternary=dict(
        sum=100,
        aaxis=dict(title=dict(text="APC %", font=dict(color=PARTY_COLORS["APC"], size=13)), ticksuffix="%", gridcolor="#CBD5E1"),
        baxis=dict(title=dict(text="PDP %", font=dict(color=PARTY_COLORS["PDP"], size=13)), ticksuffix="%", gridcolor="#CBD5E1"),
        caxis=dict(title=dict(text="LP %", font=dict(color=PARTY_COLORS["LP"], size=13)), ticksuffix="%", gridcolor="#CBD5E1"),
        bgcolor="#F8FAFC",
    ),
    paper_bgcolor="#FFFFFF",
    height=680,
    margin=dict(l=40, r=40, t=105, b=50),
    legend_title_text="4-Party Leader",
)
fig3.write_html("outputs/03_party_ternary_plot.html", include_plotlyjs="cdn")
print("Saved outputs/03_party_ternary_plot.html")

#FOUR-PARTY STACKED BAR CHART (6 Zones + 37 States) >>>

zone = states.groupby("zone", as_index=False)[["apc", "pdp", "lp", "nnpp", "four_party"]].sum()
for p in ["apc", "pdp", "lp", "nnpp"]:
    zone[f"{p}_pct"] = (zone[p] / zone["four_party"] * 100).round(1)
zone = zone.sort_values("apc_pct", ascending=True)

st_sort = states.sort_values("lp_pct", ascending=True)

fig3b = make_subplots(
    rows=1, cols=2, column_widths=[0.40, 0.60],
    subplot_titles=("Six Geopolitical Zones (% Share)", "All 36 States & FCT (% Share, Sorted by LP Share)"),
    horizontal_spacing=0.11,
)
for party in ["APC", "PDP", "LP", "NNPP"]:
    pk = party.lower()
    fig3b.add_trace(go.Bar(
        name=party, y=zone["zone"], x=zone[f"{pk}_pct"], orientation="h",
        marker_color=PARTY_COLORS[party],
        text=zone[f"{pk}_pct"].apply(lambda v: f"{v:.0f}%" if v >= 8 else ""),
        textposition="inside", textfont=dict(color="white", size=11),
        hovertemplate=f"<b>%{{y}}</b><br>{party}: <b>%{{x:.1f}}%</b><extra></extra>",
        legendgroup=party,
    ), row=1, col=1)
    fig3b.add_trace(go.Bar(
        name=party, y=st_sort["state_name"].str.title(), x=st_sort[f"{pk}_pct"], orientation="h",
        marker_color=PARTY_COLORS[party],
        hovertemplate=f"<b>%{{y}}</b><br>{party}: <b>%{{x:.1f}}%</b><extra></extra>",
        legendgroup=party, showlegend=False,
    ), row=1, col=2)

fig3b.update_layout(
    barmode="stack",
    title=dict(
        text="<b>Four-Party Vote Share Split (APC, PDP, LP, NNPP) — Zones & States</b><br><span style='font-size:13px;color:#475569'>Total 4-party votes in rollup: 20,758,471 · South East heavily LP-dominated; Kano anchors NNPP · Source: Mundx Analytics</span>",
        x=0.03, y=0.96, font=dict(size=18, color="#0F172A")
    ),
    height=860, paper_bgcolor="#FFFFFF", plot_bgcolor="#F8FAFC",
    margin=dict(l=110, r=25, t=105, b=60),
    legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.05, font=dict(size=12)),
)
fig3b.update_xaxes(range=[0, 100], ticksuffix="%", row=1, col=1)
fig3b.update_xaxes(range=[0, 100], ticksuffix="%", row=1, col=2)
fig3b.write_html("outputs/03_party_stacked_bar.html", include_plotlyjs="cdn")
print("Saved outputs/03_party_stacked_bar.html")

#Static Matplotlib One-Party Dominance (90%+, 95%+, 99%+, 100% PUs)
op_zone = pd.read_csv("data_clean/one_party_t1.csv")
op_zone["Rate_num"] = op_zone["Rate"].apply(clean_num)
op_zone["95_num"] = op_zone["95%+ units"].apply(clean_num)
op_zone = op_zone.sort_values("95_num", ascending=True)
fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=200)
fig.patch.set_facecolor("#FFFFFF")
ax.set_facecolor("#F8FAFC")
left = np.zeros(len(op_zone))
for party in ["LP", "APC", "PDP", "NNPP"]:
    vals = op_zone[party].apply(clean_num).values
    ax.barh(op_zone["Zone"], vals, left=left, label=party, color=PARTY_COLORS[party], edgecolor="white", linewidth=0.6)
    left += vals
for i, (_, r) in enumerate(op_zone.iterrows()):
    ax.text(left[i] + 100, i, f"{int(r['95_num']):,} ({r['Rate']})", va="center", fontsize=9, fontweight="bold", color="#0F172A")
ax.set_xlim(0, 8200)
ax.set_xlabel("Polling Units Where One Party Took ≥95% of Four-Party Vote", fontsize=10, color="#334155")
ax.set_title("One-Party Dominance: LP Won 87.9% of All ≥95% Polling Units", fontsize=13.5, fontweight="bold", color="#0F172A", loc="left", pad=16)
ax.text(0, 1.02, "8,709 total ≥95% PUs nationally — 6,806 (78%) sit in the South East (Anambra: 82%, Enugu: 65%) · Source: Mundx Analytics",
        transform=ax.transAxes, fontsize=9, color="#64748B")
ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=4)
ax.grid(axis="x", linestyle="--", alpha=0.5, color="#CBD5E1")
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
plt.tight_layout()
plt.savefig("outputs/03_one_party_dominance.png", dpi=200, bbox_inches="tight")
plt.close(fig)
print("Saved outputs/03_one_party_dominance.png")

#PARETO / LORENZ CURVE OF VOTE CONCENTRATIO

#Exact published cumulative vote vs cumulative % of all PUs (Mundx vote_spread.html)
conc_data = {
    "Tinubu (APC)":     {"color": PARTY_COLORS["APC"],  "fill": PARTY_FILLS["APC"],  "votes": "7.82m", "pu50": 14.2, "units50": 25068, "states50": 11, "lgas50": 188,
                         "x": [0, 0.9, 4.7, 14.2, 28.9, 43.5, 100], "y": [0, 10, 25, 50, 75, 90, 100]},
    "Atiku (PDP)":      {"color": PARTY_COLORS["PDP"],  "fill": PARTY_FILLS["PDP"],  "votes": "5.89m", "pu50": 12.5, "units50": 22094, "states50": 9,  "lgas50": 164,
                         "x": [0, 1.4, 4.6, 12.5, 25.4, 39.8, 100], "y": [0, 10, 25, 50, 75, 90, 100]},
    "Obi (LP)":         {"color": PARTY_COLORS["LP"],   "fill": PARTY_FILLS["LP"],   "votes": "5.52m", "pu50": 8.2,  "units50": 14477, "states50": 8,  "lgas50": 74,
                         "x": [0, 0.7, 2.7, 8.2,  17.5, 28.2, 100], "y": [0, 10, 25, 50, 75, 90, 100]},
    "Kwankwaso (NNPP)": {"color": PARTY_COLORS["NNPP"], "fill": PARTY_FILLS["NNPP"], "votes": "1.53m", "pu50": 1.5,  "units50": 2637,  "states50": 2,  "lgas50": 36,
                         "x": [0, 0.06, 0.2, 1.5, 4.1, 9.1, 100],   "y": [0, 10, 25, 50, 75, 90, 100]},
}

fig4 = make_subplots(
    rows=1, cols=2, column_widths=[0.64, 0.36],
    subplot_titles=("Pareto / Lorenz Curve (Ranked Polling Units → Cumulative Votes)", "Geographic Breadth Needed for 50% of Votes"),
    horizontal_spacing=0.10,
)

#Equality line
fig4.add_trace(go.Scatter(
    x=[0, 100], y=[0, 100], mode="lines",
    line=dict(dash="dash", color="#94A3B8", width=1.5),
    name="Perfect Equality", hoverinfo="skip",
), row=1, col=1)

#50% vote reference line
fig4.add_hline(y=50, line_dash="dot", line_color="#475569", line_width=1.3, row=1, col=1,
               annotation_text="50% of candidate's votes", annotation_position="bottom right")

x_grid = np.linspace(0, 100, 400)
for name, d in conc_data.items():
    pchip = PchipInterpolator(d["x"], d["y"])
    y_smooth = np.clip(pchip(x_grid), 0, 100)
    auc = np.trapezoid(y_smooth / 100, x_grid / 100)
    gini = 2 * auc - 1
    fig4.add_trace(go.Scatter(
        x=x_grid, y=y_smooth, mode="lines",
        name=f"{name} (Gini≈{gini:.2f})",
        line=dict(color=d["color"], width=3),
        hovertemplate=f"<b>{name}</b><br>Top %{{x:.1f}}% of PUs → %{{y:.1f}}% of votes<extra></extra>",
    ), row=1, col=1)
    #Exact published anchor points
    fig4.add_trace(go.Scatter(
        x=d["x"][1:-1], y=d["y"][1:-1], mode="markers",
        marker=dict(color=d["color"], size=7, line=dict(color="white", width=1.2)),
        showlegend=False,
        hovertemplate=f"<b>{name} (published)</b><br>%{{x}}% of PUs → %{{y}}% of votes<extra></extra>",
    ), row=1, col=1)
    #Highlight 50% crossing
    fig4.add_annotation(
        x=d["pu50"], y=50,
        text=f"<b>{d['pu50']}%</b><br>({d['units50']:,} PUs)",
        showarrow=True, arrowhead=2, ax=35 if name != "Kwankwaso (NNPP)" else 20,
        ay=-42 if name == "Kwankwaso (NNPP)" else (-28 if name == "Obi (LP)" else (38 if name == "Tinubu (APC)" else 22)),
        font=dict(size=10, color=d["color"]),
        bgcolor="rgba(255,255,255,0.88)", bordercolor=d["color"], borderwidth=1,
        row=1, col=1,
    )

cnames = list(conc_data.keys())
fig4.add_trace(go.Bar(
    name="LGAs for 50% (of 774)", x=cnames, y=[conc_data[c]["lgas50"] for c in cnames],
    marker_color=[conc_data[c]["color"] for c in cnames],
    text=[f"{conc_data[c]['lgas50']} LGAs<br>({conc_data[c]['states50']} states)" for c in cnames],
    textposition="outside",
    hovertemplate="<b>%{x}</b><br>%{y} LGAs for 50% of votes<extra></extra>",
    showlegend=False,
), row=1, col=2)

fig4.update_layout(
    title=dict(
        text="<b>Pareto / Lorenz Curve: Vote Concentration Across 176,846 Polling Units</b><br><span style='font-size:13px;color:#475569'>Half of Kwankwaso's votes came from just 1.5% of PUs (2,637) vs 14.2% for Tinubu (25,068) · Source: Mundx Analytics</span>",
        x=0.03, y=0.95, font=dict(size=18, color="#0F172A")
    ),
    height=640, paper_bgcolor="#FFFFFF", plot_bgcolor="#F8FAFC",
    margin=dict(l=65, r=35, t=105, b=75),
    legend=dict(orientation="h", x=0.33, xanchor="center", y=-0.16, font=dict(size=11)),
)
fig4.update_xaxes(title_text="% of All Polling Units (Ranked Highest to Lowest)", range=[0, 100], ticksuffix="%", row=1, col=1)
fig4.update_yaxes(title_text="Cumulative % of Candidate's Votes", range=[0, 103], ticksuffix="%", row=1, col=1)
fig4.update_yaxes(title_text="LGAs Needed for 50% of Votes", range=[0, 230], row=1, col=2)
fig4.write_html("outputs/04_pareto_lorenz_curve.html", include_plotlyjs="cdn")
print("Saved outputs/04_pareto_lorenz_curve.html")

#High-DPI static Matplotlib Lorenz Curve
fig, ax = plt.subplots(figsize=(9.5, 6), dpi=200)
fig.patch.set_facecolor("#FFFFFF")
ax.set_facecolor("#F8FAFC")
ax.plot([0, 100], [0, 100], "--", color="#94A3B8", lw=1.3, label="Perfect Equality")
ax.axhline(50, linestyle=":", color="#475569", lw=1.1)
for name, d in conc_data.items():
    pchip = PchipInterpolator(d["x"], d["y"])
    ys = np.clip(pchip(x_grid), 0, 100)
    gini = 2 * np.trapezoid(ys / 100, x_grid / 100) - 1
    ax.plot(x_grid, ys, lw=2.6, color=d["color"], label=f"{name}: {d['pu50']}% PUs for 50% (Gini≈{gini:.2f})")
    ax.scatter(d["x"][1:-1], d["y"][1:-1], color=d["color"], s=32, zorder=5, edgecolor="white")
ax.set_xlim(0, 100); ax.set_ylim(0, 102)
ax.xaxis.set_major_formatter(mtick.PercentFormatter())
ax.yaxis.set_major_formatter(mtick.PercentFormatter())
ax.set_xlabel("% of All 176,846 Polling Units (Ranked Highest → Lowest)", fontsize=10.5)
ax.set_ylabel("Cumulative % of Candidate's Votes", fontsize=10.5)
ax.set_title("Hyper-Concentration vs National Spread (2023 Presidential Rollup)", fontsize=13.5, fontweight="bold", loc="left", pad=16)
ax.text(0, 1.02, "Exact cumulative vote quantiles via monotone PCHIP interpolation · Source: Mundx Analytics",
        transform=ax.transAxes, fontsize=9, color="#64748B")
ax.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")
ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=9.5)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
plt.tight_layout()
plt.savefig("outputs/04_pareto_lorenz_curve.png", dpi=200, bbox_inches="tight")
plt.close(fig)
print("Saved outputs/04_pareto_lorenz_curve.png")

#VENUE-TYPE GROUPED BAR CHART (Mundx 15 Venue Categories)

df_pp0 = pd.read_csv("data_clean/polling_place_t0.csv")
df_pp1 = pd.read_csv("data_clean/polling_place_t1.csv")
df_pp = pd.concat([df_pp0, df_pp1], ignore_index=True)
df_pp["PUs"] = df_pp["Polling units"].apply(clean_num)
for p in ["APC", "LP", "PDP", "NNPP"]:
    df_pp[f"{p}_v"] = df_pp[p].apply(clean_num)
df_pp["Total_v"] = df_pp[["APC_v", "LP_v", "PDP_v", "NNPP_v"]].sum(axis=1)
for p in ["APC", "LP", "PDP", "NNPP"]:
    df_pp[f"{p}_pct"] = (df_pp[f"{p}_v"] / df_pp["Total_v"] * 100).round(1)
df_pp["Turnout_pct"] = df_pp["Turnout"].apply(clean_num)
df_pp = df_pp.sort_values("PUs", ascending=False)

fig5 = make_subplots(
    rows=1, cols=2, column_widths=[0.66, 0.34],
    subplot_titles=("Four-Party Vote Share (%) Across 15 Venue Categories", "Polling-Unit Count & Average Turnout %"),
    horizontal_spacing=0.09,
)

for party in ["APC", "PDP", "LP", "NNPP"]:
    fig5.add_trace(go.Bar(
        name=party,
        x=df_pp["Place"],
        y=df_pp[f"{party}_pct"],
        marker_color=PARTY_COLORS[party],
        hovertemplate=f"<b>%{{x}}</b><br>{party}: <b>%{{y:.1f}}%</b><extra></extra>",
        visible=True,
    ), row=1, col=1)

#Alternate metric: absolute votes in millions (hidden by default)
for party in ["APC", "PDP", "LP", "NNPP"]:
    fig5.add_trace(go.Bar(
        name=party,
        x=df_pp["Place"],
        y=df_pp[f"{party}_v"] / 1_000_000,
        marker_color=PARTY_COLORS[party],
        hovertemplate=f"<b>%{{x}}</b><br>{party}: <b>%{{y:.2f}}M votes</b><extra></extra>",
        visible=False,
        showlegend=False,
    ), row=1, col=1)

#Right panel: Turnout % colored by Leader
df_pp["Lead_Party"] = df_pp["Leader"].apply(lambda s: s.split(",")[0].strip())
fig5.add_trace(go.Bar(
    x=df_pp["Turnout_pct"],
    y=df_pp["Place"],
    orientation="h",
    marker_color=[PARTY_COLORS.get(p, "#64748B") for p in df_pp["Lead_Party"]],
    text=df_pp.apply(lambda r: f"{r['Turnout_pct']:.0f}% ({int(r['PUs']):,} PUs)", axis=1),
    textposition="outside",
    hovertemplate="<b>%{y}</b><br>Turnout: %{x:.0f}%<extra></extra>",
    showlegend=False,
), row=1, col=2)

fig5.update_layout(
    barmode="group",
    title=dict(
        text="<b>Polling-Unit Venue Categories: Party Vote Split & Turnout (2023)</b><br><span style='font-size:13px;color:#475569'>APC led at schools & open spaces; LP led at halls, streets & universities; PDP led at gates; NNPP led at Islamiyya · Source: Mundx Analytics</span>",
        x=0.03, y=0.96, font=dict(size=17, color="#0F172A")
    ),
    updatemenus=[dict(
        buttons=[
            dict(label="View: Vote Share (%)", method="update",
                 args=[{"visible": [True, True, True, True, False, False, False, False, True]},
                       {"yaxis.title.text": "Four-Party Vote Share (%)"}]),
            dict(label="View: Total Votes (Millions)", method="update",
                 args=[{"visible": [False, False, False, False, True, True, True, True, True]},
                       {"yaxis.title.text": "Total Votes (Millions)"}]),
        ],
        direction="down", x=0.03, xanchor="left", y=0.89, yanchor="top",
        bgcolor="white", bordercolor="#CBD5E1", font=dict(size=12),
    )],
    height=680, paper_bgcolor="#FFFFFF", plot_bgcolor="#F8FAFC",
    margin=dict(l=65, r=90, t=115, b=135),
    legend=dict(orientation="h", x=0.33, xanchor="center", y=-0.27),
)
fig5.update_xaxes(tickangle=-35, tickfont=dict(size=10), row=1, col=1)
fig5.update_yaxes(title_text="Four-Party Vote Share (%)", row=1, col=1)
fig5.update_xaxes(title_text="Avg Turnout (%)", range=[0, 42], row=1, col=2)
fig5.update_yaxes(autorange="reversed", tickfont=dict(size=9.5), row=1, col=2)
fig5.write_html("outputs/05_venue_type_grouped_bar.html", include_plotlyjs="cdn")
print("Saved outputs/05_venue_type_grouped_bar.html")

#Static high-DPI Matplotlib chart from Ekpa, Udoh & Eyoefen (2023) Dergipark PDF
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.0), dpi=200, gridspec_kw={"width_ratios": [1.45, 1]})
fig.patch.set_facecolor("#FFFFFF")

cats = ["Public Building", "Public Space", "Private Space", "Private Property", "Religious Space"]
counts = [121, 15, 7, 1, 1]
colors_own = ["#0D9488", "#14B8A6", "#F97316", "#EF4444", "#8B5CF6"]
bars = ax1.bar(cats, counts, color=colors_own, edgecolor="white", linewidth=0.8, width=0.62)
for b, c in zip(bars, counts):
    pct = c / sum(counts) * 100
    ax1.text(b.get_x() + b.get_width()/2, c + 2.5, f"{c}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#0F172A")
ax1.set_ylim(0, 148)
ax1.set_facecolor("#F8FAFC")
ax1.set_ylabel("Number of Polling Units (n = 145 classified)", fontsize=10)
ax1.set_title("A. Premises Ownership (INEC Compliance Audit)", fontsize=11.5, fontweight="bold", loc="left", pad=10)
ax1.tick_params(axis="x", labelsize=9, rotation=15)
ax1.grid(axis="y", linestyle="--", alpha=0.5, color="#CBD5E1")
ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)

#Panel B: Old vs New Polling Units + Police Station Drive-Time note
pu_types = ["Newly Created\n('Voting Points'*)", "Old / Existing\nPolling Units"]
pu_vals = [84, 75]
b2 = ax2.bar(pu_types, pu_vals, color=["#2563EB", "#475569"], width=0.55, edgecolor="white")
for b, v in zip(b2, pu_vals):
    ax2.text(b.get_x() + b.get_width()/2, v + 2.0, f"{v}\n({v/159*100:.1f}%)", ha="center", va="bottom", fontsize=10, fontweight="bold", color="#0F172A")
ax2.set_ylim(0, 108)
ax2.set_facecolor("#F8FAFC")
ax2.set_ylabel("Mapped Polling Units (n = 159)", fontsize=10)
ax2.set_title("B. Old vs New Polling Units (8 Wards)", fontsize=11.5, fontweight="bold", loc="left", pad=10)
ax2.grid(axis="y", linestyle="--", alpha=0.5, color="#CBD5E1")
ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
ax2.text(0.5, -0.32, "*98% shared locations with existing PUs;\nonly 3 in 10 residents knew they existed.",
         transform=ax2.transAxes, ha="center", fontsize=8.3, color="#64748B", style="italic")

fig.suptitle("Eket LGA Spatial Polling-Unit Audit: 93.8% Public Sites vs 6.2% Non-Compliant",
             fontsize=13.5, fontweight="bold", x=0.04, ha="left", y=1.01, color="#0F172A")
fig.text(0.04, 0.94, "Source: Ekpa, Udoh & Eyoefen (2023), IJEGEO 10(4):170–178 (Dergipark #3174309) · Akwa Ibom State, Nigeria",
         fontsize=9, color="#64748B")
plt.tight_layout(rect=[0, 0.05, 1, 0.92])
plt.savefig("outputs/05_eket_ownership_dergipark.png", dpi=200, bbox_inches="tight")
plt.close(fig)
print("Saved outputs/05_eket_ownership_dergipark.png")

#INTERACTIVE HIERARCHY TREEMAP (Nigeria → Zone → State → LGA, all 774 LGAs)

tree_map = lgas.copy()
tree_map["country"] = "Nigeria"
tree_map["state_label"] = tree_map["state_name"].str.title()
tree_map["lga_label"] = tree_map["lga_name"].str.title()

fig6 = px.treemap(
    tree_map,
    path=["country", "zone", "state_label", "lga_label"],
    values="inventory",
    color="winner",
    color_discrete_map=PARTY_COLORS,
    hover_data={
        "four_party": ":,",
        "polling_units_included": ":,",
        "coverage_pct": ":.1f",
        "apc_pct": ":.1f",
        "pdp_pct": ":.1f",
        "lp_pct": ":.1f",
        "nnpp_pct": ":.1f",
    },
)
fig6.update_traces(
    root_color="#E2E8F0",
    hovertemplate=(
        "<b>%{label}</b><br>"
        "PU Inventory: <b>%{value:,}</b><br>"
        "Leader: %{color}<br>"
        "Click to drill down / zoom out"
        "<extra></extra>"
    ),
    textinfo="label+value",
    marker=dict(line=dict(width=1.0, color="white")),
)
fig6.update_layout(
    title=dict(
        text="<b>Interactive Hierarchy Treemap: Nigeria → Zone → State → LGA (176,846 PUs)</b><br><span style='font-size:13px;color:#475569'>Rectangle size = Polling-Unit Inventory · Color = Leading Party (2023 Rollup) · Click any box to drill down</span>",
        x=0.02, y=0.96, font=dict(size=17, color="#0F172A")
    ),
    paper_bgcolor="#FFFFFF",
    height=740,
    margin=dict(l=10, r=10, t=88, b=20),
)
fig6.write_html("outputs/06_hierarchy_treemap.html", include_plotlyjs="cdn")
print("Saved outputs/06_hierarchy_treemap.html")

#INTERACTIVE STATE → LGA → WARD TREEMAP (sample of top 4 populous states: Lagos, Kano, Kaduna, Rivers + Abia)
wards = pd.DataFrame(wards_raw)
wards["state_norm"] = wards["state_name"].apply(norm_name)
wards["zone"] = wards["state_norm"].map(ZONE_MAP)
wards["state_label"] = wards["state_name"].str.title()
wards["lga_label"] = wards["lga_name"].str.title()
wards["ward_label"] = wards["ward_name"].str.title()
wards["count"] = 1

#Merging LGA winner/coverage for color
wards = wards.merge(
    lgas[["state_code", "lga_code", "winner", "coverage_pct", "inventory"]],
    on=["state_code", "lga_code"], how="left"
)
#Focusing on 4 flagship states across regions so all individual wards render super crisply
focus_states = ["LAGOS", "KANO", "RIVERS", "ABIA"]
w_focus = wards[wards["state_norm"].isin(focus_states)].copy()

fig6b = px.treemap(
    w_focus,
    path=["state_label", "lga_label", "ward_label"],
    values="count",
    color="coverage_pct",
    color_continuous_scale=[[0.0, "#DC2626"], [0.80, "#FBBF24"], [0.95, "#34D399"], [1.0, "#059669"]],
    range_color=[75, 100],
    hover_data={"winner": True, "coverage_pct": ":.1f", "inventory": ":,"},
)
fig6b.update_traces(
    root_color="#E2E8F0",
    hovertemplate="<b>%{label}</b><br>Wards: %{value:,}<br>LGA Coverage: %{color:.1f}%<extra></extra>",
    textinfo="label",
    marker=dict(line=dict(width=0.6, color="white")),
)
fig6b.update_layout(
    title=dict(
        text="<b>State → LGA → Ward Drill-Down Treemap (Lagos, Kano, Rivers & Abia)</b><br><span style='font-size:13px;color:#475569'>1,228 wards across 4 key states · Sized by ward count · Colored by LGA polling-unit coverage % · Click to zoom in</span>",
        x=0.02, y=0.96, font=dict(size=17, color="#0F172A")
    ),
    coloraxis_colorbar=dict(title="LGA Cov. %"),
    paper_bgcolor="#FFFFFF",
    height=740,
    margin=dict(l=10, r=10, t=88, b=20),
)
fig6b.write_html("outputs/06_ward_hierarchy_treemap.html", include_plotlyjs="cdn")
print("Saved outputs/06_ward_hierarchy_treemap.html")

#Print quick exact stats for verification of summaries
print("\n=== VERIFICATION STATS ===")
print("Top 3 voter register growth states:")
print(states.sort_values("pct_increase", ascending=False)[["state_name", "pct_increase", "net_increase"]].head(3).to_string(index=False))
print("State winner counts:", states["winner"].value_counts().to_dict())
print("LGA winner counts:", lgas["winner"].value_counts().to_dict())
print("Total wards in focus states (Lagos, Kano, Rivers, Abia):", len(w_focus))
print("Total wards nationally:", len(wards))
print("ALL VISUALIZATIONS COMPLETE!") 