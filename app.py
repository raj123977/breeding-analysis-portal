import io
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
import plotly.graph_objects as go
from scipy.cluster.hierarchy import linkage
from scipy.spatial import ConvexHull
from scipy.stats import kurtosis, mannwhitneyu, pearsonr, probplot, shapiro, skew
from sklearn.cluster import KMeans
from sklearn.decomposition import FactorAnalysis, PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_predict
import streamlit as st

# ==========================================
# PAGE CONFIGURATION & ULTRA-PRO CSS THEME
# ==========================================
st.set_page_config(
    page_title="Ultra-Pro Predictive Breeding & Phenome Portal",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .hero-banner {
        background: linear-gradient(120deg, #0d3b66 0%, #1b5e20 55%, #00695c 100%);
        padding: 1.35rem 1.8rem;
        border-radius: 14px;
        color: white;
        margin-bottom: 1rem;
        box-shadow: 0 6px 18px rgba(0,0,0,0.14);
    }
    .hero-banner h1 { color: white; margin: 0; font-size: 1.85rem; }
    .hero-banner p { color: #e0f2f1; margin: 0.35rem 0 0 0; font-size: 0.95rem; }
    div[data-testid="metric-container"] {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-left: 5px solid #1b5e20;
        padding: 0.6rem 0.9rem;
        border-radius: 10px;
        box-shadow: 0 2px 6px rgba(0,0,0,0.04);
    }
    .stTabs [data-baseweb="tab-list"] { gap: 5px; flex-wrap: wrap; }
    .stTabs [data-baseweb="tab"] {
        background-color: #f1f5f9;
        border-radius: 8px 8px 0 0;
        padding: 7px 12px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .stTabs [aria-selected="true"] {
        background-color: #0d3b66 !important;
        color: white !important;
    }
    </style>
    <div class="hero-banner">
        <h1>🌾 Ultra-Pro Predictive Breeding &amp; Trial Portal</h1>
        <p>Multi-User Safe (10+ Concurrent) • Excel Sheet Selector • Single/Multi-Location Normalization • Predictive Crossing Plan (Yield &amp; DFF) • Cluster-Synced Dendrogram • Color-Coded GGE &amp; AMMI</p>
    </div>
    """,
    unsafe_allow_html=True,
)

ENV_PALETTE = [
    "#D32F2F",
    "#1565C0",
    "#2E7D32",
    "#EF6C00",
    "#6A1B9A",
    "#00838F",
    "#C2185B",
    "#F9A825",
    "#4E342E",
    "#0277BD",
    "#558B2F",
    "#283593",
]


# ==========================================
# HELPER: SAFE STRING CLEANING & NUMERIC COERCION
# ==========================================
def clean_id_series(series):
  s = series.astype(str).str.strip()
  is_null = series.isna() | s.str.lower().isin(
      ["none", "nan", "na", "n/a", "null", ""]
  )
  s = s.str.replace(r"\.0\$", "", regex=True)
  s = s.mask(is_null, "CHECK_OR_UNKNOWN")
  return s


def render_ranking_chart(
    df_in,
    x_col,
    y_col,
    title,
    style="Horizontal Bar",
    color_col=None,
    color_scale="Viridis",
    color_seq=None,
    text_col=None,
    text_fmt=".1f",
    ascending=False,
):
  d = df_in.copy()
  d[y_col] = d[y_col].astype(str)
  text_data = d[text_col] if text_col and text_col in d.columns else None

  if style == "Vertical Bar":
    fig = px.bar(
        d,
        x=y_col,
        y=x_col,
        color=color_col,
        color_continuous_scale=color_scale if color_col else None,
        color_discrete_sequence=color_seq,
        text=text_data if text_data is not None else None,
        text_auto=text_fmt if text_data is None else False,
        title=title,
    )
    fig.update_layout(
        xaxis={
            "categoryorder": "total ascending"
            if ascending
            else "total descending",
            "tickangle": -45,
        },
        plot_bgcolor="white",
    )
  elif style == "Lollipop / Dot Plot":
    fig = go.Figure()
    vals = d[x_col].values
    cats = d[y_col].values
    lbls = (
        text_data.values
        if text_data is not None
        else [f"{v:{text_fmt}}" for v in vals]
    )
    base_color = color_seq[0] if color_seq else "#1565C0"
    for cat, val in zip(cats, vals):
      fig.add_trace(
          go.Scatter(
              x=[0, val],
              y=[cat, cat],
              mode="lines",
              line=dict(color="#90a4ae", width=1.6),
              showlegend=False,
              hoverinfo="skip",
          )
      )
    fig.add_trace(
        go.Scatter(
            x=vals,
            y=cats,
            mode="markers+text",
            text=lbls,
            textposition="middle right",
            marker=dict(
                size=10, color=base_color, line=dict(width=1, color="white")
            ),
            name=x_col,
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title=x_col,
        yaxis_title=y_col,
        yaxis={
            "categoryorder": "total ascending"
            if ascending
            else "total descending"
        },
        plot_bgcolor="white",
        height=max(420, min(950, len(d) * 22)),
    )
  else:
    fig = px.bar(
        d,
        x=x_col,
        y=y_col,
        orientation="h",
        color=color_col,
        color_continuous_scale=color_scale if color_col else None,
        color_discrete_sequence=color_seq,
        text=text_data if text_data is not None else None,
        text_auto=text_fmt if text_data is None else False,
        title=title,
    )
    fig.update_layout(
        yaxis={
            "categoryorder": "total ascending"
            if ascending
            else "total descending"
        },
        plot_bgcolor="white",
        height=max(420, min(950, len(d) * 22)),
    )
  return fig


# ==========================================
# HELPER: SAMPLE EXCEL TEMPLATE (MULTI-SHEET)
# ==========================================
@st.cache_data
def generate_sample_template(include_markers=True):
  np.random.seed(42)
  lines = [f"Line_{i:02d}" for i in range(1, 21)]
  testers = [f"Tester_{j:02d}" for j in range(1, 4)]
  envs = ["KAR", "HYD", "DEL", "BLR"]
  reps = [1, 2, 3]

  data = []
  for env in envs:
    env_offset = {"KAR": 0, "HYD": 600, "DEL": -500, "BLR": 250}[env]
    for rep in reps:
      for line in lines:
        for tester in testers:
          row = {
              "Genotype_ID": f"{line} × {tester}",
              "Line": line,
              "Tester": tester,
              "Location_Env": env,
              "Replication": rep,
              "Trait_Yield kg/h": round(
                  np.random.normal(6500 + env_offset, 700), 2
              ),
              "Trait_DFF": int(np.random.normal(90, 4)),
              "Trait_PH_cm": round(np.random.normal(115, 10), 1),
          }
          if include_markers:
            for m in range(1, 11):
              row[f"M_SNP{m:02d}"] = np.random.choice(
                  [0, 1, 2], p=[0.25, 0.5, 0.25]
              )
          data.append(row)
      for c_idx, c_name in enumerate(
          ["27P37", "Check_A", "Check_B", "Check_C", "Check_D"]
      ):
        data.append({
            "Genotype_ID": c_name,
            "Line": None,
            "Tester": None,
            "Location_Env": env,
            "Replication": rep,
            "Trait_Yield kg/h": round(
                np.random.normal(6600 + env_offset + c_idx * 120, 350), 2
            ),
            "Trait_DFF": int(np.random.normal(89, 2)),
            "Trait_PH_cm": round(np.random.normal(112, 6), 1),
            **(
                {f"M_SNP{m:02d}": 1 for m in range(1, 11)}
                if include_markers
                else {}
            ),
        })

  sample_df = pd.DataFrame(data)
  buffer = io.BytesIO()
  with pd.ExcelWriter(buffer, engine="xlsxwriter") as writer:
    sample_df.to_excel(writer, sheet_name="Trial_Data", index=False)
    sample_df.head(40).to_excel(writer, sheet_name="Subset_Preview", index=False)
  return buffer.getvalue()


@st.cache_data
def get_excel_sheet_names(file_bytes):
  return pd.ExcelFile(io.BytesIO(file_bytes)).sheet_names


@st.cache_data
def load_sheet_data(file_bytes, file_name, sheet_name=None):
  if file_name.lower().endswith(".xlsx"):
    return pd.read_excel(io.BytesIO(file_bytes), sheet_name=sheet_name)
  return pd.read_csv(io.BytesIO(file_bytes))


# ==========================================
# SIDEBAR CONTROL PANEL
# ==========================================
st.sidebar.header("📁 Data Input & Sheet Selector")
c_t1, c_t2 = st.sidebar.columns(2)
with c_t1:
  st.download_button(
      "📥 Genomic Template",
      generate_sample_template(True),
      "breeding_template_genomic.xlsx",
      mime="application/vnd.ms-excel",
  )
with c_t2:
  st.download_button(
      "📥 Pheno Template",
      generate_sample_template(False),
      "breeding_template_pheno.xlsx",
      mime="application/vnd.ms-excel",
  )

uploaded_file = st.sidebar.file_uploader(
    "Upload Trial Dataset (.xlsx or .csv)", type=["xlsx", "csv"]
)

st.sidebar.header("🎨 Global Visual Controls")
global_chart_style = st.sidebar.selectbox(
    "Preferred 2D Chart Style:",
    ["Horizontal Bar", "Vertical Bar", "Lollipop / Dot Plot"],
)

if uploaded_file is not None:
  try:
    file_bytes = uploaded_file.getvalue()
    selected_sheet = None
    if uploaded_file.name.lower().endswith(".xlsx"):
      sheet_names = get_excel_sheet_names(file_bytes)
      selected_sheet = st.sidebar.selectbox(
          "📑 Select Excel Sheet to Analyze:", sheet_names, index=0
      )

    df = load_sheet_data(file_bytes, uploaded_file.name, selected_sheet).copy()
    cols = [str(c).strip() for c in df.columns.tolist()]
    df.columns = cols

    marker_cols = [
        c for c in cols if c.upper().startswith(("M_", "SNP_", "MARKER_"))
    ]
    has_genotypic_data = len(marker_cols) > 0

    def get_default_index(target_names, col_list, fallback=0):
      for name in target_names:
        for idx, col in enumerate(col_list):
          if name.lower() in col.lower():
            return idx
      return fallback

    st.sidebar.header("⚙️ Column Mapping")
    geno_idx = get_default_index(
        ["genotype", "entry", "hybrid", "variety"], cols, fallback=None
    )
    genotype_options = ["Auto-generate (Female × Male)"] + cols
    selected_geno_idx = (
        genotype_options.index(cols[geno_idx]) if geno_idx is not None else 0
    )

    genotype_col_choice = st.sidebar.selectbox(
        "Genotype / Entry ID:", genotype_options, index=selected_geno_idx
    )
    line_col = st.sidebar.selectbox(
        "Female Parent / Line:",
        cols,
        index=get_default_index(["line", "female", "parent1"], cols, 0),
    )
    tester_col = st.sidebar.selectbox(
        "Male Parent / Tester:",
        cols,
        index=get_default_index(
            ["tester", "male", "parent2"], cols, min(1, len(cols) - 1)
        ),
    )
    env_col = st.sidebar.selectbox(
        "Location / Environment:",
        cols,
        index=get_default_index(
            ["location", "loc", "env", "site"], cols, min(2, len(cols) - 1)
        ),
    )
    rep_col = st.sidebar.selectbox(
        "Replication / Block:",
        cols,
        index=get_default_index(
            ["replication", "rep", "block"], cols, min(3, len(cols) - 1)
        ),
    )

    df[line_col] = clean_id_series(df[line_col])
    df[tester_col] = clean_id_series(df[tester_col])
    df[env_col] = clean_id_series(df[env_col])
    df[rep_col] = clean_id_series(df[rep_col])

    if genotype_col_choice == "Auto-generate (Female × Male)":
      df["Genotype_ID"] = (
          df[line_col].astype(str) + " × " + df[tester_col].astype(str)
      )
      genotype_col = "Genotype_ID"
    else:
      genotype_col = genotype_col_choice
      df[genotype_col] = clean_id_series(df[genotype_col])

    ignore_cols = {
        line_col,
        tester_col,
        env_col,
        rep_col,
        genotype_col,
        "Genotype_ID",
    } | set(marker_cols)

    available_traits = [c for c in cols if c not in ignore_cols]
    if not available_traits:
      st.error("❌ No quantitative trait columns found.")
      st.stop()

    default_traits = [
        c
        for c in available_traits
        if any(k in c.lower() for k in ["yield", "dff", "flower"])
    ] or [available_traits[0]]
    trait_cols = st.sidebar.multiselect(
        "Target Trait(s):", available_traits, default=default_traits
    )
    if not trait_cols:
      st.warning("⚠️ Select at least one trait to analyze.")
      st.stop()

    primary_trait = st.sidebar.selectbox("🎯 Primary Focus Trait:", trait_cols)

    for t in trait_cols:
      df[t] = pd.to_numeric(df[t], errors="coerce")
    for m in marker_cols:
      df[m] = pd.to_numeric(df[m], errors="coerce")

    raw_clean_df = df.dropna(subset=[primary_trait]).copy()
    raw_clean_df = raw_clean_df[
        raw_clean_df[genotype_col] != "CHECK_OR_UNKNOWN"
    ]

    # AUTO-DETECT REPLICATIONS
    detected_reps = max(
        1,
        int(
            round(
                raw_clean_df.groupby([env_col, genotype_col])[rep_col]
                .nunique()
                .median()
            )
        ),
    )
    st.sidebar.header("🔁 Replications & Design")
    rep_mode = st.sidebar.radio(
        "Replication Consideration:",
        [f"Auto-Detected ({detected_reps} reps)", "Manual Override"],
    )
    n_reps_used = (
        st.sidebar.number_input("Set Replications (r):", 1, 20, detected_reps)
        if rep_mode == "Manual Override"
        else detected_reps
    )

    # SINGLE OR MULTI-LOCATION SELECTION & NORMALIZATION
    st.sidebar.header("📏 Location Filter & Normalization")
    all_locs = sorted(raw_clean_df[env_col].unique().tolist(), key=str)
    loc_scope = st.sidebar.radio(
        "Location Scope:",
        ["All Locations", "Single Location", "Selected Multi-Locations"],
    )
    if loc_scope == "Single Location":
      chosen_locs = [st.sidebar.selectbox("Choose Location:", all_locs)]
    elif loc_scope == "Selected Multi-Locations":
      chosen_locs = st.sidebar.multiselect(
          "Choose Locations:", all_locs, default=all_locs
      )
      if not chosen_locs:
        st.warning("Select at least one location.")
        st.stop()
    else:
      chosen_locs = all_locs

    raw_clean_df = raw_clean_df[raw_clean_df[env_col].isin(chosen_locs)].copy()

    norm_mode = st.sidebar.radio(
        "Location Normalization:",
        ["Raw Data (Original)", "Z-Score per Location", "% of Location Mean"],
    )

    clean_df = raw_clean_df.copy()
    if norm_mode == "Z-Score per Location":
      for t in trait_cols:
        gm = clean_df.groupby(env_col)[t].transform("mean")
        gs = clean_df.groupby(env_col)[t].transform("std").replace(0, 1)
        clean_df[t] = (clean_df[t] - gm) / gs
    elif norm_mode == "% of Location Mean":
      for t in trait_cols:
        gm = clean_df.groupby(env_col)[t].transform("mean").replace(0, 1)
        clean_df[t] = (clean_df[t] / gm) * 100.0

    # Up to 5 Commercial Checks
    all_entries_sorted = sorted(
        clean_df[genotype_col].unique().tolist(), key=str
    )
    auto_checks = [
        e
        for e in all_entries_sorted
        if e
        in raw_clean_df[
            (raw_clean_df[line_col] == "CHECK_OR_UNKNOWN")
            | (raw_clean_df[tester_col] == "CHECK_OR_UNKNOWN")
        ][genotype_col].unique()
    ]
    selected_checks = st.sidebar.multiselect(
        "Select Check Hybrid(s) (Up to 5):",
        all_entries_sorted,
        default=auto_checks[:5] if auto_checks else [],
        max_selections=5,
    )

    lt_valid_df = clean_df[
        (clean_df[line_col] != "CHECK_OR_UNKNOWN")
        & (clean_df[tester_col] != "CHECK_OR_UNKNOWN")
    ].copy()

    # Global Entry Stats & Heritability
    entry_stats = (
        clean_df.groupby(genotype_col)[primary_trait]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    entry_stats.columns = [genotype_col, "Mean", "SD", "Count"]
    entry_stats["SD"] = entry_stats["SD"].fillna(0)
    entry_stats["SE"] = entry_stats["SD"] / np.sqrt(entry_stats["Count"])

    n_envs = max(1, clean_df[env_col].nunique())
    grand_mean = float(clean_df[primary_trait].mean())
    var_p_entry = (
        float(entry_stats["Mean"].var()) if len(entry_stats) > 1 else 0.0
    )
    var_e_plot = float((entry_stats["SD"] ** 2).mean())
    denom = max(1, n_reps_used * n_envs)
    var_g = max(0.0, var_p_entry - (var_e_plot / denom))
    var_p = var_g + (var_e_plot / denom)
    h2_broad = (var_g / var_p) if var_p > 0 else 0.0
    gcv_pct = (
        (np.sqrt(var_g) / abs(grand_mean) * 100) if grand_mean != 0 else 0.0
    )
    pcv_pct = (
        (np.sqrt(var_p) / abs(grand_mean) * 100) if grand_mean != 0 else 0.0
    )
    ga_val = 2.06 * np.sqrt(var_p) * h2_broad
    gam_pct = (ga_val / abs(grand_mean) * 100) if grand_mean != 0 else 0.0
    entry_stats["BLUP"] = grand_mean + h2_broad * (
        entry_stats["Mean"] - grand_mean
    )

    best_check_val = grand_mean
    best_check_name = "Grand Mean"
    if selected_checks:
      chk_df = entry_stats[entry_stats[genotype_col].isin(selected_checks)]
      if not chk_df.empty:
        best_check_val = float(chk_df["Mean"].max())
        best_check_name = str(chk_df.loc[chk_df["Mean"].idxmax(), genotype_col])

    # Mode Banner
    sheet_label = f" | Sheet: **{selected_sheet}**" if selected_sheet else ""
    if has_genotypic_data:
      st.success(
          f"🧬 **GENOMIC + PHENOTYPIC MODE**{sheet_label} | Markers:"
          f" **{
