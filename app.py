import io
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy.cluster.hierarchy import dendrogram as scipy_dendrogram
from scipy.cluster.hierarchy import fcluster, linkage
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
    .hero-banner h1 { color: white; margin: 0; font-size: 1.85rem; letter-spacing: -0.3px; }
    .hero-banner p { color: #e0f2f1; margin: 0.35rem 0 0 0; font-size: 0.95rem; }
    div[data-testid="metric-container"] {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-left: 5px solid #1b5e20;
        padding: 0.6rem 0.9rem;
        border-radius: 10px;
        box-shadow: 0 2px 6px rgba(0,0,0,0.04);
    }
    .stTabs [data-baseweb="tab-list"] { gap: 6px; flex-wrap: wrap; }
    .stTabs [data-baseweb="tab"] {
        background-color: #f1f5f9;
        border-radius: 8px 8px 0 0;
        padding: 7px 12px;
        font-weight: 600;
        font-size: 0.86rem;
    }
    .stTabs [aria-selected="true"] {
        background-color: #0d3b66 !important;
        color: white !important;
    }
    </style>
    <div class="hero-banner">
        <h1>🌾 Ultra-Pro Predictive Breeding &amp; Trial Analysis Portal</h1>
        <p>Multi-Sheet Excel • Single/Multi-Location Normalization • Cluster-Colored Dendrogram • GCA/SCA (+Yield Adv &amp; N Crosses) • Predictive Crossing Plan (Yield &amp; DFF) • 4-View GGE &amp; AMMI • Multi-User Ready</p>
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
# HELPER: SWITCHABLE 2D RANKING CHART
# ==========================================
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
  d[y_col] = d[y_col].fillna("Unknown").astype(str)
  if text_col and text_col in d.columns:
    d[text_col] = d[text_col].fillna("").astype(str)

  if style == "Vertical Bar":
    fig = px.bar(
        d,
        x=y_col,
        y=x_col,
        color=color_col,
        text=text_col if text_col else None,
        color_continuous_scale=color_scale if color_col else None,
        color_discrete_sequence=color_seq,
        text_auto=None if text_col else text_fmt,
        title=title,
    )
    fig.update_layout(
        xaxis={
            "categoryorder": "total ascending" if ascending else "total descending",
            "tickangle": -45,
        },
        plot_bgcolor="white",
    )
  elif style == "Lollipop / Dot Plot":
    fig = go.Figure()
    vals = pd.to_numeric(d[x_col], errors="coerce").fillna(0).values
    cats = d[y_col].astype(str).values
    labels = (
        d[text_col].astype(str).values
        if text_col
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
            text=labels,
            textposition="middle right",
            textfont=dict(size=10),
            marker=dict(
                size=10, color=base_color, line=dict(width=1, color="white")
            ),
            name=str(x_col),
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title=str(x_col),
        yaxis_title=str(y_col),
        yaxis={
            "categoryorder": "total ascending" if ascending else "total descending"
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
        text=text_col if text_col else None,
        color_continuous_scale=color_scale if color_col else None,
        color_discrete_sequence=color_seq,
        text_auto=None if text_col else text_fmt,
        title=title,
    )
    if text_col:
      fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_layout(
        yaxis={
            "categoryorder": "total ascending" if ascending else "total descending"
        },
        plot_bgcolor="white",
        height=max(420, min(950, len(d) * 22)),
    )
  return fig


# ==========================================
# HELPER: CLUSTER-COLORED HIERARCHICAL DENDROGRAM
# ==========================================
def build_colored_dendrogram(feat_df, n_clusters):
  Z = linkage(feat_df.values, method="ward")
  leaf_names = [str(x) for x in feat_df.index.tolist()]
  dn = scipy_dendrogram(
      Z,
      labels=leaf_names,
      no_plot=True,
      color_threshold=0,
  )
  clusters = fcluster(Z, t=n_clusters, criterion="maxclust")
  leaf_cluster_map = {leaf_names[i]: int(clusters[i]) for i in range(len(leaf_names))}

  fig = go.Figure()
  x_coords = dn["icoord"]
  y_coords = dn["dcoord"]
  leaves = dn["leaves"]
  leaf_labels = [leaf_names[i] for i in leaves]

  for xs, ys in zip(x_coords, y_coords):
    mid_x = float(np.mean(xs))
    leaf_idx = int(np.clip(round((mid_x - 5.0) / 10.0), 0, len(leaves) - 1))
    cl_id = leaf_cluster_map[leaf_labels[leaf_idx]]
    clr = ENV_PALETTE[(cl_id - 1) % len(ENV_PALETTE)]
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=ys,
            mode="lines",
            line=dict(color=clr, width=2.2),
            showlegend=False,
            hoverinfo="skip",
        )
    )

  for c in range(1, n_clusters + 1):
    clr = ENV_PALETTE[(c - 1) % len(ENV_PALETTE)]
    fig.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            mode="lines",
            line=dict(color=clr, width=3),
            name=f"Cluster {c}",
        )
    )

  tick_vals = [5 + 10 * i for i in range(len(leaf_labels))]
  fig.update_layout(
      title=f"Cluster-Colored Hierarchical Dendrogram (K = {n_clusters} Clusters)",
      xaxis=dict(
          tickmode="array",
          tickvals=tick_vals,
          ticktext=leaf_labels,
          tickangle=-45,
      ),
      yaxis_title="Ward Distance",
      plot_bgcolor="white",
      height=500,
      legend=dict(
          orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5
      ),
  )
  return fig, leaf_cluster_map


# ==========================================
# HELPER: SAMPLE EXCEL TEMPLATE
# ==========================================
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
    sample_df.head(50).to_excel(writer, sheet_name="Subset_Demo", index=False)
  return buffer.getvalue()


# ==========================================
# SIDEBAR CONTROL PANEL (MULTI-USER ISOLATED)
# ==========================================
st.sidebar.header("📁 Data Input & Multi-Sheet")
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


@st.cache_data(show_spinner=False)
def get_excel_sheet_names(file_bytes):
  xl = pd.ExcelFile(io.BytesIO(file_bytes))
  return [str(s) for s in xl.sheet_names]


@st.cache_data(show_spinner=False)
def load_sheet_data(file_bytes, file_name, sheet_name=None):
  if str(file_name).lower().endswith(".xlsx"):
    return pd.read_excel(io.BytesIO(file_bytes), sheet_name=sheet_name)
  return pd.read_csv(io.BytesIO(file_bytes))


if uploaded_file is not None:
  try:
    file_bytes = uploaded_file.getvalue()
    selected_sheet = None
    if str(uploaded_file.name).lower().endswith(".xlsx"):
      sheet_names = get_excel_sheet_names(file_bytes)
      selected_sheet = st.sidebar.selectbox(
          "📑 Select Excel Sheet:", sheet_names, index=0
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
          if name.lower() in str(col).lower():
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

    def clean_id_series(series):
      s = series.fillna("CHECK_OR_UNKNOWN").astype(str)
      s = s.str.replace(r"\.0$", "", regex=True).str.strip()
      is_empty = s.str.lower().isin(["none", "nan", "na", "null", ""])
      s = s.mask(is_empty, "CHECK_OR_UNKNOWN")
      return s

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
        if any(k in str(c).lower() for k in ["yield", "dff", "flower"])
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

    # SINGLE- OR MULTI-LOCATION NORMALIZATION
    st.sidebar.header("📏 Normalization & Location Filter")
    all_locs = sorted(raw_clean_df[env_col].astype(str).unique().tolist())
    loc_scope = st.sidebar.radio(
        "Location Scope for Analysis:",
        ["Multi-Location (All/Selected)", "Single Location Only"],
    )
    if loc_scope == "Single Location Only":
      selected_locs = [
          st.sidebar.selectbox("Select Single Location:", all_locs, index=0)
      ]
    else:
      selected_locs = st.sidebar.multiselect(
          "Select Location(s):", all_locs, default=all_locs
      )
      if not selected_locs:
        st.warning("⚠️ Select at least one location.")
        st.stop()

    raw_clean_df = raw_clean_df[
        raw_clean_df[env_col].astype(str).isin(selected_locs)
    ].copy()

    norm_mode = st.sidebar.radio(
        "Normalization Method:",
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
        clean_df[genotype_col].astype(str).unique().tolist()
    )
    auto_checks = [
        str(e)
        for e in all_entries_sorted
        if e
        in raw_clean_df[
            (raw_clean_df[line_col] == "CHECK_OR_UNKNOWN")
            | (raw_clean_df[tester_col] == "CHECK_OR_UNKNOWN")
        ][genotype_col]
        .astype(str)
        .unique()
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
      chk_df = entry_stats[
          entry_stats[genotype_col].astype(str).isin(selected_checks)
      ]
      if not chk_df.empty:
        best_check_val = float(chk_df["Mean"].max())
        best_check_name = str(chk_df.loc[chk_df["Mean"].idxmax(), genotype_col])

    # Top KPI Metrics
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Observations", len(clean_df))
    m2.metric("Entries", clean_df[genotype_col].nunique())
    m3.metric("Active Locations", n_envs)
    m4.metric("Replications (r)", n_reps_used)
    m5.metric("Heritability (H²)", f"{h2_broad:.2f}")
    m6.metric("GAM% (i=5%)", f"{gam_pct:.1f}%")

    # Navigation Tabs (12 Total)
    (
        tab1,
        tab2,
        tab3,
        tab4,
        tab5,
        tab6,
        tab7,
        tab8,
        tab9,
        tab10,
        tab11,
        tab12,
    ) = st.tabs([
        "📊 Normality, CV% & H²",
        "🏆 Yield Adv. (5 Checks)",
        "⚖️ WAASBY Stability",
        "🎯 MGIDI Multi-Trait",
        "🧬 GCA/SCA (+Adv & Crosses)",
        "🔮 Genomic & Locus Effects",
        "🧪 Predictive Crossing Plan",
        "📈 Modern GGE, AMMI & RN",
        "🎨 Elite Contrast & 4-Quad",
        "🌳 Cluster Dendrogram",
        "🖼️ Custom Image Gallery",
        "📄 Complete Final Report",
    ])

    # ====================================================
    # TAB 1: NORMALITY, LOCATION CV%, HERITABILITY, BOX & VIOLIN
    # ====================================================
    with tab1:
      st.subheader(
          f"📊 Normality, Location CV% vs. Heritability (H²), Box & Violin:"
          f" {primary_trait}"
      )
      gp1, gp2, gp3, gp4, gp5 = st.columns(5)
      gp1.metric("Genotypic Var (σ²G)", f"{var_g:.2f}")
      gp2.metric("Phenotypic Var (σ²P)", f"{var_p:.2f}")
      gp3.metric("GCV (%)", f"{gcv_pct:.2f}%")
      gp4.metric("PCV (%)", f"{pcv_pct:.2f}%")
      gp5.metric("Entry-Mean H²", f"{h2_broad:.3f}")

      loc_rows = []
      for loc, g in raw_clean_df.groupby(env_col):
        vals = g[primary_trait].dropna().values
        if len(vals) >= 3:
          mean_v = float(np.mean(vals))
          sd_v = float(np.std(vals, ddof=1))
          cv_pct = (sd_v / mean_v * 100) if mean_v != 0 else np.nan
          w_stat, p_val = shapiro(vals[:5000])
          l_grp = g.groupby(genotype_col)[primary_trait].agg(["mean", "std"])
          l_vp = float(l_grp["mean"].var()) if len(l_grp) > 1 else 0.0
          l_ve = float((l_grp["std"].fillna(0) ** 2).mean())
          l_r = max(1, int(g[rep_col].nunique()))
          l_vg = max(0.0, l_vp - l_ve / l_r)
          l_h2 = (l_vg / (l_vg + l_ve / l_r)) if (l_vg + l_ve / l_r) > 0 else 0.0
          quality = (
              "Excellent (<10%)"
              if cv_pct < 10
              else ("Good (10–20%)" if cv_pct <= 20 else "High Error (>20%)")
          )
          loc_rows.append({
              "Location": str(loc),
              "N": len(vals),
              "Reps": l_r,
              "Mean": round(mean_v, 2),
              "SD": round(sd_v, 2),
              "CV%": round(cv_pct, 2),
              "Loc_H2": round(l_h2, 3),
              "Quality": quality,
              "Shapiro_W": round(w_stat, 4),
              "p_value": round(p_val, 4),
              "Normality": "Normal (p>0.05)" if p_val > 0.05 else "Non-Normal",
              "Skewness": round(float(skew(vals)), 3),
              "Kurtosis": round(float(kurtosis(vals)), 3),
          })
      loc_cv_df = pd.DataFrame(loc_rows)
      st.dataframe(loc_cv_df, use_container_width=True)

      c1, c2 = st.columns(2)
      with c1:
        if not loc_cv_df.empty:
          fig_cvh = go.Figure()
          fig_cvh.add_trace(
              go.Bar(
                  x=loc_cv_df["Location"],
                  y=loc_cv_df["CV%"],
                  name="CV (%)",
                  marker_color="#1565c0",
                  text=loc_cv_df["CV%"].round(1),
                  textposition="outside",
              )
          )
          fig_cvh.add_trace(
              go.Scatter(
                  x=loc_cv_df["Location"],
                  y=loc_cv_df["Loc_H2"],
                  name="Heritability (H²)",
                  yaxis="y2",
                  mode="lines+markers+text",
                  text=loc_cv_df["Loc_H2"].round(2),
                  textposition="top center",
                  line=dict(color="#2e7d32", width=3),
                  marker=dict(size=10),
              )
          )
          fig_cvh.update_layout(
              title="Location CV% vs. Heritability (H²)",
              yaxis=dict(title="CV (%)"),
              yaxis2=dict(
                  title="Heritability (H²)",
                  overlaying="y",
                  side="right",
                  range=[0, 1.1],
              ),
              plot_bgcolor="white",
              legend=dict(orientation="h", y=1.12),
          )
          st.plotly_chart(fig_cvh, use_container_width=True)

      with c2:
        vals_all = clean_df[primary_trait].dropna().values
        (osm, osr), (slope, intercept, r_qq) = probplot(vals_all, dist="norm")
        fig_qq = go.Figure()
        fig_qq.add_trace(
            go.Scatter(
                x=osm,
                y=osr,
                mode="markers",
                name="Observed",
                marker=dict(color="#1565c0", size=5),
            )
        )
        fig_qq.add_trace(
            go.Scatter(
                x=osm,
                y=slope * osm + intercept,
                mode="lines",
                name="Normal Line",
                line=dict(color="#d32f2f", dash="dash"),
            )
        )
        fig_qq.update_layout(
            title=f"Normal Q-Q Plot ({norm_mode}) — R = {r_qq:.3f}",
            xaxis_title="Theoretical Quantiles",
            yaxis_title=f"Ordered {primary_trait}",
            plot_bgcolor="white",
        )
        st.plotly_chart(fig_qq, use_container_width=True)

      c3, c4 = st.columns(2)
      with c3:
        st.plotly_chart(
            px.box(
                clean_df,
                x=env_col,
                y=primary_trait,
                color=env_col,
                color_discrete_sequence=ENV_PALETTE,
                points="all",
                title=f"Boxplot by Location ({norm_mode})",
            ).update_layout(plot_bgcolor="white"),
            use_container_width=True,
        )
      with c4:
        st.plotly_chart(
            px.violin(
                clean_df,
                x=env_col,
                y=primary_trait,
                color=env_col,
                color_discrete_sequence=ENV_PALETTE,
                box=True,
                points="outliers",
                title=f"Violin Plot by Location ({norm_mode})",
            ).update_layout(plot_bgcolor="white"),
            use_container_width=True,
        )

      if len(trait_cols) >= 2:
        st.plotly_chart(
            px.imshow(
                clean_df[trait_cols].corr(),
                text_auto=".2f",
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                title="Trait Correlation Matrix Heatmap (Pearson r)",
            ).update_layout(plot_bgcolor="white"),
            use_container_width=True,
        )

    # ====================================================
    # TAB 2: YIELD ADVANTAGE OVER UP TO 5 CHECKS
    # ====================================================
    with tab2:
      st.subheader(
          f"🏆 Yield Advantage Over Up to 5 Commercial Checks: {primary_trait}"
      )
      tc1, tc2 = st.columns([2, 1])
      with tc1:
        top_n_chk = st.slider(
            "Select Top N Entries (Tab 2):", 5, 60, 15, step=5, key="slider_t2"
        )
      with tc2:
        sel_frac = st.slider("Selection Intensity (Top %):", 5, 50, 15, step=5)

      if selected_checks:
        pct_cols = []
        for chk in selected_checks:
          chk_rows = entry_stats.loc[
              entry_stats[genotype_col].astype(str) == str(chk), "Mean"
          ]
          if chk_rows.empty:
            continue
          chk_val = float(chk_rows.values[0])
          col_name = f"% Adv vs {chk}"
          entry_stats[col_name] = (
              ((entry_stats["Mean"] - chk_val) / abs(chk_val) * 100)
              if chk_val != 0
              else 0.0
          )
          pct_cols.append(col_name)

        entry_stats["Adv_vs_BestCheck"] = entry_stats["Mean"] - best_check_val
        entry_stats["Pct_Adv_vs_BestCheck"] = (
            (entry_stats["Mean"] - best_check_val) / abs(best_check_val) * 100
            if best_check_val != 0
            else 0.0
        )

        if pct_cols:
          top_sub = entry_stats.sort_values("Mean", ascending=False).head(
              top_n_chk
          )
          melted_chk = top_sub.melt(
              id_vars=[genotype_col],
              value_vars=pct_cols,
              var_name="Check Comparison",
              value_name="% Advantage",
          )
          fig_multi_chk = px.bar(
              melted_chk,
              x=genotype_col,
              y="% Advantage",
              color="Check Comparison",
              color_discrete_sequence=ENV_PALETTE,
              barmode="group",
              title=f"Top {top_n_chk} Entries: % Yield Advantage Across {len(pct_cols)} Checks",
              text_auto=".1f",
          )
          fig_multi_chk.add_hline(y=0, line_dash="dash", line_color="black")
          fig_multi_chk.update_layout(
              plot_bgcolor="white", xaxis={"tickangle": -45}
          )
          st.plotly_chart(fig_multi_chk, use_container_width=True)
      else:
        st.info("👈 Select 1 to 5 Check Hybrid(s) in the sidebar.")

      st.dataframe(
          entry_stats.sort_values("Mean", ascending=False).head(top_n_chk),
          use_container_width=True,
      )

    # ====================================================
    # TAB 3: WAASBY SCORE
    # ====================================================
    with tab3:
      st.subheader(f"⚖️ WAASBY Stability & Productivity Index: {primary_trait}")
      gxe_piv = clean_df.pivot_table(
          index=genotype_col,
          columns=env_col,
          values=primary_trait,
          aggfunc="mean",
      )
      if gxe_piv.shape[1] >= 2 and gxe_piv.shape[0] >= 3:
        w1, w2 = st.columns(2)
        with w1:
          top_n_wb = st.slider(
              "Select Top N Entries (Tab 3):", 5, 60, 20, step=5, key="slider_t3"
          )
        with w2:
          w_y = st.slider("Weight for Performance (Y):", 0, 100, 60, step=5)
        w_s = 100 - w_y

        mat = gxe_piv.fillna(gxe_piv.mean())
        g_mean = mat.mean(axis=1)
        e_mean = mat.mean(axis=0)
        grand_m = mat.values.mean()
        gxe_int = mat.sub(g_mean, axis=0).sub(e_mean, axis=1) + grand_m
        U, S, Vt = np.linalg.svd(gxe_int.values, full_matrices=False)
        ev_weights = (
            (S**2) / np.sum(S**2) if np.sum(S**2) > 0 else np.ones_like(S)
        )
        waasb_vals = np.sum(np.abs(U) * ev_weights, axis=1)
        y_vals = g_mean.values
        r_y = (
            (y_vals - y_vals.min()) / (y_vals.max() - y_vals.min()) * 100
            if (y_vals.max() - y_vals.min()) > 0
            else np.full_like(y_vals, 50.0)
        )
        r_s = (
            (waasb_vals.max() - waasb_vals)
            / (waasb_vals.max() - waasb_vals.min())
            * 100
            if (waasb_vals.max() - waasb_vals.min()) > 0
            else np.full_like(waasb_vals, 50.0)
        )
        waasby_df = pd.DataFrame({
            genotype_col: mat.index.astype(str),
            "Mean_Performance": y_vals,
            "WAASB_Score": waasb_vals,
            "WAASBY": (r_y * w_y + r_s * w_s) / 100.0,
        }).sort_values("WAASBY", ascending=False)

        wc1, wc2 = st.columns(2)
        with wc1:
          st.plotly_chart(
              render_ranking_chart(
                  waasby_df.head(top_n_wb),
                  "WAASBY",
                  genotype_col,
                  f"Top {top_n_wb} WAASBY ({w_y}/{w_s})",
                  style=global_chart_style,
                  color_col="WAASBY",
                  color_scale="Turbo",
                  ascending=True,
              ),
              use_container_width=True,
          )
        with wc2:
          fig_ws = px.scatter(
              waasby_df,
              x="WAASB_Score",
              y="Mean_Performance",
              hover_name=genotype_col,
              color="WAASBY",
              color_continuous_scale="Plasma",
              title="WAASB vs. Mean Performance",
          )
          fig_ws.add_hline(y=grand_m, line_dash="dash")
          fig_ws.update_layout(plot_bgcolor="white")
          st.plotly_chart(fig_ws, use_container_width=True)
        st.dataframe(waasby_df.head(top_n_wb), use_container_width=True)
      else:
        st.info("ℹ️ WAASBY requires ≥ 2 environments and ≥ 3 genotypes.")

    # ====================================================
    # TAB 4: MGIDI
    # ====================================================
    with tab4:
      st.subheader("🎯 MGIDI — Multi-Trait Genotype-Ideotype Distance Index")
      if len(trait_cols) >= 2:
        top_n_mg = st.slider(
            "Select Top N Genotypes (Tab 4):", 5, 60, 20, step=5, key="slider_t4"
        )
        dir_cols = st.columns(len(trait_cols))
        directions = {}
        for i, t in enumerate(trait_cols):
          with dir_cols[i]:
            directions[t] = st.selectbox(
                f"Goal for {t}:",
                ["Higher is Better", "Lower is Better"],
                index=1 if "dff" in str(t).lower() or "day" in str(t).lower() else 0,
                key=f"dir_{t}",
            )
        mg_df = (
            clean_df.groupby(genotype_col)[trait_cols]
            .mean()
            .fillna(clean_df[trait_cols].mean())
        )
        scaled = pd.DataFrame(index=mg_df.index)
        for t in trait_cols:
          col_min, col_max = mg_df[t].min(), mg_df[t].max()
          rng = (col_max - col_min) if (col_max - col_min) > 0 else 1.0
          scaled[t] = (
              (mg_df[t] - col_min) / rng * 100.0
              if directions[t] == "Higher is Better"
              else (col_max - mg_df[t]) / rng * 100.0
          )
        fa = FactorAnalysis(n_components=min(2, len(trait_cols)), random_state=42)
        f_scores = fa.fit_transform(scaled.values)
        ideotype = f_scores.max(axis=0)
        mgidi_df = pd.DataFrame({
            genotype_col: mg_df.index.astype(str),
            "MGIDI": np.sqrt(np.sum((f_scores - ideotype) ** 2, axis=1)),
        }).sort_values("MGIDI", ascending=True)

        mc1, mc2 = st.columns(2)
        with mc1:
          st.plotly_chart(
              render_ranking_chart(
                  mgidi_df.head(top_n_mg),
                  "MGIDI",
                  genotype_col,
                  f"Top {top_n_mg} MGIDI (Lower = Better)",
                  style=global_chart_style,
                  color_col="MGIDI",
                  color_scale="Tealgrn_r",
                  text_fmt=".2f",
                  ascending=False,
              ),
              use_container_width=True,
          )
        with mc2:
          top_rad = mgidi_df.head(min(8, top_n_mg))[genotype_col].tolist()
          fig_rad = go.Figure()
          for idx, g in enumerate(top_rad):
            fig_rad.add_trace(
                go.Scatterpolar(
                    r=scaled.loc[g, trait_cols].values,
                    theta=trait_cols,
                    fill="toself",
                    name=str(g),
                    line=dict(color=ENV_PALETTE[idx % len(ENV_PALETTE)]),
                )
            )
          fig_rad.update_layout(
              polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
              title=f"Top {len(top_rad)} MGIDI Ideotype Radar",
          )
          st.plotly_chart(fig_rad, use_container_width=True)
        st.dataframe(mgidi_df.head(top_n_mg), use_container_width=True)
      else:
        st.info("Select ≥ 2 traits in the sidebar to compute MGIDI.")

    # ====================================================
    # TAB 5: GCA / SCA WITH ON-CHART LABELS (N CROSSES & +YIELD ADV%)
    # ====================================================
    with tab5:
      st.subheader(
          f"🧬 GCA & SCA with Cross Counts & +% Yield Advantage (vs"
          f" {best_check_name})"
      )
      if lt_valid_df.empty:
        st.warning("⚠️ No valid Line × Tester crosses found.")
      else:
        top_n_gca = st.slider(
            "Select Top N Parents (Tab 5):", 5, 60, 20, step=5, key="slider_t5"
        )
        overall_lt = float(lt_valid_df[primary_trait].mean())

        gca_f = (
            lt_valid_df.groupby(line_col)
            .agg(
                N_Crosses=(tester_col, "nunique"),
                Mean_Yield=(primary_trait, "mean"),
            )
            .reset_index()
        )
        gca_f["GCA_Female"] = gca_f["Mean_Yield"] - overall_lt
        gca_f["EBV_Female"] = overall_lt + 2 * gca_f["GCA_Female"]
        adv_col = f"%_Adv_vs_{best_check_name}"
        gca_f[adv_col] = (
            (gca_f["Mean_Yield"] - best_check_val) / abs(best_check_val) * 100
            if best_check_val != 0
            else 0.0
        )
        gca_f["Label"] = gca_f.apply(
            lambda r: f"{r['GCA_Female']:+.1f} | n={int(r['N_Crosses'])} | {r[adv_col]:+.1f}%",
            axis=1,
        )
        gca_f["Status"] = np.where(
            gca_f["GCA_Female"] >= 0, "Positive (+)", "Negative (-)"
        )

        gca_m = (
            lt_valid_df.groupby(tester_col)
            .agg(
                N_Crosses=(line_col, "nunique"),
                Mean_Yield=(primary_trait, "mean"),
            )
            .reset_index()
        )
        gca_m["GCA_Male"] = gca_m["Mean_Yield"] - overall_lt
        gca_m["EBV_Male"] = overall_lt + 2 * gca_m["GCA_Male"]
        gca_m[adv_col] = (
            (gca_m["Mean_Yield"] - best_check_val) / abs(best_check_val) * 100
            if best_check_val != 0
            else 0.0
        )
        gca_m["Label"] = gca_m.apply(
            lambda r: f"{r['GCA_Male']:+.1f} | n={int(r['N_Crosses'])} | {r[adv_col]:+.1f}%",
            axis=1,
        )
        gca_m["Status"] = np.where(
            gca_m["GCA_Male"] >= 0, "Positive (+)", "Negative (-)"
        )

        cross_df = (
            lt_valid_df.groupby([line_col, tester_col, genotype_col])[
                primary_trait
            ]
            .mean()
            .reset_index()
            .merge(
                gca_f[[line_col, "GCA_Female", "N_Crosses"]].rename(
                    columns={"N_Crosses": "Line_Crosses"}
                ),
                on=line_col,
            )
            .merge(
                gca_m[[tester_col, "GCA_Male", "N_Crosses"]].rename(
                    columns={"N_Crosses": "Tester_Crosses"}
                ),
                on=tester_col,
            )
        )
        cross_df["SCA_Cross"] = (
            cross_df[primary_trait]
            - overall_lt
            - cross_df["GCA_Female"]
            - cross_df["GCA_Male"]
        )
        cross_df[adv_col] = (
            (cross_df[primary_trait] - best_check_val)
            / abs(best_check_val)
            * 100
            if best_check_val != 0
            else 0.0
        )

        var_gca = gca_f["GCA_Female"].var() + gca_m["GCA_Male"].var()
        var_sca = cross_df["SCA_Cross"].var()
        bakers = (
            (2 * var_gca) / (2 * var_gca + var_sca)
            if (2 * var_gca + var_sca) > 0
            else 0.0
        )
        st.metric("Baker's Ratio (2σ²GCA / (2σ²GCA + σ²SCA))", f"{bakers:.2f}")

        p1, p2 = st.columns(2)
        with p1:
          gf_top = gca_f.sort_values("GCA_Female", ascending=False).head(
              top_n_gca
          )
          st.plotly_chart(
              render_ranking_chart(
                  gf_top,
                  "GCA_Female",
                  line_col,
                  "Female Line GCA (Label: GCA | n=Crosses | % Adv)",
                  style=global_chart_style,
                  color_col="Status",
                  color_seq=["#2e7d32", "#c62828"],
                  text_col="Label",
                  ascending=True,
              ),
              use_container_width=True,
          )
          st.dataframe(gf_top.drop(columns=["Label"]), use_container_width=True)
        with p2:
          gm_top = gca_m.sort_values("GCA_Male", ascending=False).head(
              top_n_gca
          )
          st.plotly_chart(
              render_ranking_chart(
                  gm_top,
                  "GCA_Male",
                  tester_col,
                  "Male Tester GCA (Label: GCA | n=Crosses | % Adv)",
                  style=global_chart_style,
                  color_col="Status",
                  color_seq=["#1565c0", "#ef6c00"],
                  text_col="Label",
                  ascending=True,
              ),
              use_container_width=True,
          )
          st.dataframe(gm_top.drop(columns=["Label"]), use_container_width=True)

        sca_piv = cross_df.pivot_table(
            index=line_col,
            columns=tester_col,
            values="SCA_Cross",
            aggfunc="
