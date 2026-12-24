import io
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial import ConvexHull
from scipy.stats import (
    kurtosis,
    mannwhitneyu,
    pearsonr,
    probplot,
    shapiro,
    skew,
)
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
    .hero-banner p { color: #e0f2f1; margin: 0.35rem 0 0 0; font-size: 0.96rem; }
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
        padding: 7px 13px;
        font-weight: 600;
        font-size: 0.88rem;
    }
    .stTabs [aria-selected="true"] {
        background-color: #0d3b66 !important;
        color: white !important;
    }
    </style>
    <div class="hero-banner">
        <h1>🌾 Ultra-Pro Predictive Breeding &amp; Trial Analysis Portal</h1>
        <p>Live Cluster-Colored Dendrogram • GCA/SCA Diagrams with Cross Counts &amp; % Yield Adv. • CV% vs. Heritability (H²) • Elite vs. Bottom Box/Violin &amp; Tables • 4-View Color-Coded GGE &amp; AMMI</p>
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
# HELPER: SWITCHABLE 2D RANKING CHART WITH CUSTOM TEXT LABELS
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
  use_text = text_col if text_col and text_col in d.columns else None

  if style == "Vertical Bar":
    fig = px.bar(
        d,
        x=y_col,
        y=x_col,
        color=color_col,
        text=use_text,
        color_continuous_scale=color_scale if color_col else None,
        color_discrete_sequence=color_seq,
        text_auto=False if use_text else text_fmt,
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
    cats = d[y_col].astype(str).values
    labels = (
        d[use_text].astype(str).values
        if use_text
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
        height=max(420, min(950, len(d) * 24)),
    )
  else:  # Horizontal Bar
    fig = px.bar(
        d,
        x=x_col,
        y=y_col,
        orientation="h",
        color=color_col,
        text=use_text,
        color_continuous_scale=color_scale if color_col else None,
        color_discrete_sequence=color_seq,
        text_auto=False if use_text else text_fmt,
        title=title,
    )
    if use_text:
      fig.update_traces(textposition="outside")
    fig.update_layout(
        yaxis={
            "categoryorder": "total ascending"
            if ascending
            else "total descending"
        },
        plot_bgcolor="white",
        height=max(420, min(950, len(d) * 24)),
    )
  return fig


# ==========================================
# HELPER: CLUSTER-COLORED PLOTLY DENDROGRAM
# ==========================================
def build_colored_dendrogram(feat_matrix, labels, n_clusters):
  """Draws a hierarchical dendrogram where branch & leaf colors match exact K clusters."""
  Z = linkage(feat_matrix, method="ward")
  cluster_ids = fcluster(Z, t=n_clusters, criterion="maxclust")
  n = len(labels)

  # Map leaf order from DFS traversal of linkage matrix
  def get_leaf_order(node_id):
    if node_id < n:
      return [node_id]
    left = int(Z[node_id - n, 0])
    right = int(Z[node_id - n, 1])
    return get_leaf_order(left) + get_leaf_order(right)

  order = get_leaf_order(2 * n - 2)
  x_pos = {leaf: i for i, leaf in enumerate(order)}
  y_pos = {i: 0.0 for i in range(n)}
  node_clusters = {i: int(cluster_ids[i]) for i in range(n)}

  # Compute coordinates & cluster assignment for internal nodes
  for i in range(n - 1):
    left = int(Z[i, 0])
    right = int(Z[i, 1])
    dist = float(Z[i, 2])
    nid = n + i
    x_pos[nid] = 0.5 * (x_pos[left] + x_pos[right])
    y_pos[nid] = dist
    node_clusters[nid] = (
        node_clusters[left]
        if node_clusters[left] == node_clusters[right]
        else 0
    )

  fig = go.Figure()
  for i in range(n - 1):
    left = int(Z[i, 0])
    right = int(Z[i, 1])
    dist = float(Z[i, 2])
    nid = n + i
    c_id = node_clusters[nid]
    clr = ENV_PALETTE[(c_id - 1) % len(ENV_PALETTE)] if c_id > 0 else "#607d8b"
    fig.add_trace(
        go.Scatter(
            x=[x_pos[left], x_pos[left], x_pos[right], x_pos[right]],
            y=[y_pos[left], dist, dist, y_pos[right]],
            mode="lines",
            line=dict(color=clr, width=2.2),
            hoverinfo="skip",
            showlegend=False,
        )
    )

  # Add colored leaf markers matching clusters
  ordered_labels = [labels[idx] for idx in order]
  ordered_colors = [
      ENV_PALETTE[(int(cluster_ids[idx]) - 1) % len(ENV_PALETTE)]
      for idx in order
  ]
  ordered_clusters = [f"Cluster_{int(cluster_ids[idx])}" for idx in order]

  fig.add_trace(
      go.Scatter(
          x=list(range(n)),
          y=[0.0] * n,
          mode="markers",
          marker=dict(
              size=9, color=ordered_colors, line=dict(width=1, color="white")
          ),
          text=[f"{lbl} ({cl})" for lbl, cl in zip(ordered_labels, ordered_clusters)],
          hoverinfo="text",
          showlegend=False,
      )
  )

  fig.update_layout(
      title=f"Cluster-Colored Hierarchical Dendrogram (Ward Linkage, K = {n_clusters})",
      xaxis=dict(
          tickmode="array",
          tickvals=list(range(n)),
          ticktext=ordered_labels,
          tickangle=-90,
      ),
      yaxis_title="Euclidean Linkage Distance",
      plot_bgcolor="white",
      height=520,
      margin=dict(b=130),
  )
  return fig, cluster_ids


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
  return buffer.getvalue()


# ==========================================
# SIDEBAR CONTROL PANEL
# ==========================================
st.sidebar.header("📁 Data Input & Templates")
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


@st.cache_data
def load_data(file):
  if file.name.endswith(".xlsx"):
    return pd.read_excel(file)
  return pd.read_csv(file)


if uploaded_file is not None:
  try:
    df = load_data(uploaded_file)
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

    def clean_id_series(series):
      is_null = series.isna() | series.astype(str).str.strip().str.lower().isin(
          ["none", "nan", "na", "null", ""]
      )
      s_clean = (
          series.astype(str).str.replace(r"\.0$", "", regex=True).str.strip()
      )
      s_clean[is_null] = "CHECK_OR_UNKNOWN"
      return s_clean

    df[line_col] = clean_id_series(df[line_col])
    df[tester_col] = clean_id_series(df[tester_col])
    df[env_col] = clean_id_series(df[env_col])
    df[rep_col] = clean_id_series(df[rep_col])

    if genotype_col_choice == "Auto-generate (Female × Male)":
      df["Genotype_ID"] = df[line_col] + " × " + df[tester_col]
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

    default_traits = [c for c in available_traits if "yield" in c.lower()] or [
        available_traits[0]
    ]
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

    # Location Normalization
    st.sidebar.header("📏 Normalization & Checks")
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
    if has_genotypic_data:
      st.success(
          f"🧬 **GENOMIC + PHENOTYPIC MODE** | Markers: **{len(marker_cols)}**"
          f" | Traits: **{len(trait_cols)}** | Auto-Reps: **{n_reps_used}** |"
          f" Norm: **{norm_mode}**"
      )
    else:
      st.info(
          f"📊 **PHENOTYPIC-ONLY MODE** | Traits: **{len(trait_cols)}** |"
          f" Auto-Reps: **{n_reps_used}** | Norm: **{norm_mode}**"
      )

    # Top KPI Metrics
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Observations", len(clean_df))
    m2.metric("Entries", clean_df[genotype_col].nunique())
    m3.metric("Environments", n_envs)
    m4.metric("Replications (r)", n_reps_used)
    m5.metric("Heritability (H²)", f"{h2_broad:.2f}")
    m6.metric("GAM% (i=5%)", f"{gam_pct:.1f}%")

    # Navigation Tabs (11 Total)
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
    ) = st.tabs([
        "📊 Normality, CV% & H²",
        "🏆 Yield Adv. (5 Checks)",
        "⚖️ WAASBY Stability",
        "🎯 MGIDI Multi-Trait",
        "🧬 GCA/SCA (+% & n)",
        "🔮 Genomic & Locus Effects",
        "📈 Modern GGE, AMMI & RN",
        "🎨 Elite Contrast & 4-Quad",
        "🌳 Colored Dendrogram",
        "🖼️ Custom Image Gallery",
        "📄 Complete Final Report",
    ])

    # ====================================================
    # TAB 1: NORMALITY, LOCATION CV% VS H², BOX & VIOLIN PLOTS
    # ====================================================
    with tab1:
      st.subheader(
          f"📊 Normality, Location CV% vs. Heritability (H²), Box & Violin"
          f" Plots: {primary_trait}"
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
          # Per-location H2 approximation
          g_stats = g.groupby(genotype_col)[primary_trait].agg(["mean", "var"])
          loc_r = max(1, g[rep_col].nunique())
          v_p_l = float(g_stats["mean"].var()) if len(g_stats) > 1 else 0.0
          v_e_l = float(g_stats["var"].dropna().mean()) if not g_stats["var"].dropna().empty else 0.0
          v_g_l = max(0.0, v_p_l - (v_e_l / loc_r))
          h2_l = (v_g_l / v_p_l) if v_p_l > 0 else 0.0
          quality = (
              "Excellent (<10%)"
              if cv_pct < 10
              else ("Good (10–20%)" if cv_pct <= 20 else "High Error (>20%)")
          )
          loc_rows.append({
              "Location": loc,
              "N": len(vals),
              "Reps": loc_r,
              "Mean": round(mean_v, 2),
              "SD": round(sd_v, 2),
              "CV%": round(cv_pct, 2),
              "Loc_H2": round(h2_l, 3),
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
          # Dual-axis CV% vs Heritability chart
          fig_cvh = go.Figure()
          fig_cvh.add_trace(
              go.Bar(
                  x=loc_cv_df["Location"],
                  y=loc_cv_df["CV%"],
                  name="CV% (Lower = Better)",
                  marker_color="#ef6c00",
                  text=loc_cv_df["CV%"].round(1),
                  textposition="outside",
              )
          )
          fig_cvh.add_trace(
              go.Scatter(
                  x=loc_cv_df["Location"],
                  y=loc_cv_df["Loc_H2"],
                  name="Heritability H² (Higher = Better)",
                  yaxis="y2",
                  mode="lines+markers+text",
                  text=loc_cv_df["Loc_H2"].round(2),
                  textposition="top center",
                  line=dict(color="#1565c0", width=3),
                  marker=dict(size=10, symbol="diamond"),
              )
          )
          fig_cvh.update_layout(
              title="Location-Wise CV% vs. Heritability (H²)",
              yaxis=dict(title="CV%"),
              yaxis2=dict(
                  title="Heritability (H²)",
                  overlaying="y",
                  side="right",
                  range=[0, 1.15],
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

      # Standalone Box Plot & Violin Plot side-by-side
      b1, b2 = st.columns(2)
      with b1:
        st.plotly_chart(
            px.box(
                clean_df,
                x=env_col,
                y=primary_trait,
                color=env_col,
                color_discrete_sequence=ENV_PALETTE,
                points="outliers",
                title=f"Box Plot by Location ({norm_mode})",
            ).update_layout(plot_bgcolor="white"),
            use_container_width=True,
        )
      with b2:
        st.plotly_chart(
            px.violin(
                clean_df,
                x=env_col,
                y=primary_trait,
                color=env_col,
                color_discrete_sequence=ENV_PALETTE,
                box=True,
                points="all",
                title=f"Violin Plot by Location ({norm_mode})",
            ).update_layout(plot_bgcolor="white"),
            use_container_width=True,
        )

      c3, c4 = st.columns(2)
      with c3:
        st.plotly_chart(
            px.histogram(
                clean_df,
                x=primary_trait,
                marginal="box",
                nbins=25,
                color_discrete_sequence=["#00897b"],
                title=f"Histogram & Boxplot ({norm_mode})",
            ).update_layout(plot_bgcolor="white"),
            use_container_width=True,
        )
      with c4:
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
        else:
          st.plotly_chart(
              px.ecdf(
                  clean_df,
                  x=primary_trait,
                  color=env_col,
                  color_discrete_sequence=ENV_PALETTE,
                  title=f"ECDF Cumulative Distribution ({norm_mode})",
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

      n_sel = max(1, int(len(entry_stats) * sel_frac / 100))
      top_mean = entry_stats.nlargest(n_sel, "Mean")["Mean"].mean()
      sel_diff = top_mean - grand_mean
      gen_gain = h2_broad * sel_diff

      k1, k2, k3, k4 = st.columns(4)
      k1.metric("Broad-Sense H²", f"{h2_broad:.2f}")
      k2.metric("Grand Mean", f"{grand_mean:.2f}")
      k3.metric(f"Selection Diff. (Top {sel_frac}%)", f"{sel_diff:.2f}")
      k4.metric("Expected Genetic Gain (ΔG)", f"{gen_gain:.2f}")

      if selected_checks:
        pct_cols = []
        for chk in selected_checks:
          chk_val = float(
              entry_stats.loc[entry_stats[genotype_col] == chk, "Mean"].values[
                  0
              ]
          )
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
            title=f"Top {top_n_chk} Entries: % Yield Advantage Across {len(selected_checks)} Checks",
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
        waasby_score = (r_y * w_y + r_s * w_s) / 100.0

        waasby_df = pd.DataFrame({
            genotype_col: mat.index.astype(str),
            "Mean_Performance": y_vals,
            "WAASB_Score": waasb_vals,
            "WAASBY": waasby_score,
        }).sort_values("WAASBY", ascending=False)

        wc1, wc2 = st.columns(2)
        with wc1:
          fig_wb = render_ranking_chart(
              waasby_df.head(top_n_wb),
              x_col="WAASBY",
              y_col=genotype_col,
              title=f"Top {top_n_wb} Genotypes by WAASBY ({w_y}/{w_s})",
              style=global_chart_style,
              color_col="WAASBY",
              color_scale="Turbo",
              ascending=True,
          )
          st.plotly_chart(fig_wb, use_container_width=True)
        with wc2:
          fig_ws = px.scatter(
              waasby_df,
              x="WAASB_Score",
              y="Mean_Performance",
              hover_name=genotype_col,
              color="WAASBY",
              color_continuous_scale="Plasma",
              title="WAASB vs. Mean Performance (Top-Left = Ideal)",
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
                index=1 if "dff" in t.lower() or "day" in t.lower() else 0,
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
        mgidi_vals = np.sqrt(np.sum((f_scores - ideotype) ** 2, axis=1))

        mgidi_df = pd.DataFrame({
            genotype_col: mg_df.index.astype(str),
            "MGIDI": mgidi_vals,
        }).sort_values("MGIDI", ascending=True)

        mc1, mc2 = st.columns(2)
        with mc1:
          fig_mg = render_ranking_chart(
              mgidi_df.head(top_n_mg),
              x_col="MGIDI",
              y_col=genotype_col,
              title=f"Top {top_n_mg} Genotypes by MGIDI (Lower = Better)",
              style=global_chart_style,
              color_col="MGIDI",
              color_scale="Tealgrn_r",
              text_fmt=".2f",
              ascending=False,
          )
          st.plotly_chart(fig_mg, use_container_width=True)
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
              title=f"Top {len(top_rad)} MGIDI Ideotype Radar (0–100 Scale)",
          )
          st.plotly_chart(fig_rad, use_container_width=True)
        st.dataframe(mgidi_df.head(top_n_mg), use_container_width=True)
      else:
        st.info("Select ≥ 2 traits in the sidebar to compute MGIDI.")

    # ====================================================
    # TAB 5: GCA / SCA WITH CROSS COUNTS & +% YIELD ADVANTAGE ON DIAGRAMS
    # ====================================================
    with tab5:
      st.subheader(
          f"🧬 Parental Lines GCA/SCA — Diagrams Show Cross Counts (n) & +"
          f" Yield Advantage (vs {best_check_name})"
      )
      if lt_valid_df.empty:
        st.warning("⚠️ No valid Line × Tester crosses found.")
      else:
        top_n_gca = st.slider(
            "Select Top N Parents to Display (Tab 5):",
            5,
            60,
            20,
            step=5,
            key="slider_t5",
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
            lambda r: f"{r['GCA_Female']:+.0f} | n={int(r['N_Crosses'])} | {r[adv_col]:+.1f}%",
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
            lambda r: f"{r['GCA_Male']:+.0f} | n={int(r['N_Crosses'])} | {r[adv_col]:+.1f}%",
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
          st.write(f"#### Top {top_n_gca} Female Lines: GCA, n & % Adv.")
          gf_top = gca_f.sort_values("GCA_Female", ascending=False).head(
              top_n_gca
          )
          st.plotly_chart(
              render_ranking_chart(
                  gf_top,
                  x_col="GCA_Female",
                  y_col=line_col,
                  title=f"Female GCA (GCA | n=Crosses | % Adv vs {best_check_name})",
                  style=global_chart_style,
                  color_col="Status",
                  text_col="Label",
                  color_seq=["#2e7d32", "#c62828"],
                  ascending=True,
              ),
              use_container_width=True,
          )
          st.dataframe(
              gf_top.drop(columns=["Label"]), use_container_width=True
          )
        with p2:
          st.write(f"#### Top {top_n_gca} Male Testers: GCA, n & % Adv.")
          gm_top = gca_m.sort_values("GCA_Male", ascending=False).head(
              top_n_gca
          )
          st.plotly_chart(
              render_ranking_chart(
                  gm_top,
                  x_col="GCA_Male",
                  y_col=tester_col,
                  title=f"Male GCA (GCA | n=Crosses | % Adv vs {best_check_name})",
                  style=global_chart_style,
                  color_col="Status",
                  text_col="Label",
                  color_seq=["#1565c0", "#ef6c00"],
                  ascending=True,
              ),
              use_container_width=True,
          )
          st.dataframe(
              gm_top.drop(columns=["Label"]), use_container_width=True
          )

        sca_piv = cross_df.pivot_table(
            index=line_col,
            columns=tester_col,
            values="SCA_Cross",
            aggfunc="mean",
        ).head(top_n_gca)
        st.plotly_chart(
            px.imshow(
                sca_piv,
                text_auto=".1f",
                color_continuous_scale="RdBu_r",
                title=f"SCA Heatmap (Top {top_n_gca} Lines × Testers)",
                aspect="auto",
            ),
            use_container_width=True,
        )
        st.write(f"#### Top {top_n_gca} Hybrid Crosses (SCA & % Yield Advantage)")
        st.dataframe(
            cross_df.sort_values("SCA_Cross", ascending=False).head(top_n_gca),
            use_container_width=True,
        )

    # ====================================================
    # TAB 6: GENOMIC SELECTION & SINGLE-LOCUS EFFECT
    # ====================================================
    with tab6:
      st.subheader(
          "🔮 Genomic Selection (GEBV), Marker Profile & Single-Locus Δ Effect"
      )
      if has_genotypic_data and len(clean_df) >= 10:
        top_n_gen = st.slider(
            "Select Top N Entries for Marker Heatmap (Tab 6):",
            5,
            60,
            25,
            step=5,
            key="slider_t6",
        )
        X = clean_df[marker_cols].fillna(0).astype(np.float64)
        y = clean_df[primary_trait].astype(np.float64)
        if X.var().sum() > 0:
          model = Ridge(alpha=1.0)
          n_splits = min(5, len(clean_df))
          cv_preds = cross_val_predict(
              model,
              X,
              y,
              cv=KFold(n_splits=n_splits, shuffle=True, random_state=42),
          )
          r_acc, _ = pearsonr(y, cv_preds)
          model.fit(X, y)
          st.metric(
              f"{n_splits}-Fold Cross-Validation Accuracy (r)", f"{r_acc:.3f}"
          )

          gc1, gc2 = st.columns(2)
          with gc1:
            st.plotly_chart(
                px.scatter(
                    x=y,
                    y=cv_preds,
                    trendline="ols",
                    labels={"x": "Observed", "y": "CV Predicted GEBV"},
                    title="Observed vs. Cross-Validated GEBV",
                    color_discrete_sequence=["#6a1b9a"],
                ).update_layout(plot_bgcolor="white"),
                use_container_width=True,
            )
          with gc2:
            eff_rows = []
            for m in marker_cols:
              carriers = clean_df.loc[clean_df[m] >= 1, primary_trait].dropna()
              absent = clean_df.loc[clean_df[m] == 0, primary_trait].dropna()
              if len(carriers) >= 2 and len(absent) >= 2:
                delta = float(carriers.mean() - absent.mean())
                _, pval = mannwhitneyu(
                    carriers, absent, alternative="two-sided"
                )
                sig = (
                    "Significant (p<0.05)"
                    if pval < 0.05
                    else ("Trend (p<0.15)" if pval < 0.15 else "Non-Sig")
                )
                eff_rows.append({
                    "Marker": m,
                    "Delta_Effect": delta,
                    "p_value": pval,
                    "Significance": sig,
                })
            if eff_rows:
              eff_df = pd.DataFrame(eff_rows).sort_values("Delta_Effect")
              fig_eff = px.bar(
                  eff_df,
                  x="Delta_Effect",
                  y="Marker",
                  orientation="h",
                  color="Significance",
                  color_discrete_map={
                      "Significant (p<0.05)": "#2e7d32",
                      "Trend (p<0.15)": "#81c784",
                      "Non-Sig": "#90caf9",
                  },
                  title="Single-Locus Effect (Carriers minus Absent, Δ Score)",
              )
              fig_eff.add_vline(x=0, line_color="black")
              fig_eff.update_layout(plot_bgcolor="white")
              st.plotly_chart(fig_eff, use_container_width=True)

          m_piv = clean_df.groupby(genotype_col)[marker_cols].mean().head(
              top_n_gen
          )
          st.plotly_chart(
              px.imshow(
                  m_piv,
                  color_continuous_scale="YlGnBu",
                  aspect="auto",
                  title=f"Marker Dosage Profile (Top {top_n_gen} Entries)",
              ),
              use_container_width=True,
          )
      else:
        st.info(
            "📊 No molecular marker columns (`M_*`, `SNP_*`) detected — upload"
            " genotypic data to unlock GEBV, Marker Heatmap & Single-Locus Δ."
        )

    # ====================================================
    # TAB 7: COLOR-CODED GGE, AMMI-1 & REACTION NORMS
    # ====================================================
    with tab7:
      st.subheader(
          f"📈 Color-Coded Modern GGE, AMMI-1 & Reaction Norms: {primary_trait}"
      )
      gxe_piv = clean_df.pivot_table(
          index=genotype_col,
          columns=env_col,
          values=primary_trait,
          aggfunc="mean",
      )
      if gxe_piv.shape[1] >= 2 and gxe_piv.shape[0] >= 3:
        top_n_gge = st.slider(
            "Select Top N Entries (Tab 7):", 5, 60, 25, step=5, key="slider_t7"
        )
        top_names = (
            entry_stats.sort_values("Mean", ascending=False)
            .head(top_n_gge)[genotype_col]
            .tolist()
        )
        mat = gxe_piv.loc[gxe_piv.index.isin(top_names)].fillna(gxe_piv.mean())
        centered = mat - mat.mean(axis=0)
        pca_gge = PCA(n_components=2)
        g_sc = pca_gge.fit_transform(centered.values)
        e_ld = pca_gge.components_.T * np.sqrt(pca_gge.explained_variance_)
        ve = pca_gge.explained_variance_ratio_ * 100
        total_ve = ve[0] + ve[1]

        g_max = max(np.abs(g_sc).max(), 1e-6)
        e_max = max(np.abs(e_ld).max(), 1e-6)
        arrow_scale = 0.85 * (g_max / e_max)
        e_sc = e_ld * arrow_scale
        env_names = [str(e) for e in centered.columns]

        gge_view = st.radio(
            "Select Biplot / GxE View:",
            [
                "1. Which-Won-Where (Polygon)",
                "2. Mean vs. Stability (AEA)",
                "3. Discriminativeness vs. Representativeness",
                "4. Location Corr. & AMMI-1",
                "5. Reaction Norm Lines (Env × Entry)",
            ],
            horizontal=True,
        )

        if gge_view == "4. Location Corr. & AMMI-1":
          ac1, ac2 = st.columns(2)
          with ac1:
            st.plotly_chart(
                px.imshow(
                    mat.corr(),
                    text_auto=".2f",
                    color_continuous_scale="RdYlGn",
                    zmin=-1,
                    zmax=1,
                    title="Inter-Location Correlation Heatmap (r)",
                ).update_layout(plot_bgcolor="white"),
                use_container_width=True,
            )
          with ac2:
            g_mean = mat.mean(axis=1)
            e_mean = mat.mean(axis=0)
            gxe_int = (
                mat.sub(g_mean, axis=0).sub(e_mean, axis=1) + mat.values.mean()
            )
            U, S, Vt = np.linalg.svd(gxe_int.values, full_matrices=False)
            g_ipca1 = U[:, 0] * np.sqrt(S[0])
            e_ipca1 = Vt[0, :] * np.sqrt(S[0])
            fig_ammi = go.Figure()
            fig_ammi.add_hline(y=0, line_dash="dash", line_color="gray")
            fig_ammi.add_vline(
                x=float(mat.values.mean()),
                line_dash="dash",
                line_color="#1565c0",
            )
            fig_ammi.add_trace(
                go.Scatter(
                    x=g_mean.values,
                    y=g_ipca1,
                    mode="markers+text",
                    text=mat.index.astype(str),
                    textposition="top center",
                    textfont=dict(size=8),
                    marker=dict(size=7, color="#37474f"),
                    name="Genotypes",
                )
            )
            for i, en in enumerate(env_names):
              clr = ENV_PALETTE[i % len(ENV_PALETTE)]
              fig_ammi.add_trace(
                  go.Scatter(
                      x=[float(e_mean.iloc[i])],
                      y=[float(e_ipca1[i])],
                      mode="markers+text",
                      text=[f"<b>{en}</b>"],
                      textposition="top center",
                      textfont=dict(size=11, color=clr),
                      marker=dict(
                          size=12,
                          symbol="diamond",
                          color=clr,
                          line=dict(width=1, color="black"),
                      ),
                      name=f"Loc: {en}",
                  )
              )
            fig_ammi.update_layout(
                title=f"AMMI-1 Biplot (Top {top_n_gge})",
                xaxis_title=f"Mean {primary_trait}",
                yaxis_title="IPCA1 Score",
                plot_bgcolor="white",
                height=520,
            )
            st.plotly_chart(fig_ammi, use_container_width=True)

        elif gge_view == "5. Reaction Norm Lines (Env × Entry)":
          rn_df = mat.reset_index().melt(
              id_vars=genotype_col,
              var_name="Location",
              value_name=primary_trait,
          )
          st.plotly_chart(
              px.line(
                  rn_df,
                  x="Location",
                  y=primary_trait,
                  color=genotype_col,
                  markers=True,
                  color_discrete_sequence=ENV_PALETTE,
                  title=f"Reaction Norms Across Locations (Top {top_n_gge})",
              ).update_layout(plot_bgcolor="white", height=540),
              use_container_width=True,
          )

        else:
          fig_gge = go.Figure()
          fig_gge.add_hline(y=0, line_dash="dot", line_color="#90a4ae")
          fig_gge.add_vline(x=0, line_dash="dot", line_color="#90a4ae")
          if gge_view == "1. Which-Won-Where (Polygon)" and len(g_sc) >= 3:
            hull = ConvexHull(g_sc)
            hull_pts = np.append(hull.vertices, hull.vertices[0])
            fig_gge.add_trace(
                go.Scatter(
                    x=g_sc[hull_pts, 0],
                    y=g_sc[hull_pts, 1],
                    mode="lines",
                    line=dict(color="#2e7d32", width=2.4),
                    fill="toself",
                    fillcolor="rgba(46, 125, 50, 0.06)",
                    name="Polygon",
                )
            )
            ray_len = g_max * 1.3
            for i in range(len(hull.vertices)):
              p1 = g_sc[hull.vertices[i]]
              p2 = g_sc[hull.vertices[(i + 1) % len(hull.vertices)]]
              edge = p2 - p1
              perp = np.array([-edge[1], edge[0]])
              norm = np.linalg.norm(perp)
              if norm > 0:
                perp = perp / norm
                if np.dot(perp, (p1 + p2) / 2) < 0:
                  perp = -perp
                fig_gge.add_trace(
                    go.Scatter(
                        x=[0, perp[0] * ray_len],
                        y=[0, perp[1] * ray_len],
                        mode="lines",
                        line=dict(color="#607d8b", width=1.2, dash="dash"),
                        showlegend=False,
                    )
                )
          elif gge_view == "2. Mean vs. Stability (AEA)":
            aea = e_sc.mean(axis=0)
            aea_norm = np.linalg.norm(aea)
            if aea_norm > 0:
              aea_unit = aea / aea_norm
              aea_perp = np.array([-aea_unit[1], aea_unit[0]])
              span = g_max * 1.2
              fig_gge.add_trace(
                  go.Scatter(
                      x=[-aea_unit[0] * span, aea_unit[0] * span],
                      y=[-aea_unit[1] * span, aea_unit[1] * span],
                      mode="lines",
                      line=dict(color="#1565c0", width=2.6),
                      name="AEA Axis",
                  )
              )
              fig_gge.add_trace(
                  go.Scatter(
                      x=[-aea_perp[0] * span, aea_perp[0] * span],
                      y=[-aea_perp[1] * span, aea_perp[1] * span],
                      mode="lines",
                      line=dict(color="#c62828", width=2, dash="dash"),
                      name="Stability Axis",
                  )
              )
              for gx, gy in g_sc:
                proj = np.dot([gx, gy], aea_unit) * aea_unit
                fig_gge.add_trace(
                    go.Scatter(
                        x=[gx, proj[0]],
                        y=[gy, proj[1]],
                        mode="lines",
                        line=dict(color="#b0bec5", width=0.9, dash="dot"),
                        showlegend=False,
                    )
                )
          else:
            theta = np.linspace(0, 2 * np.pi, 100)
            for frac in [0.33, 0.66, 1.0]:
              r = e_max * arrow_scale * frac
              fig_gge.add_trace(
                  go.Scatter(
                      x=r * np.cos(theta),
                      y=r * np.sin(theta),
                      mode="lines",
                      line=dict(color="#90a4ae", width=1, dash="dot"),
                      showlegend=False,
                  )
              )

          fig_gge.add_trace(
              go.Scatter(
                  x=g_sc[:, 0],
                  y=g_sc[:, 1],
                  mode="markers+text",
                  text=centered.index.astype(str),
                  textposition="top center",
                  textfont=dict(size=9, color="#263238"),
                  marker=dict(
                      size=8, color="#455a64", line=dict(width=1, color="white")
                  ),
                  name="Genotypes",
              )
          )
          for i, en in enumerate(env_names):
            clr = ENV_PALETTE[i % len(ENV_PALETTE)]
            fig_gge.add_trace(
                go.Scatter(
                    x=[0, e_sc[i, 0]],
                    y=[0, e_sc[i, 1]],
                    mode="lines+markers+text",
                    text=["", f"<b>{en}</b>"],
                    textposition="top center",
                    textfont=dict(size=12, color=clr),
                    line=dict(color=clr, width=2.8),
                    marker=dict(
                        size=[0, 12],
                        symbol=["circle", "diamond"],
                        color=clr,
                        line=dict(width=1, color="black"),
                    ),
                    name=f"Loc: {en}",
                )
            )
          fig_gge.update_layout(
              title=(
                  f"<b>{gge_view}</b> (Top {top_n_gge}) — PC1 ({ve[0]:.1f}%)"
                  f" vs PC2 ({ve[1]:.1f}%) | Total: {total_ve:.1f}%"
              ),
              xaxis_title=f"PC1 ({ve[0]:.1f}%)",
              yaxis_title=f"PC2 ({ve[1]:.1f}%)",
              plot_bgcolor="#fafafa",
              height=620,
              yaxis=dict(scaleanchor="x", scaleratio=1),
          )
          st.plotly_chart(fig_gge, use_container_width=True)
      else:
        st.info("ℹ️ GGE Biplot requires ≥ 2 environments and ≥ 3 genotypes.")

    # ====================================================
    # TAB 8: ELITE VS BOTTOM CONTRAST + BOX/VIOLIN + FULL TABLES
    # ====================================================
    with tab8:
      st.subheader(
          "🎨 Elite vs. Bottom Contrast, Box/Violin Comparison & 4-Quadrant"
          " Tables"
      )
      top_n_eb = st.slider(
          "Select Top / Bottom N Entries (Tab 8):",
          5,
          60,
          15,
          step=5,
          key="slider_t8",
      )
      e_mean_df = (
          clean_df.groupby(genotype_col)[primary_trait]
          .agg(["mean", "std", "count"])
          .sort_values("mean", ascending=False)
          .reset_index()
      )
      e_mean_df.columns = [genotype_col, primary_trait, "SD", "N_Obs"]
      top_e = e_mean_df.head(top_n_eb)
      bot_e = e_mean_df.tail(top_n_eb)

      cc1, cc2 = st.columns(2)
      with cc1:
        st.plotly_chart(
            render_ranking_chart(
                top_e,
                x_col=primary_trait,
                y_col=genotype_col,
                title=f"Top {top_n_eb} Elite Entries ({primary_trait})",
                style=global_chart_style,
                color_seq=["#2e7d32"],
                ascending=True,
            ),
            use_container_width=True,
        )
        st.write(f"#### Top {top_n_eb} Elite Table")
        st.dataframe(top_e, use_container_width=True)
      with cc2:
        st.plotly_chart(
            render_ranking_chart(
                bot_e,
                x_col=primary_trait,
                y_col=genotype_col,
                title=f"Bottom {top_n_eb} Entries ({primary_trait})",
                style=global_chart_style,
                color_seq=["#c62828"],
                ascending=True,
            ),
            use_container_width=True,
        )
        st.write(f"#### Bottom {top_n_eb} Entries Table")
        st.dataframe(bot_e, use_container_width=True)

      # Direct Contrast Box & Violin Plots (Top N vs Bottom N)
      contrast_df = clean_df[
          clean_df[genotype_col].isin(
              top_e[genotype_col].tolist() + bot_e[genotype_col].tolist()
          )
      ].copy()
      contrast_df["Group"] = np.where(
          contrast_df[genotype_col].isin(top_e[genotype_col]),
          f"Top {top_n_eb} Elite",
          f"Bottom {top_n_eb}",
      )
      cv1, cv2 = st.columns(2)
      with cv1:
        st.plotly_chart(
            px.box(
                contrast_df,
                x="Group",
                y=primary_trait,
                color="Group",
                color_discrete_map={
                    f"Top {top_n_eb} Elite": "#2e7d32",
                    f"Bottom {top_n_eb}": "#c62828",
                },
                points="all",
                title="Direct Contrast Box Plot: Elite vs. Bottom",
            ).update_layout(plot_bgcolor="white"),
            use_container_width=True,
        )
      with cv2:
        st.plotly_chart(
            px.violin(
                contrast_df,
                x="Group",
                y=primary_trait,
                color="Group",
                color_discrete_map={
                    f"Top {top_n_eb} Elite": "#2e7d32",
                    f"Bottom {top_n_eb}": "#c62828",
                },
                box=True,
                title="Direct Contrast Violin Plot: Elite vs. Bottom",
            ).update_layout(plot_bgcolor="white"),
            use_container_width=True,
        )

      # 4-Quadrant Classification + Full Table
      q_df = (
          clean_df.groupby(genotype_col)[primary_trait]
          .agg(["mean", "std", "count"])
          .reset_index()
      )
      q_df.columns = [genotype_col, "Mean", "SD", "N_Obs"]
      q_df["SD"] = q_df["SD"].fillna(0)
      med_mean, med_sd = (
          float(q_df["Mean"].median()),
          float(q_df["SD"].median()),
      )

      def assign_tier(row):
        if row["Mean"] >= med_mean and row["SD"] <= med_sd:
          return "Tier 1: Elite & Consistent"
        elif row["Mean"] < med_mean and row["SD"] <= med_sd:
          return "Tier 2: Ultra-Consistent"
        elif row["Mean"] >= med_mean and row["SD"] > med_sd:
          return "Tier 3: High-Mean Specific Adaptation"
        return "Tier 4: Low Mean / Variable"

      q_df["Tier"] = q_df.apply(assign_tier, axis=1)
      fig_quad = px.scatter(
          q_df,
          x="SD",
          y="Mean",
          color="Tier",
          hover_name=genotype_col,
          color_discrete_map={
              "Tier 1: Elite & Consistent": "#2e7d32",
              "Tier 2: Ultra-Consistent": "#1565c0",
              "Tier 3: High-Mean Specific Adaptation": "#ef6c00",
              "Tier 4: Low Mean / Variable": "#c62828",
          },
          title=f"4-Quadrant Classification — {primary_trait} (Top-Left = Elite)",
      )
      fig_quad.add_vline(x=med_sd, line_dash="dash", line_color="black")
      fig_quad.add_hline(y=med_mean, line_dash="dash", line_color="black")
      fig_quad.update_layout(plot_bgcolor="white", height=520)
      st.plotly_chart(fig_quad, use_container_width=True)

      st.write("#### 4-Quadrant Classification Table")
      st.dataframe(
          q_df.sort_values(["Tier", "Mean"], ascending=[True, False]),
          use_container_width=True,
      )

    # ====================================================
    # TAB 9: LIVE CLUSTER-COLORED DENDROGRAM & PCA
    # ====================================================
    with tab9:
      st.subheader("🌳 Live Cluster-Colored Hierarchical Dendrogram & PCA")
      d1, d2 = st.columns(2)
      with d1:
        top_n_dend = st.slider(
            "Select Top N Entries for Dendrogram (Tab 9):",
            5,
            60,
            30,
            step=5,
            key="slider_t9",
        )
      feat_df = (
          clean_df.groupby(genotype_col)[
              marker_cols if has_genotypic_data else trait_cols
          ]
          .mean()
          .fillna(0)
          .astype(np.float64)
      )
      dend_df = feat_df.head(top_n_dend)

      if len(dend_df) >= 3:
        with d2:
          k = st.slider(
              "Clusters (K) — Updates BOTH PCA & Dendrogram Colors:",
              2,
              min(8, len(dend_df) - 1),
              min(3, len(dend_df) - 1),
          )
        fig_dend, cluster_ids = build_colored_dendrogram(
            dend_df.values, dend_df.index.astype(str).tolist(), k
        )
        coords = PCA(n_components=min(2, dend_df.shape[1])).fit_transform(
            dend_df.values
        )
        cl_df = pd.DataFrame({
            genotype_col: dend_df.index.astype(str),
            "PC1": coords[:, 0],
            "PC2": coords[:, 1] if coords.shape[1] > 1 else 0,
            "Cluster": [f"Cluster_{int(c)}" for c in cluster_ids],
        })
        cmap = {
            f"Cluster_{i+1}": ENV_PALETTE[i % len(ENV_PALETTE)] for i in range(k)
        }
        st.plotly_chart(
            px.scatter(
                cl_df,
                x="PC1",
                y="PC2",
                color="Cluster",
                color_discrete_map=cmap,
                hover_name=genotype_col,
                title=f"2D PCA Diversity Clusters (K = {k}, Synchronized with Dendrogram)",
            ).update_layout(plot_bgcolor="white"),
            use_container_width=True,
        )
        st.plotly_chart(fig_dend, use_container_width=True)
        st.dataframe(cl_df.sort_values("Cluster"), use_container_width=True)
      else:
        st.info("Need at least 3 genotypes to generate a dendrogram.")

    # ====================================================
    # TAB 10: CUSTOM UPLOADED IMAGE GALLERY
    # ====================================================
    with tab10:
      st.subheader("🖼️ Custom Analysis Image Gallery")
      uploaded_imgs = st.file_uploader(
          "Upload Your Custom Figures (.png, .jpg, .jpeg):",
          type=["png", "jpg", "jpeg"],
          accept_multiple_files=True,
      )
      if uploaded_imgs:
        for img_file in uploaded_imgs:
          st.image(img_file, caption=img_file.name, use_container_width=True)
      else:
        st.info("Upload one or more PNG/JPG images above to display them here.")

    # ====================================================
    # TAB 11: COMPLETE FINAL EXECUTIVE REPORT & EXPORTS
    # ====================================================
    with tab11:
      st.subheader("📄 Complete Predictive Breeding Executive Report")
      top_entry_name = entry_stats.sort_values("Mean", ascending=False).iloc[0][
          genotype_col
      ]
      top_entry_val = entry_stats.sort_values("Mean", ascending=False).iloc[0][
          "Mean"
      ]

      report_md = f"""# Predictive Breeding & Trial Analysis Report
**Dataset:** `{uploaded_file.name}`
**Primary Trait:** `{primary_trait}` | **Normalization:** `{norm_mode}`
**Mode:** `{"Genomic + Phenotypic" if has_genotypic_data else "Phenotypic-Only"}` | **Replications Used (r):** `{n_reps_used}`

---

## 1. Genetic Parameters & Heritability
* **Total Observations:** {len(clean_df)} | **Entries:** {clean_df[genotype_col].nunique()} | **Environments:** {n_envs}
* **Grand Mean:** {grand_mean:.2f}
* **Genotypic Variance (σ²G):** {var_g:.2f} | **Phenotypic Variance (σ²P):** {var_p:.2f}
* **GCV (%):** {gcv_pct:.2f}% | **PCV (%):** {pcv_pct:.2f}%
* **Broad-Sense Heritability (Entry-Mean H²):** {h2_broad:.3f}
* **Genetic Advance as % of Mean (GAM%, i=5%):** {gam_pct:.2f}%

## 2. Top Performing Entry & Multi-Check Comparison
* **Top Overall Entry:** **{top_entry_name}** (Mean: **{top_entry_val:.2f}**)
* **Selected Checks ({len(selected_checks)}):** {", ".join(selected_checks) if selected_checks else "None selected"}
* **Best Check Benchmark:** **{best_check_name}** ({best_check_val:.2f})
"""
      st.markdown(report_md)

      ex1, ex2 = st.columns(2)
      with ex1:
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="xlsxwriter") as writer:
          clean_df.to_excel(writer, sheet_name="Normalized_Data", index=False)
          if "loc_cv_df" in locals():
            loc_cv_df.to_excel(
                writer, sheet_name="Location_CV_and_H2", index=False
            )
          entry_stats.to_excel(
              writer, sheet_name="BLUP_5Check_Advantage", index=False
          )
          if "waasby_df" in locals():
            waasby_df.to_excel(writer, sheet_name="WAASBY", index=False)
          if "mgidi_df" in locals():
            mgidi_df.to_excel(writer, sheet_name="MGIDI", index=False)
          if "gca_f" in locals():
            gca_f.drop(columns=["Label"], errors="ignore").to_excel(
                writer, sheet_name="Female_GCA_EBV", index=False
            )
            gca_m.drop(columns=["Label"], errors="ignore").to_excel(
                writer, sheet_name="Male_GCA_EBV", index=False
            )
            cross_df.to_excel(writer, sheet_name="SCA_Crosses", index=False)
          top_e.to_excel(writer, sheet_name="Top_N_Elite", index=False)
          bot_e.to_excel(writer, sheet_name="Bottom_N_Entries", index=False)
          q_df.to_excel(writer, sheet_name="4_Quadrant_Tiers", index=False)

        st.download_button(
            "📥 Download Master Excel Report (.xlsx)",
            buf.getvalue(),
            "Ultra_Pro_Predictive_Breeding_Report.xlsx",
            mime="application/vnd.ms-excel",
        )
      with ex2:
        st.download_button(
            "📄 Download Executive Summary Report (.md)",
            report_md,
            "Predictive_Breeding_Executive_Report.md",
            mime="text/markdown",
        )

  except Exception as err:
    st.error(f"❌ Error executing analysis: {err}")

else:
  st.info(
      "👈 Upload your Excel/CSV file in the sidebar (or download a sample"
      " template to test all 11 tabs)."
  )
