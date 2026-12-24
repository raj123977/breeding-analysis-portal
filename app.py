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
# PAGE CONFIGURATION & HIGH-CONTRAST CSS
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
        background: linear-gradient(120deg, #0b3c5d 0%, #1d6f42 55%, #00796b 100%);
        padding: 1.4rem 1.8rem;
        border-radius: 14px;
        color: white;
        margin-bottom: 1rem;
        box-shadow: 0 6px 20px rgba(0,0,0,0.18);
    }
    .hero-banner h1 { color: white; margin: 0; font-size: 1.9rem; font-weight: 800; }
    .hero-banner p { color: #e8f5e9; margin: 0.4rem 0 0 0; font-size: 0.98rem; }
    div[data-testid="metric-container"] {
        background: #ffffff;
        border: 1.5px solid #cbd5e1;
        border-left: 6px solid #1565c0;
        padding: 0.65rem 0.95rem;
        border-radius: 10px;
        box-shadow: 0 3px 8px rgba(0,0,0,0.06);
    }
    .stTabs [data-baseweb="tab-list"] { gap: 5px; flex-wrap: wrap; }
    .stTabs [data-baseweb="tab"] {
        background-color: #e2e8f0;
        color: #0f172a;
        border-radius: 8px 8px 0 0;
        padding: 8px 13px;
        font-weight: 700;
        font-size: 0.86rem;
    }
    .stTabs [aria-selected="true"] {
        background-color: #0b3c5d !important;
        color: white !important;
    }
    </style>
    <div class="hero-banner">
        <h1>🌾 Ultra-Pro Predictive Breeding &amp; Trial Portal</h1>
        <p>High-Clarity 2D Visuals • Enlarged GCA/SCA Side Labels • Dual Yield + DFF Crossing Plan • Built-in "How to Read" Guides • Multi-User Safe (10+ Concurrent)</p>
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
# HELPER: CLEAN STYLING, SAFE STRINGS & CHARTS
# ==========================================
def clean_id_series(series):
  s = series.astype(str).str.strip()
  is_null = series.isna() | s.str.lower().isin(
      ["none", "nan", "na", "n/a", "null", ""]
  )
  s = s.str.replace(r"\.0$", "", regex=True)
  return s.mask(is_null, "CHECK_OR_UNKNOWN")


def apply_pro_layout(fig, title, height=520, left_margin=90, right_margin=60):
  fig.update_layout(
      title=dict(text=f"<b>{title}</b>", font=dict(size=16, color="#0f172a")),
      plot_bgcolor="#ffffff",
      paper_bgcolor="#ffffff",
      height=height,
      margin=dict(l=left_margin, r=right_margin, t=60, b=60),
      font=dict(size=12, color="#0f172a"),
      xaxis=dict(
          showgrid=True,
          gridcolor="#e2e8f0",
          tickfont=dict(size=12, color="#0f172a"),
          title_font=dict(size=13, color="#0f172a"),
      ),
      yaxis=dict(
          showgrid=True,
          gridcolor="#e2e8f0",
          tickfont=dict(size=12, color="#0f172a"),
          title_font=dict(size=13, color="#0f172a"),
      ),
  )
  return fig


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
    min_height=460,
    row_px=28,
    left_margin=150,
    font_size=12,
):
  d = df_in.copy()
  d[y_col] = d[y_col].astype(str)
  text_data = d[text_col] if text_col and text_col in d.columns else None
  dyn_h = max(min_height, min(1400, len(d) * row_px))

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
    )
    fig.update_traces(
        textposition="outside",
        textfont=dict(size=font_size, color="#0f172a"),
        cliponaxis=False,
    )
    apply_pro_layout(fig, title, height=max(500, min_height), left_margin=70)
    fig.update_layout(
        xaxis={
            "categoryorder": (
                "total ascending" if ascending else "total descending"
            ),
            "tickangle": -45,
        }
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
              line=dict(color="#64748b", width=2.2),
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
            textfont=dict(size=font_size, color="#0f172a"),
            marker=dict(
                size=12, color=base_color, line=dict(width=1.5, color="white")
            ),
            name=x_col,
        )
    )
    apply_pro_layout(
        fig, title, height=dyn_h, left_margin=left_margin, right_margin=130
    )
    fig.update_layout(
        xaxis_title=x_col,
        yaxis_title=y_col,
        yaxis={
            "categoryorder": (
                "total ascending" if ascending else "total descending"
            )
        },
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
    )
    fig.update_traces(
        textposition="outside",
        textfont=dict(size=font_size, color="#0f172a"),
        cliponaxis=False,
    )
    apply_pro_layout(
        fig, title, height=dyn_h, left_margin=left_margin, right_margin=140
    )
    fig.update_layout(
        yaxis={
            "categoryorder": (
                "total ascending" if ascending else "total descending"
            )
        }
    )
  return fig


# ==========================================
# HELPER: MULTI-SHEET SAMPLE TEMPLATE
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

    sheet_label = f" | Sheet: **{selected_sheet}**" if selected_sheet else ""
    if has_genotypic_data:
      st.success(
          f"🧬 **GENOMIC + PHENOTYPIC MODE**{sheet_label} | Markers:"
          f" **{len(marker_cols)}** | Locations: **{len(chosen_locs)}** |"
          f" Auto-Reps: **{n_reps_used}**"
      )
    else:
      st.info(
          f"📊 **PHENOTYPIC-ONLY MODE**{sheet_label} | Locations:"
          f" **{len(chosen_locs)}** | Auto-Reps: **{n_reps_used}** |"
          f" Norm: **{norm_mode}**"
      )

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Observations", len(clean_df))
    m2.metric("Entries", clean_df[genotype_col].nunique())
    m3.metric("Environments", n_envs)
    m4.metric("Replications (r)", n_reps_used)
    m5.metric("Heritability (H²)", f"{h2_broad:.2f}")
    m6.metric("GAM% (i=5%)", f"{gam_pct:.1f}%")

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
        "🧬 GCA/SCA & Cross Counts",
        "🧪 Predictive Crossing Plan",
        "🔮 Genomic & Locus Effects",
        "📈 Modern GGE, AMMI & RN",
        "🎨 Elite Contrast & 4-Quad",
        "🌳 Diversity & Dendrogram",
        "🖼️ Custom Image Gallery",
        "📄 Complete Final Report",
    ])

    # ====================================================
    # TAB 1: NORMALITY, CV% vs H² & CORRELATIONS
    # ====================================================
    with tab1:
      with st.expander("📖 How to Read These Charts & Data"):
        st.markdown(
            "* **CV% vs. H²:** Ideal trials have **CV% < 10%** (low field error) and **H² > 0.60** (strong genetic signal).\n"
            "* **Q-Q Plot:** Points closely hugging the red dashed diagonal line indicate **Normal distribution**.\n"
            "* **Box / Violin / ECDF:** Compare medians, spread, and outliers across locations.\n"
            "* **Correlation Heatmap:** Values near **+1** (red) = strong positive link; near **−1** (blue) = strong inverse link."
        )
      st.subheader(f"📊 Normality, Location CV% vs. Heritability (H²): {primary_trait}")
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
          es_l = g.groupby(genotype_col)[primary_trait].agg(["mean", "std"])
          vp_l = float(es_l["mean"].var()) if len(es_l) > 1 else 0.0
          ve_l = float((es_l["std"].fillna(0) ** 2).mean())
          r_l = max(1, g[rep_col].nunique())
          vg_l = max(0.0, vp_l - ve_l / r_l)
          h2_l = (vg_l / (vg_l + ve_l / r_l)) if (vg_l + ve_l / r_l) > 0 else 0.0
          quality = "Excellent (<10%)" if cv_pct < 10 else ("Good (10–20%)" if cv_pct <= 20 else "High Error (>20%)")
          loc_rows.append({
              "Location": loc, "N": len(vals), "Reps": r_l, "Mean": round(mean_v, 2),
              "SD": round(sd_v, 2), "CV%": round(cv_pct, 2), "H2_Loc": round(h2_l, 3),
              "Quality": quality, "Shapiro_W": round(w_stat, 4), "p_value": round(p_val, 4),
              "Normality": "Normal (p>0.05)" if p_val > 0.05 else "Non-Normal",
              "Skewness": round(float(skew(vals)), 3), "Kurtosis": round(float(kurtosis(vals)), 3),
          })
      loc_cv_df = pd.DataFrame(loc_rows)
      st.dataframe(loc_cv_df, use_container_width=True)

      c1, c2 = st.columns(2)
      with c1:
        if not loc_cv_df.empty:
          fig_cv_h2 = go.Figure()
          fig_cv_h2.add_trace(go.Bar(x=loc_cv_df["Location"], y=loc_cv_df["CV%"], name="CV (%)", marker_color="#1565c0", text=loc_cv_df["CV%"].round(1), textposition="outside"))
          fig_cv_h2.add_trace(go.Scatter(x=loc_cv_df["Location"], y=loc_cv_df["H2_Loc"], name="Heritability (H²)", yaxis="y2", mode="lines+markers+text", line=dict(color="#2e7d32", width=3.5), marker=dict(size=12), text=loc_cv_df["H2_Loc"].round(2), textposition="top center"))
          apply_pro_layout(fig_cv_h2, "Location CV% vs. Heritability (H²)", height=480, left_margin=65, right_margin=65)
          fig_cv_h2.update_layout(yaxis=dict(title="CV (%)"), yaxis2=dict(title="Heritability (H²)", overlaying="y", side="right", range=[0, 1.1]), legend=dict(orientation="h", y=1.12))
          st.plotly_chart(fig_cv_h2, use_container_width=True)
      with c2:
        vals_all = clean_df[primary_trait].dropna().values
        if len(vals_all) >= 3:
          (osm, osr), (slope, intercept, r_qq) = probplot(vals_all, dist="norm")
          fig_qq = go.Figure()
          fig_qq.add_trace(go.Scatter(x=osm, y=osr, mode="markers", name="Observed", marker=dict(color="#1565c0", size=6)))
          fig_qq.add_trace(go.Scatter(x=osm, y=slope * osm + intercept, mode="lines", name="Normal Line", line=dict(color="#d32f2f", width=2.5, dash="dash")))
          apply_pro_layout(fig_qq, f"Normal Q-Q Plot ({norm_mode}) — R = {r_qq:.3f}", height=480, left_margin=65)
          fig_qq.update_layout(xaxis_title="Theoretical Quantiles", yaxis_title=f"Ordered {primary_trait}")
          st.plotly_chart(fig_qq, use_container_width=True)

      c3, c4 = st.columns(2)
      with c3:
        dist_view = st.radio("Distribution Plot Type:", ["Box Plot", "Violin Plot", "Histogram + Box", "ECDF Cumulative"], horizontal=True)
        if dist_view == "Box Plot":
          fig_d = px.box(clean_df, x=env_col, y=primary_trait, color=env_col, color_discrete_sequence=ENV_PALETTE, points="outliers")
        elif dist_view == "Violin Plot":
          fig_d = px.violin(clean_df, x=env_col, y=primary_trait, color=env_col, color_discrete_sequence=ENV_PALETTE, box=True, points="outliers")
        elif dist_view == "Histogram + Box":
          fig_d = px.histogram(clean_df, x=primary_trait, marginal="box", nbins=25, color_discrete_sequence=["#00897b"])
        else:
          fig_d = px.ecdf(clean_df, x=primary_trait, color=env_col, color_discrete_sequence=ENV_PALETTE)
        apply_pro_layout(fig_d, f"{dist_view} ({norm_mode})", height=460, left_margin=65)
        st.plotly_chart(fig_d, use_container_width=True)
      with c4:
        if len(trait_cols) >= 2:
          fig_corr = px.imshow(clean_df[trait_cols].corr(), text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1)
          apply_pro_layout(fig_corr, "Trait Correlation Matrix Heatmap (Pearson r)", height=460, left_margin=90)
          st.plotly_chart(fig_corr, use_container_width=True)
        else:
          st.info("Select ≥ 2 traits in the sidebar to view Trait Correlations.")

    # ====================================================
    # TAB 2: YIELD ADVANTAGE OVER UP TO 5 CHECKS
    # ====================================================
    with tab2:
      with st.expander("📖 How to Read These Charts & Data"):
        st.markdown(
            "* **Bars Above 0%:** Entry outperforms that commercial check.\n"
            "* **Expected Genetic Gain (ΔG):** Predicted improvement if the top selected % are advanced to the next generation."
        )
      st.subheader(f"🏆 Yield Advantage Over Up to 5 Commercial Checks: {primary_trait}")
      tc1, tc2 = st.columns([2, 1])
      with tc1:
        top_n_chk = st.slider("Select Top N Entries (Tab 2):", 5, 60, 15, step=5, key="slider_t2")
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
          chk_val = float(entry_stats.loc[entry_stats[genotype_col] == chk, "Mean"].values[0])
          col_name = f"% Adv vs {chk}"
          entry_stats[col_name] = ((entry_stats["Mean"] - chk_val) / abs(chk_val) * 100) if chk_val != 0 else 0.0
          pct_cols.append(col_name)
        entry_stats["Adv_vs_BestCheck"] = entry_stats["Mean"] - best_check_val
        entry_stats["Pct_Adv_vs_BestCheck"] = (entry_stats["Mean"] - best_check_val) / abs(best_check_val) * 100 if best_check_val != 0 else 0.0

        top_sub = entry_stats.sort_values("Mean", ascending=False).head(top_n_chk)
        melted_chk = top_sub.melt(id_vars=[genotype_col], value_vars=pct_cols, var_name="Check Comparison", value_name="% Advantage")
        fig_multi_chk = px.bar(melted_chk, x=genotype_col, y="% Advantage", color="Check Comparison", color_discrete_sequence=ENV_PALETTE, barmode="group", text_auto=".1f")
        fig_multi_chk.add_hline(y=0, line_dash="dash", line_color="black", line_width=2)
        apply_pro_layout(fig_multi_chk, f"Top {top_n_chk} Entries: % Yield Advantage vs {len(selected_checks)} Checks", height=540, left_margin=65)
        fig_multi_chk.update_layout(xaxis={"tickangle": -45})
        st.plotly_chart(fig_multi_chk, use_container_width=True)
      else:
        st.info("👈 Select 1 to 5 Check Hybrid(s) in the sidebar.")
      st.dataframe(entry_stats.sort_values("Mean", ascending=False).head(top_n_chk), use_container_width=True)

    # ====================================================
    # TAB 3: WAASBY SCORE
    # ====================================================
    with tab3:
      with st.expander("📖 How to Read These Charts & Data"):
        st.markdown(
            "* **WAASBY (0–100):** Higher score = best balance of **high yield** and **multi-location stability**.\n"
            "* **WAASB vs. Mean Scatter:** Look in the **Top-Left quadrant** (high mean, low WAASB = most stable top performers)."
        )
      st.subheader(f"⚖️ WAASBY Stability & Productivity Index: {primary_trait}")
      gxe_piv = clean_df.pivot_table(index=genotype_col, columns=env_col, values=primary_trait, aggfunc="mean")
      if gxe_piv.shape[1] >= 2 and gxe_piv.shape[0] >= 3:
        w1, w2 = st.columns(2)
        with w1:
          top_n_wb = st.slider("Select Top N Entries (Tab 3):", 5, 60, 20, step=5, key="slider_t3")
        with w2:
          w_y = st.slider("Weight for Performance (Y):", 0, 100, 60, step=5)
        w_s = 100 - w_y
        mat = gxe_piv.fillna(gxe_piv.mean())
        g_mean = mat.mean(axis=1)
        e_mean = mat.mean(axis=0)
        grand_m = mat.values.mean()
        gxe_int = mat.sub(g_mean, axis=0).sub(e_mean, axis=1) + grand_m
        U, S, Vt = np.linalg.svd(gxe_int.values, full_matrices=False)
        ev_weights = (S**2) / np.sum(S**2) if np.sum(S**2) > 0 else np.ones_like(S)
        waasb_vals = np.sum(np.abs(U) * ev_weights, axis=1)
        y_vals = g_mean.values
        r_y = (y_vals - y_vals.min()) / (y_vals.max() - y_vals.min()) * 100 if (y_vals.max() - y_vals.min()) > 0 else np.full_like(y_vals, 50.0)
        r_s = (waasb_vals.max() - waasb_vals) / (waasb_vals.max() - waasb_vals.min()) * 100 if (waasb_vals.max() - waasb_vals.min()) > 0 else np.full_like(waasb_vals, 50.0)
        waasby_df = pd.DataFrame({genotype_col: mat.index.astype(str), "Mean_Performance": y_vals, "WAASB_Score": waasb_vals, "WAASBY": (r_y * w_y + r_s * w_s) / 100.0}).sort_values("WAASBY", ascending=False)

        wc1, wc2 = st.columns(2)
        with wc1:
          st.plotly_chart(render_ranking_chart(waasby_df.head(top_n_wb), "WAASBY", genotype_col, f"Top {top_n_wb} WAASBY ({w_y}/{w_s})", global_chart_style, color_col="WAASBY", color_scale="Turbo", ascending=True, left_margin=160), use_container_width=True)
        with wc2:
          fig_ws = px.scatter(waasby_df, x="WAASB_Score", y="Mean_Performance", hover_name=genotype_col, color="WAASBY", color_continuous_scale="Plasma")
          fig_ws.add_hline(y=grand_m, line_dash="dash", line_color="black")
          apply_pro_layout(fig_ws, "WAASB vs. Mean Performance (Top-Left = Ideal)", height=520, left_margin=70)
          st.plotly_chart(fig_ws, use_container_width=True)
        st.dataframe(waasby_df.head(top_n_wb), use_container_width=True)
      else:
        st.info("ℹ️ WAASBY requires ≥ 2 environments and ≥ 3 genotypes.")

    # ====================================================
    # TAB 4: MGIDI
    # ====================================================
    with tab4:
      with st.expander("📖 How to Read These Charts & Data"):
        st.markdown(
            "* **MGIDI:** **Lower distance = closer to the ideal multi-trait genotype (Ideotype).**\n"
            "* **Radar Chart:** Larger shaded polygon covering all outer spokes indicates balanced superiority across traits."
        )
      st.subheader("🎯 MGIDI — Multi-Trait Genotype-Ideotype Distance Index")
      if len(trait_cols) >= 2:
        top_n_mg = st.slider("Select Top N Genotypes (Tab 4):", 5, 60, 20, step=5, key="slider_t4")
        dir_cols = st.columns(len(trait_cols))
        directions = {t: dir_cols[i].selectbox(f"Goal for {t}:", ["Higher is Better", "Lower is Better"], index=1 if "dff" in t.lower() or "day" in t.lower() else 0, key=f"dir_{t}") for i, t in enumerate(trait_cols)}
        mg_df = clean_df.groupby(genotype_col)[trait_cols].mean().fillna(clean_df[trait_cols].mean())
        scaled = pd.DataFrame(index=mg_df.index)
        for t in trait_cols:
          rng = (mg_df[t].max() - mg_df[t].min()) if (mg_df[t].max() - mg_df[t].min()) > 0 else 1.0
          scaled[t] = (mg_df[t] - mg_df[t].min()) / rng * 100.0 if directions[t] == "Higher is Better" else (mg_df[t].max() - mg_df[t]) / rng * 100.0
        f_scores = FactorAnalysis(n_components=min(2, len(trait_cols)), random_state=42).fit_transform(scaled.values)
        mgidi_df = pd.DataFrame({genotype_col: mg_df.index.astype(str), "MGIDI": np.sqrt(np.sum((f_scores - f_scores.max(axis=0)) ** 2, axis=1))}).sort_values("MGIDI", ascending=True)
        mc1, mc2 = st.columns(2)
        with mc1:
          st.plotly_chart(render_ranking_chart(mgidi_df.head(top_n_mg), "MGIDI", genotype_col, f"Top {top_n_mg} MGIDI (Lower = Better)", global_chart_style, color_col="MGIDI", color_scale="Tealgrn_r", text_fmt=".2f", ascending=False, left_margin=160), use_container_width=True)
        with mc2:
          top_rad = mgidi_df.head(min(8, top_n_mg))[genotype_col].tolist()
          fig_rad = go.Figure()
          for idx, g in enumerate(top_rad):
            fig_rad.add_trace(go.Scatterpolar(r=scaled.loc[g, trait_cols].values, theta=trait_cols, fill="toself", name=str(g), line=dict(color=ENV_PALETTE[idx % len(ENV_PALETTE)], width=2.5)))
          fig_rad.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 100])), title=f"<b>Top {len(top_rad)} MGIDI Ideotype Radar</b>", height=520)
          st.plotly_chart(fig_rad, use_container_width=True)
        st.dataframe(mgidi_df.head(top_n_mg), use_container_width=True)
      else:
        st.info("Select ≥ 2 traits in the sidebar to compute MGIDI.")

    # ====================================================
    # TAB 5: ENLARGED, CRYSTAL-CLEAR GCA / SCA
    # ====================================================
    with tab5:
      with st.expander("📖 How to Read These Charts & Data"):
        st.markdown(
            "* **GCA (General Combining Ability):** Positive bars (green/blue) = parents that consistently raise progeny performance.\n"
            "* **Bar Labels (`GCA | n=Crosses | +X.X%`):** Shows combining ability, number of hybrids tested (`n`), and % yield advantage over Best Check.\n"
            "* **Baker's Ratio:** Closer to **1.0** = additive gene action (GCA dominates); closer to **0.0** = non-additive/heterotic action (SCA dominates).\n"
            "* **SCA Heatmap:** Dark red cells = specific Line × Tester pairs with extra-strong positive nicking."
        )
      st.subheader(f"🧬 High-Clarity Parental GCA/SCA & Cross Counts (vs {best_check_name})")
      if lt_valid_df.empty:
        st.warning("⚠️ No valid Line × Tester crosses found.")
      else:
        top_n_gca = st.slider("Select Top N Parents (Tab 5):", 5, 60, 20, step=5, key="slider_t5")
        overall_lt = float(lt_valid_df[primary_trait].mean())

        gca_f = lt_valid_df.groupby(line_col).agg(N_Crosses=(tester_col, "nunique"), Mean_Yield=(primary_trait, "mean")).reset_index()
        gca_f["GCA_Female"] = gca_f["Mean_Yield"] - overall_lt
        gca_f["EBV_Female"] = overall_lt + 2 * gca_f["GCA_Female"]
        gca_f["Pct_Adv"] = (gca_f["Mean_Yield"] - best_check_val) / abs(best_check_val) * 100 if best_check_val != 0 else 0.0
        gca_f["Status"] = np.where(gca_f["GCA_Female"] >= 0, "Positive (+)", "Negative (-)")
        gca_f["Bar_Label"] = gca_f.apply(lambda r: f"{r['GCA_Female']:+.1f} | n={int(r['N_Crosses'])} | {r['Pct_Adv']:+.1f}%", axis=1)

        gca_m = lt_valid_df.groupby(tester_col).agg(N_Crosses=(line_col, "nunique"), Mean_Yield=(primary_trait, "mean")).reset_index()
        gca_m["GCA_Male"] = gca_m["Mean_Yield"] - overall_lt
        gca_m["EBV_Male"] = overall_lt + 2 * gca_m["GCA_Male"]
        gca_m["Pct_Adv"] = (gca_m["Mean_Yield"] - best_check_val) / abs(best_check_val) * 100 if best_check_val != 0 else 0.0
        gca_m["Status"] = np.where(gca_m["GCA_Male"] >= 0, "Positive (+)", "Negative (-)")
        gca_m["Bar_Label"] = gca_m.apply(lambda r: f"{r['GCA_Male']:+.1f} | n={int(r['N_Crosses'])} | {r['Pct_Adv']:+.1f}%", axis=1)

        cross_df = (
            lt_valid_df.groupby([line_col, tester_col, genotype_col])[primary_trait].mean().reset_index()
            .merge(gca_f[[line_col, "GCA_Female", "N_Crosses"]].rename(columns={"N_Crosses": "Line_Crosses"}), on=line_col)
            .merge(gca_m[[tester_col, "GCA_Male", "N_Crosses"]].rename(columns={"N_Crosses": "Tester_Crosses"}), on=tester_col)
        )
        cross_df["SCA_Cross"] = cross_df[primary_trait] - overall_lt - cross_df["GCA_Female"] - cross_df["GCA_Male"]
        cross_df["Pct_Adv"] = (cross_df[primary_trait] - best_check_val) / abs(best_check_val) * 100 if best_check_val != 0 else 0.0

        var_gca = gca_f["GCA_Female"].var() + gca_m["GCA_Male"].var()
        var_sca = cross_df["SCA_Cross"].var()
        bakers = (2 * var_gca) / (2 * var_gca + var_sca) if (2 * var_gca + var_sca) > 0 else 0.0
        st.metric("Baker's Ratio (2σ²GCA / (2σ²GCA + σ²SCA))", f"{bakers:.2f}")

        # Full-width enlarged charts for maximum side-label clarity!
        gf_top = gca_f.sort_values("GCA_Female", ascending=False).head(top_n_gca)
        st.plotly_chart(
            render_ranking_chart(
                gf_top, "GCA_Female", line_col,
                f"Top {top_n_gca} Female Line GCA (Label: GCA | n=Crosses | % Adv vs {best_check_name})",
                global_chart_style, color_col="Status", color_seq=["#2e7d32", "#c62828"],
                text_col="Bar_Label", ascending=True, min_height=560, row_px=34, left_margin=180, font_size=13,
            ),
            use_container_width=True,
        )
        st.dataframe(gf_top.drop(columns=["Bar_Label"]), use_container_width=True)

        gm_top = gca_m.sort_values("GCA_Male", ascending=False).head(top_n_gca)
        st.plotly_chart(
            render_ranking_chart(
                gm_top, "GCA_Male", tester_col,
                f"Top {top_n_gca} Male Tester GCA (Label: GCA | n=Crosses | % Adv vs {best_check_name})",
                global_chart_style, color_col="Status", color_seq=["#1565c0", "#ef6c00"],
                text_col="Bar_Label", ascending=True, min_height=480, row_px=38, left_margin=180, font_size=13,
            ),
            use_container_width=True,
        )
        st.dataframe(gm_top.drop(columns=["Bar_Label"]), use_container_width=True)

        sca_piv = cross_df.pivot_table(index=line_col, columns=tester_col, values="SCA_Cross", aggfunc="mean").head(top_n_gca)
        fig_sca = px.imshow(sca_piv, text_auto=".1f", color_continuous_scale="RdBu_r", aspect="auto")
        fig_sca.update_traces(textfont=dict(size=12))
        apply_pro_layout(fig_sca, f"Enlarged SCA Heatmap (Top {top_n_gca} Lines × Testers)", height=max(560, len(sca_piv) * 32), left_margin=170)
        st.plotly_chart(fig_sca, use_container_width=True)

    # ====================================================
    # TAB 6: PREDICTIVE CROSSING PLAN (BOTH YIELD & DFF!)
    # ====================================================
    with tab6:
      with st.expander("📖 How to Read These Charts & Data"):
        st.markdown(
            "* **Additive Prediction Formula:** $\\hat{Y}_{ij} = \\mu + \\text{GCA}_i + \\text{GCA}_j$ predicts expected F₁ **Yield** AND **DFF**.\n"
            "* **Top-Left in Yield vs. DFF Scatter:** High predicted yield with earlier (lower) flowering days—ideal commercial hybrids.\n"
            "* **Untested Filter:** Check the box to focus strictly on **brand-new crosses** not yet evaluated in the field."
        )
      st.subheader("🧪 Predictive Crossing Plan — Estimated F₁ Yield & DFF Together")
      if lt_valid_df.empty:
        st.warning("⚠️ Need valid Line × Tester crosses to predict F₁s.")
      else:
        cp_c1, cp_c2, cp_c3 = st.columns(3)
        with cp_c1:
          yield_guess = next((i for i, c in enumerate(trait_cols) if "yield" in c.lower()), 0)
          cp_yield_col = st.selectbox("Select Yield Trait:", trait_cols, index=yield_guess, key="cp_y_col")
        with cp_c2:
          dff_guess = next((i for i, c in enumerate(trait_cols) if any(k in c.lower() for k in ["dff", "flower", "day"])), None)
          dff_opts = ["None"] + trait_cols
          cp_dff_col = st.selectbox("Select DFF Trait:", dff_opts, index=(dff_guess + 1) if dff_guess is not None else 0, key="cp_d_col")
        with cp_c3:
          top_n_cp = st.slider("Top N Recommended Crosses:", 5, 60, 25, step=5, key="slider_t6_cp")

        mu_y = float(lt_valid_df[cp_yield_col].mean())
        gca_l_y = lt_valid_df.groupby(line_col)[cp_yield_col].mean() - mu_y
        gca_t_y = lt_valid_df.groupby(tester_col)[cp_yield_col].mean() - mu_y

        chk_y_val = float(clean_df.loc[clean_df[genotype_col].isin(selected_checks), cp_yield_col].mean()) if selected_checks else mu_y
        use_dff = cp_dff_col != "None"
        if use_dff:
          mu_d = float(lt_valid_df[cp_dff_col].mean())
          gca_l_d = lt_valid_df.groupby(line_col)[cp_dff_col].mean() - mu_d
          gca_t_d = lt_valid_df.groupby(tester_col)[cp_dff_col].mean() - mu_d

        existing_pairs = set(zip(lt_valid_df[line_col], lt_valid_df[tester_col]))
        plan_rows = []
        for l_name in gca_l_y.index:
          for t_name in gca_t_y.index:
            pred_y = mu_y + float(gca_l_y[l_name]) + float(gca_t_y[t_name])
            pct_adv = (pred_y - chk_y_val) / abs(chk_y_val) * 100 if chk_y_val != 0 else 0.0
            row = {
                "Proposed_Cross": f"{l_name} × {t_name}",
                "Female_Line": l_name,
                "Male_Tester": t_name,
                "Status": "Tested" if (l_name, t_name) in existing_pairs else "New (Untested)",
                "Predicted_Yield": round(pred_y, 2),
                "%_Adv_vs_Check": round(pct_adv, 2),
            }
            if use_dff:
              pred_d = mu_d + float(gca_l_d.get(l_name, 0)) + float(gca_t_d.get(t_name, 0))
              row["Predicted_DFF"] = round(pred_d, 1)
            plan_rows.append(row)

        plan_df = pd.DataFrame(plan_rows).sort_values("Predicted_Yield", ascending=False)
        filter_new = st.checkbox("Show ONLY New (Untested) Crosses", value=False)
        show_plan = (plan_df[plan_df["Status"] == "New (Untested)"] if filter_new else plan_df).head(top_n_cp)

        pc1, pc2 = st.columns([1.2, 1])
        with pc1:
          st.plotly_chart(
              render_ranking_chart(
                  show_plan, "Predicted_Yield", "Proposed_Cross",
                  f"Top {top_n_cp} Predicted Crosses by Yield ({cp_yield_col})",
                  global_chart_style, color_col="Status", color_seq=["#2e7d32", "#1565c0"],
                  ascending=True, left_margin=175,
              ),
              use_container_width=True,
          )
        with pc2:
          if use_dff:
            fig_cp = px.scatter(
                show_plan, x="Predicted_DFF", y="Predicted_Yield", color="Status",
                hover_name="Proposed_Cross", size="Predicted_Yield",
                color_discrete_sequence=["#2e7d32", "#1565c0"],
            )
            apply_pro_layout(fig_cp, f"Predicted Yield vs. Predicted DFF ({cp_dff_col})", height=520, left_margin=70)
            st.plotly_chart(fig_cp, use_container_width=True)
          else:
            st.info("Select a DFF trait above to view the Yield vs. DFF scatter chart.")
        st.dataframe(show_plan, use_container_width=True)

    # ====================================================
    # TAB 7: GENOMIC SELECTION & SINGLE-LOCUS EFFECT
    # ====================================================
    with tab7:
      with st.expander("📖 How to Read These Charts & Data"):
        st.markdown(
            "* **CV Accuracy (r):** Correlation between observed and predicted GEBV (higher = stronger marker predictability).\n"
            "* **Single-Locus Δ:** Difference between lines carrying the marker vs. absent. Green significant bars = strong positive QTL/marker."
        )
      st.subheader("🔮 Genomic Selection (GEBV), Marker Profile & Single-Locus Δ Effect")
      if has_genotypic_data and len(clean_df) >= 10:
        top_n_gen = st.slider("Top N Entries for Marker Heatmap (Tab 7):", 5, 60, 25, step=5, key="slider_t7_gen")
        X = clean_df[marker_cols].fillna(0).astype(np.float64)
        y = clean_df[primary_trait].astype(np.float64)
        if X.var().sum() > 0:
          model = Ridge(alpha=1.0)
          n_splits = min(5, len(clean_df))
          cv_preds = cross_val_predict(model, X, y, cv=KFold(n_splits=n_splits, shuffle=True, random_state=42))
          r_acc, _ = pearsonr(y, cv_preds)
          st.metric(f"{n_splits}-Fold Cross-Validation Accuracy (r)", f"{r_acc:.3f}")
          gc1, gc2 = st.columns(2)
          with gc1:
            fig_gp = px.scatter(x=y, y=cv_preds, trendline="ols", labels={"x": "Observed", "y": "CV Predicted GEBV"}, color_discrete_sequence=["#6a1b9a"])
            apply_pro_layout(fig_gp, "Observed vs. Cross-Validated GEBV", height=480, left_margin=65)
            st.plotly_chart(fig_gp, use_container_width=True)
          with gc2:
            eff_rows = []
            for m in marker_cols:
              carriers = clean_df.loc[clean_df[m] >= 1, primary_trait].dropna()
              absent = clean_df.loc[clean_df[m] == 0, primary_trait].dropna()
              if len(carriers) >= 2 and len(absent) >= 2:
                delta = float(carriers.mean() - absent.mean())
                _, pval = mannwhitneyu(carriers, absent, alternative="two-sided")
                sig = "Significant (p<0.05)" if pval < 0.05 else ("Trend (p<0.15)" if pval < 0.15 else "Non-Sig")
                eff_rows.append({"Marker": m, "Delta_Effect": delta, "p_value": pval, "Significance": sig})
            if eff_rows:
              eff_df = pd.DataFrame(eff_rows).sort_values("Delta_Effect")
              fig_eff = px.bar(eff_df, x="Delta_Effect", y="Marker", orientation="h", color="Significance", color_discrete_map={"Significant (p<0.05)": "#2e7d32", "Trend (p<0.15)": "#81c784", "Non-Sig": "#90caf9"})
              fig_eff.add_vline(x=0, line_color="black")
              apply_pro_layout(fig_eff, "Single-Locus Effect (Carriers − Absent)", height=480, left_margin=110)
              st.plotly_chart(fig_eff, use_container_width=True)
          m_piv = clean_df.groupby(genotype_col)[marker_cols].mean().head(top_n_gen)
          fig_mp = px.imshow(m_piv, color_continuous_scale="YlGnBu", aspect="auto")
          apply_pro_layout(fig_mp, f"Marker Dosage Profile (Top {top_n_gen} Entries)", height=520, left_margin=160)
          st.plotly_chart(fig_mp, use_container_width=True)
      else:
        st.info("📊 No molecular marker columns (`M_*`, `SNP_*`) detected — upload genotypic data to unlock GEBV.")

    # ====================================================
    # TAB 8: GGE, AMMI-1 & REACTION NORMS
    # ====================================================
    with tab8:
      with st.expander("📖 How to Read These Charts & Data"):
        st.markdown(
            "* **Which-Won-Where:** Vertex genotype at the corner of each sector is the winner for the locations inside that sector.\n"
            "* **Mean vs. Stability (AEA):** Follow the blue arrow for higher mean; shorter dashed line to the blue axis = greater stability.\n"
            "* **AMMI-1:** Points near horizontal line (`IPCA1 = 0`) are most stable across environments."
        )
      st.subheader(f"📈 Color-Coded Modern GGE, AMMI-1 & Reaction Norms: {primary_trait}")
      gxe_piv = clean_df.pivot_table(index=genotype_col, columns=env_col, values=primary_trait, aggfunc="mean")
      if gxe_piv.shape[1] >= 2 and gxe_piv.shape[0] >= 3:
        top_n_gge = st.slider("Select Top N Entries (Tab 8):", 5, 60, 25, step=5, key="slider_t8_g")
        top_names = entry_stats.sort_values("Mean", ascending=False).head(top_n_gge)[genotype_col].tolist()
        mat = gxe_piv.loc[gxe_piv.index.isin(top_names)].fillna(gxe_piv.mean())
        centered = mat - mat.mean(axis=0)
        pca_gge = PCA(n_components=2)
        g_sc = pca_gge.fit_transform(centered.values)
        e_ld = pca_gge.components_.T * np.sqrt(pca_gge.explained_variance_)
        ve = pca_gge.explained_variance_ratio_ * 100
        g_max, e_max = max(np.abs(g_sc).max(), 1e-6), max(np.abs(e_ld).max(), 1e-6)
        arrow_scale = 0.85 * (g_max / e_max)
        e_sc = e_ld * arrow_scale
        env_names = [str(e) for e in centered.columns]

        gge_view = st.radio(
            "Select Biplot / GxE View:",
            ["1. Which-Won-Where (Polygon)", "2. Mean vs. Stability (AEA)", "3. Discriminativeness vs. Representativeness", "4. Location Corr. & AMMI-1", "5. Reaction Norm Lines"],
            horizontal=True,
        )
        if gge_view == "4. Location Corr. & AMMI-1":
          ac1, ac2 = st.columns(2)
          with ac1:
            fig_lc = px.imshow(mat.corr(), text_auto=".2f", color_continuous_scale="RdYlGn", zmin=-1, zmax=1)
            apply_pro_layout(fig_lc, "Inter-Location Correlation Heatmap (r)", height=520, left_margin=70)
            st.plotly_chart(fig_lc, use_container_width=True)
          with ac2:
            g_mean = mat.mean(axis=1)
            e_mean = mat.mean(axis=0)
            U, S, Vt = np.linalg.svd((mat.sub(g_mean, axis=0).sub(e_mean, axis=1) + mat.values.mean()).values, full_matrices=False)
            fig_ammi = go.Figure()
            fig_ammi.add_hline(y=0, line_dash="dash", line_color="gray")
            fig_ammi.add_vline(x=float(mat.values.mean()), line_dash="dash", line_color="#1565c0")
            fig_ammi.add_trace(go.Scatter(x=g_mean.values, y=U[:, 0] * np.sqrt(S[0]), mode="markers+text", text=mat.index.astype(str), textposition="top center", textfont=dict(size=9), marker=dict(size=8, color="#37474f"), name="Genotypes"))
            for i, en in enumerate(env_names):
              clr = ENV_PALETTE[i % len(ENV_PALETTE)]
              fig_ammi.add_trace(go.Scatter(x=[float(e_mean.iloc[i])], y=[float(Vt[0, i] * np.sqrt(S[0]))], mode="markers+text", text=[f"<b>{en}</b>"], textposition="top center", textfont=dict(size=12, color=clr), marker=dict(size=13, symbol="diamond", color=clr, line=dict(width=1.5, color="black")), name=f"Loc: {en}"))
            apply_pro_layout(fig_ammi, f"AMMI-1 Biplot (Top {top_n_gge})", height=520, left_margin=70)
            st.plotly_chart(fig_ammi, use_container_width=True)
        elif gge_view == "5. Reaction Norm Lines":
          rn_df = mat.reset_index().melt(id_vars=genotype_col, var_name="Location", value_name=primary_trait)
          fig_rn = px.line(rn_df, x="Location", y=primary_trait, color=genotype_col, markers=True, color_discrete_sequence=ENV_PALETTE)
          apply_pro_layout(fig_rn, f"Reaction Norms Across Locations (Top {top_n_gge})", height=560, left_margin=70)
          st.plotly_chart(fig_rn, use_container_width=True)
        else:
          fig_gge = go.Figure()
          fig_gge.add_hline(y=0, line_dash="dot", line_color="#90a4ae")
          fig_gge.add_vline(x=0, line_dash="dot", line_color="#90a4ae")
          if gge_view == "1. Which-Won-Where (Polygon)" and len(g_sc) >= 3:
            hull = ConvexHull(g_sc)
            hp = np.append(hull.vertices, hull.vertices[0])
            fig_gge.add_trace(go.Scatter(x=g_sc[hp, 0], y=g_sc[hp, 1], mode="lines", line=dict(color="#2e7d32", width=2.8), fill="toself", fillcolor="rgba(46,125,50,0.07)", name="Polygon"))
            for i in range(len(hull.vertices)):
              p1, p2 = g_sc[hull.vertices[i]], g_sc[hull.vertices[(i + 1) % len(hull.vertices)]]
              edge = p2 - p1
              perp = np.array([-edge[1], edge[0]])
              nrm = np.linalg.norm(perp)
              if nrm > 0:
                perp /= nrm
                if np.dot(perp, (p1 + p2) / 2) < 0: perp = -perp
                fig_gge.add_trace(go.Scatter(x=[0, perp[0] * g_max * 1.3], y=[0, perp[1] * g_max * 1.3], mode="lines", line=dict(color="#607d8b", width=1.4, dash="dash"), showlegend=False))
          elif gge_view == "2. Mean vs. Stability (AEA)":
            aea = e_sc.mean(axis=0)
            if np.linalg.norm(aea) > 0:
              au = aea / np.linalg.norm(aea)
              ap = np.array([-au[1], au[0]])
              sp = g_max * 1.2
              fig_gge.add_trace(go.Scatter(x=[-au[0] * sp, au[0] * sp], y=[-au[1] * sp, au[1] * sp], mode="lines", line=dict(color="#1565c0", width=3), name="AEA Axis"))
              fig_gge.add_trace(go.Scatter(x=[-ap[0] * sp, ap[0] * sp], y=[-ap[1] * sp, ap[1] * sp], mode="lines", line=dict(color="#c62828", width=2.2, dash="dash"), name="Stability Axis"))
          else:
            th = np.linspace(0, 2 * np.pi, 100)
            for frac in [0.33, 0.66, 1.0]:
              r = e_max * arrow_scale * frac
              fig_gge.add_trace(go.Scatter(x=r * np.cos(th), y=r * np.sin(th), mode="lines", line=dict(color="#90a4ae", width=1.2, dash="dot"), showlegend=False))
          fig_gge.add_trace(go.Scatter(x=g_sc[:, 0], y=g_sc[:, 1], mode="markers+text", text=centered.index.astype(str), textposition="top center", textfont=dict(size=10, color="#0f172a"), marker=dict(size=9, color="#374151", line=dict(width=1, color="white")), name="Genotypes"))
          for i, en in enumerate(env_names):
            clr = ENV_PALETTE[i % len(ENV_PALETTE)]
            fig_gge.add_trace(go.Scatter(x=[0, e_sc[i, 0]], y=[0, e_sc[i, 1]], mode="lines+markers+text", text=["", f"<b>{en}</b>"], textposition="top center", textfont=dict(size=13, color=clr), line=dict(color=clr, width=3.2), marker=dict(size=[0, 13], symbol=["circle", "diamond"], color=clr, line=dict(width=1.5, color="black")), name=f"Loc: {en}"))
          apply_pro_layout(fig_gge, f"{gge_view} — PC1 ({ve[0]:.1f}%) vs PC2 ({ve[1]:.1f}%)", height=640, left_margin=70)
          fig_gge.update_layout(yaxis=dict(scaleanchor="x", scaleratio=1))
          st.plotly_chart(fig_gge, use_container_width=True)
      else:
        st.info("ℹ️ GGE Biplot requires ≥ 2 environments and ≥ 3 genotypes.")

    # ====================================================
    # TAB 9: ELITE CONTRAST & 4-QUADRANT (WITH FULL TABLES)
    # ====================================================
    with tab9:
      with st.expander("📖 How to Read These Charts & Data"):
        st.markdown(
            "* **Tier 1 (Green, Top-Left):** High Mean + Low SD = **Elite & Consistent** (top candidates for release).\n"
            "* **Tier 3 (Orange, Top-Right):** High Mean + High SD = **Specific Adaptation** to favorable locations."
        )
      st.subheader("🎨 Elite vs. Bottom Contrast & 4-Quadrant Classification")
      top_n_eb = st.slider("Select Top / Bottom N Entries (Tab 9):", 5, 60, 15, step=5, key="slider_t9_eb")
      e_mean_df = clean_df.groupby(genotype_col)[primary_trait].agg(["mean", "std", "count"]).sort_values("mean", ascending=False).reset_index()
      e_mean_df.columns = [genotype_col, primary_trait, "SD", "Count"]
      cc1, cc2 = st.columns(2)
      with cc1:
        st.plotly_chart(render_ranking_chart(e_mean_df.head(top_n_eb), primary_trait, genotype_col, f"Top {top_n_eb} Elite Entries", global_chart_style, color_seq=["#2e7d32"], ascending=True, left_margin=160), use_container_width=True)
        st.dataframe(e_mean_df.head(top_n_eb), use_container_width=True)
      with cc2:
        st.plotly_chart(render_ranking_chart(e_mean_df.tail(top_n_eb), primary_trait, genotype_col, f"Bottom {top_n_eb} Entries", global_chart_style, color_seq=["#c62828"], ascending=True, left_margin=160), use_container_width=True)
        st.dataframe(e_mean_df.tail(top_n_eb), use_container_width=True)

      q_df = clean_df.groupby(genotype_col)[primary_trait].agg(["mean", "std"]).reset_index()
      q_df["std"] = q_df["std"].fillna(0)
      med_mean, med_sd = float(q_df["mean"].median()), float(q_df["std"].median())
      q_df["Tier"] = q_df.apply(lambda r: "Tier 1: Elite & Consistent" if r["mean"] >= med_mean and r["std"] <= med_sd else ("Tier 2: Ultra-Consistent" if r["mean"] < med_mean and r["std"] <= med_sd else ("Tier 3: High-Mean Specific Adaptation" if r["mean"] >= med_mean else "Tier 4: Low Mean / Variable")), axis=1)
      fig_quad = px.scatter(q_df, x="std", y="mean", color="Tier", hover_name=genotype_col, color_discrete_map={"Tier 1: Elite & Consistent": "#2e7d32", "Tier 2: Ultra-Consistent": "#1565c0", "Tier 3: High-Mean Specific Adaptation": "#ef6c00", "Tier 4: Low Mean / Variable": "#c62828"})
      fig_quad.add_vline(x=med_sd, line_dash="dash", line_color="black")
      fig_quad.add_hline(y=med_mean, line_dash="dash", line_color="black")
      apply_pro_layout(fig_quad, f"4-Quadrant Classification — {primary_trait} (Top-Left = Elite)", height=540, left_margin=70)
      st.plotly_chart(fig_quad, use_container_width=True)
      st.dataframe(q_df.sort_values(["Tier", "mean"], ascending=[True, False]), use_container_width=True)

    # ====================================================
    # TAB 10: DIVERSITY & CLUSTER-COLOR-SYNCED DENDROGRAM
    # ====================================================
    with tab10:
      with st.expander("📖 How to Read These Charts & Data"):
        st.markdown(
            "* **2D PCA Clusters:** Entries in different clusters are genetically/phenotypically diverse—good parents for **heterotic crosses**.\n"
            "* **Dendrogram:** Branch colors update automatically whenever you change the **Clusters (K)** slider."
        )
      st.subheader("🌳 Diversity Clustering & Cluster-Synced Dendrogram")
      d1, d2 = st.columns(2)
      with d1:
        top_n_dend = st.slider("Select Top N Entries (Tab 10):", 5, 60, 30, step=5, key="slider_t10_d")
      feat_df = clean_df.groupby(genotype_col)[marker_cols if has_genotypic_data else trait_cols].mean().fillna(0).astype(np.float64)
      if len(feat_df) >= 2:
        with d2:
          k = st.slider("Clusters (K):", 2, min(6, len(feat_df)), min(3, len(feat_df)))
        coords = PCA(n_components=min(2, feat_df.shape[1])).fit_transform(feat_df.values)
        cl = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(feat_df.values)
        cl_df = pd.DataFrame({genotype_col: feat_df.index.astype(str), "PC1": coords[:, 0], "PC2": coords[:, 1] if coords.shape[1] > 1 else 0, "Cluster": [f"Cluster_{c+1}" for c in cl]})
        fig_cl = px.scatter(cl_df, x="PC1", y="PC2", color="Cluster", color_discrete_sequence=ENV_PALETTE, hover_name=genotype_col)
        apply_pro_layout(fig_cl, f"2D PCA Diversity Clusters (K = {k})", height=480, left_margin=65)
        st.plotly_chart(fig_cl, use_container_width=True)

        dend = feat_df.head(top_n_dend)
        Z = linkage(dend.values, method="ward")
        dl = sorted(Z[:, 2], reverse=True)
        ct = float((dl[k - 2] + dl[k - 1]) / 2.0) if len(dl) >= k and k >= 2 else 0.7 * float(max(Z[:, 2]))
        fig_d = ff.create_dendrogram(dend.values, labels=dend.index.astype(str).tolist(), linkagefun=lambda x: Z, color_threshold=ct, colorscale=ENV_PALETTE[: max(k + 1, 4)])
        apply_pro_layout(fig_d, f"Hierarchical Dendrogram (Top {top_n_dend} | Colored for K={k} Clusters)", height=520, left_margin=70)
        st.plotly_chart(fig_d, use_container_width=True)

    # ====================================================
    # TAB 11: CUSTOM UPLOADED IMAGE GALLERY
    # ====================================================
    with tab11:
      st.subheader("🖼️ Custom Analysis Image Gallery")
      uploaded_imgs = st.file_uploader("Upload Your Custom Figures (.png, .jpg, .jpeg):", type=["png", "jpg", "jpeg"], accept_multiple_files=True)
      if uploaded_imgs:
        for img_file in uploaded_imgs:
          st.image(img_file, caption=img_file.name, use_container_width=True)
      else:
        st.info("Upload one or more PNG/JPG images above to display them here.")

    # ====================================================
    # TAB 12: COMPLETE FINAL EXECUTIVE REPORT & EXPORTS
    # ====================================================
    with tab12:
      st.subheader("📄 Complete Predictive Breeding Executive Report")
      top_entry_name = entry_stats.sort_values("Mean", ascending=False).iloc[0][genotype_col]
      top_entry_val = entry_stats.sort_values("Mean", ascending=False).iloc[0]["Mean"]
      report_md = f"""# Predictive Breeding & Trial Analysis Report
**Dataset:** `{uploaded_file.name}` {f"| **Sheet:** `{selected_sheet}`" if selected_sheet else ""}
**Primary Trait:** `{primary_trait}` | **Locations:** `{len(chosen_locs)}` ({loc_scope}) | **Normalization:** `{norm_mode}`
**Mode:** `{"Genomic + Phenotypic" if has_genotypic_data else "Phenotypic-Only"}` | **Replications Used (r):** `{n_reps_used}`

## 1. Genetic Parameters & Heritability
* **Total Observations:** {len(clean_df)} | **Entries:** {clean_df[genotype_col].nunique()} | **Environments:** {n_envs}
* **Grand Mean:** {grand_mean:.2f} | **GCV:** {gcv_pct:.2f}% | **PCV:** {pcv_pct:.2f}%
* **Broad-Sense Heritability (H²):** {h2_broad:.3f} | **GAM% (i=5%):** {gam_pct:.2f}%

## 2. Top Performing Entry & Multi-Check Comparison
* **Top Overall Entry:** **{top_entry_name}** (Mean: **{top_entry_val:.2f}**)
* **Best Check Benchmark:** **{best_check_name}** ({best_check_val:.2f})
"""
      st.markdown(report_md)
      ex1, ex2 = st.columns(2)
      with ex1:
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="xlsxwriter") as writer:
          clean_df.to_excel(writer, sheet_name="Normalized_Data", index=False)
          if "loc_cv_df" in locals(): loc_cv_df.to_excel(writer, sheet_name="Normality_CV_H2", index=False)
          entry_stats.to_excel(writer, sheet_name="BLUP_5Check_Advantage", index=False)
          if "waasby_df" in locals(): waasby_df.to_excel(writer, sheet_name="WAASBY", index=False)
          if "mgidi_df" in locals(): mgidi_df.to_excel(writer, sheet_name="MGIDI", index=False)
          if "gca_f" in locals():
            gca_f.drop(columns=["Bar_Label"], errors="ignore").to_excel(writer, sheet_name="Female_GCA_EBV", index=False)
            gca_m.drop(columns=["Bar_Label"], errors="ignore").to_excel(writer, sheet_name="Male_GCA_EBV", index=False)
            cross_df.to_excel(writer, sheet_name="SCA_Crosses", index=False)
          if "plan_df" in locals(): plan_df.to_excel(writer, sheet_name="Predictive_Crossing_Plan", index=False)
          q_df.to_excel(writer, sheet_name="4_Quadrant_Tiers", index=False)
        st.download_button("📥 Download Master Excel Report (.xlsx)", buf.getvalue(), "Ultra_Pro_Predictive_Breeding_Report.xlsx", mime="application/vnd.ms-excel")
      with ex2:
        st.download_button("📄 Download Executive Summary Report (.md)", report_md, "Predictive_Breeding_Executive_Report.md", mime="text/markdown")

  except Exception as err:
    st.error(f"❌ Error executing analysis: {err}")

else:
  st.info("👈 Upload your Excel/CSV file in the sidebar (or download a multi-sheet sample template to test all 12 tabs).")
