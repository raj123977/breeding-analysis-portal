import io
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
import plotly.graph_objects as go
from scipy.cluster.hierarchy import linkage
from scipy.spatial import ConvexHull
from scipy.stats import (
    f as f_dist,
    kurtosis,
    mannwhitneyu,
    pearsonr,
    probplot,
    shapiro,
    skew,
    t as t_dist,
)
from sklearn.cluster import KMeans
from sklearn.decomposition import FactorAnalysis, PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_predict
import streamlit as st

# ==========================================
# PAGE CONFIGURATION & HIGH-VISIBILITY CSS
# ==========================================
st.set_page_config(
    page_title="Enterprise Predictive Breeding & Phenome Portal",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

HD_PLOT_CONFIG = {
    "toImageButtonOptions": {
        "format": "png",
        "filename": "breeding_analysis_chart",
        "scale": 3,
    },
    "displaylogo": False,
}

st.markdown(
    """
    <style>
    .stApp { background-color: #f8fafc; }
    .hero-banner {
        background: linear-gradient(120deg, #0b3c5d 0%, #00695c 45%, #2e7d32 80%, #f57c00 100%);
        padding: 1.45rem 1.85rem;
        border-radius: 14px;
        color: white;
        margin-bottom: 1rem;
        box-shadow: 0 8px 22px rgba(11, 60, 93, 0.22);
    }
    .hero-banner h1 { color: #ffffff; margin: 0; font-size: 1.9rem; font-weight: 800; }
    .hero-banner p { color: #e0f7fa; margin: 0.35rem 0 0 0; font-size: 0.98rem; font-weight: 500; }
    div[data-testid="metric-container"] {
        background: linear-gradient(135deg, #ffffff 0%, #f1f5f9 100%);
        border: 1px solid #cbd5e1;
        border-left: 6px solid #1565c0;
        border-top: 2px solid #2e7d32;
        padding: 0.65rem 0.95rem;
        border-radius: 10px;
        box-shadow: 0 3px 8px rgba(0,0,0,0.06);
    }
    .stTabs [data-baseweb="tab-list"] { gap: 6px; flex-wrap: wrap; }
    .stTabs [data-baseweb="tab"] {
        background-color: #e2e8f0;
        border-radius: 8px 8px 0 0;
        padding: 8px 13px;
        font-weight: 700;
        font-size: 0.85rem;
        color: #0f172a;
        border: 1px solid #cbd5e1;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(90deg, #0b3c5d 0%, #1b5e20 100%) !important;
        color: #ffffff !important;
    }
    </style>
    <div class="hero-banner">
        <h1>🌾 Enterprise Predictive Breeding &amp; Trial Analysis Portal</h1>
        <p>Pooled ANOVA + LSD/CD • Env-Adjusted GCA/SCA • Full G×E H² • Check-Based CV% • Non-Overlapping 3× HD Charts</p>
    </div>
    """,
    unsafe_allow_html=True,
)

ENV_PALETTE = [
    "#D32F2F",
    "#1565C0",
    "#2E7D32",
    "#EF6C00",
    "#7B1FA2",
    "#00838F",
    "#C2185B",
    "#F9A825",
    "#4E342E",
    "#0277BD",
    "#558B2F",
    "#283593",
]


# ==========================================
# GLOBAL NON-OVERLAPPING CHART STYLING
# ==========================================
def apply_pro_style(
    fig,
    title=None,
    height=520,
    left_margin=85,
    right_margin=55,
    top_margin=88,
    bottom_margin=95,
    legend_bottom=False,
):
  legend_cfg = dict(
      font=dict(size=12, color="#0f172a"),
      bgcolor="rgba(255,255,255,0.95)",
      bordercolor="#cbd5e1",
      borderwidth=1,
  )
  if legend_bottom:
    legend_cfg.update(
        orientation="h",
        yanchor="top",
        y=-0.22,
        xanchor="center",
        x=0.5,
    )
    bottom_margin = max(bottom_margin, 115)

  fig.update_layout(
      title=dict(
          text=f"<b>{title}</b>" if title else None,
          font=dict(size=15, color="#0f172a"),
          x=0.01,
          y=0.96,
          xanchor="left",
          yanchor="top",
      )
      if title
      else None,
      plot_bgcolor="#ffffff",
      paper_bgcolor="#ffffff",
      font=dict(family="Arial, sans-serif", size=12, color="#1e293b"),
      height=height,
      margin=dict(l=left_margin, r=right_margin, t=top_margin, b=bottom_margin),
      xaxis=dict(
          showgrid=True,
          gridcolor="#e2e8f0",
          zeroline=True,
          zerolinecolor="#64748b",
          automargin=True,
          title_font=dict(size=13, color="#0f172a"),
          tickfont=dict(size=11, color="#0f172a"),
      ),
      yaxis=dict(
          showgrid=True,
          gridcolor="#e2e8f0",
          zeroline=True,
          zerolinecolor="#64748b",
          automargin=True,
          title_font=dict(size=13, color="#0f172a"),
          tickfont=dict(size=11, color="#0f172a"),
      ),
      legend=legend_cfg,
      uniformtext_minsize=9,
      uniformtext_mode="hide",
  )
  return fig


def clean_id_series(series):
  s = series.astype(str).str.strip()
  is_null = series.isna() | s.str.lower().isin(
      ["none", "nan", "na", "n/a", "null", ""]
  )
  s = s.str.replace(r"\.0$", "", regex=True)
  s = s.mask(is_null, "CHECK_OR_UNKNOWN")
  return s


def render_ranking_chart(
    df_in,
    x_col,
    y_col,
    title,
    style="Horizontal Bar",
    color_col=None,
    color_scale="Turbo",
    color_seq=None,
    text_col=None,
    text_fmt=".1f",
    ascending=False,
    left_margin=175,
    min_height=500,
):
  d = df_in.copy()
  d[y_col] = d[y_col].astype(str)
  text_data = d[text_col] if text_col and text_col in d.columns else None
  dyn_height = max(min_height, min(1400, len(d) * 34 + 150))

  vals = d[x_col].dropna().values
  x_min = float(min(0, vals.min())) if len(vals) else 0
  x_max = float(max(0, vals.max())) if len(vals) else 1
  pad = (x_max - x_min) * 0.28 if x_max > x_min else 1.0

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
        textfont=dict(size=11, color="#0f172a"),
        cliponaxis=False,
    )
    apply_pro_style(
        fig,
        title=title,
        height=max(560, min_height),
        left_margin=85,
        right_margin=60,
        bottom_margin=120,
        legend_bottom=True if color_col else False,
    )
    fig.update_layout(
        xaxis={
            "categoryorder": (
                "total ascending" if ascending else "total descending"
            ),
            "tickangle": -45,
        },
        yaxis={"range": [x_min - pad * 0.2, x_max + pad]},
    )
  elif style == "Lollipop / Dot Plot":
    fig = go.Figure()
    c_vals = d[x_col].values
    cats = d[y_col].values
    lbls = (
        text_data.values
        if text_data is not None
        else [f"{v:{text_fmt}}" for v in c_vals]
    )
    base_color = color_seq[0] if color_seq else "#1565C0"
    for cat, val in zip(cats, c_vals):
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
            x=c_vals,
            y=cats,
            mode="markers+text",
            text=lbls,
            textposition="middle right",
            textfont=dict(size=11, color="#0f172a"),
            marker=dict(
                size=12, color=base_color, line=dict(width=1.5, color="white")
            ),
            name=x_col,
        )
    )
    apply_pro_style(
        fig,
        title=title,
        height=dyn_height,
        left_margin=left_margin,
        right_margin=160,
        legend_bottom=True,
    )
    fig.update_layout(
        xaxis_title=x_col,
        yaxis_title=y_col,
        xaxis={"range": [x_min - pad * 0.2, x_max + pad]},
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
        textfont=dict(size=11, color="#0f172a"),
        cliponaxis=False,
    )
    apply_pro_style(
        fig,
        title=title,
        height=dyn_height,
        left_margin=left_margin,
        right_margin=165,
        legend_bottom=True if color_col else False,
    )
    fig.update_layout(
        xaxis={"range": [x_min - (pad * 0.55 if x_min < 0 else 0), x_max + pad]},
        yaxis={
            "categoryorder": (
                "total ascending" if ascending else "total descending"
            )
        },
    )
  return fig


# ==========================================
# POOLED ANOVA + LSD / CD HELPER
# ==========================================
def sig_stars(p):
  if pd.isna(p):
    return "—"
  if p < 0.001:
    return "***"
  if p < 0.01:
    return "**"
  if p < 0.05:
    return "*"
  return "ns"


def compute_pooled_anova(df_in, geno_col, env_col, trait_col, var_e_plot, n_reps):
  d = df_in[[geno_col, env_col, trait_col]].dropna().copy()
  N = len(d)
  gm = float(d[trait_col].mean())
  n_g = d[geno_col].nunique()
  n_e = d[env_col].nunique()
  ss_tot = float(((d[trait_col] - gm) ** 2).sum())

  g_grp = d.groupby(geno_col)[trait_col].agg(["count", "mean"])
  ss_g = float((g_grp["count"] * (g_grp["mean"] - gm) ** 2).sum())
  df_g = max(1, n_g - 1)
  ms_g = ss_g / df_g

  if n_e >= 2:
    e_grp = d.groupby(env_col)[trait_col].agg(["count", "mean"])
    ss_e = float((e_grp["count"] * (e_grp["mean"] - gm) ** 2).sum())
    df_e = max(1, n_e - 1)
    ms_e = ss_e / df_e

    ge_grp = d.groupby([geno_col, env_col])[trait_col].agg(["count", "mean"])
    ss_cells = float((ge_grp["count"] * (ge_grp["mean"] - gm) ** 2).sum())
    ss_ge = max(0.0, ss_cells - ss_g - ss_e)
    df_ge = max(1, len(ge_grp) - n_g - n_e + 1)
    ms_ge = ss_ge / df_ge

    df_err = N - len(ge_grp)
    if df_err > 0:
      ss_err = max(0.0, ss_tot - ss_cells)
      ms_err = ss_err / df_err
      err_label = "Residual / Plot Error"
      f_ge = (ms_ge / ms_err) if ms_err > 0 else np.nan
      p_ge = (
          float(1 - f_dist.cdf(f_ge, df_ge, df_err))
          if pd.notna(f_ge)
          else np.nan
      )
      denom_g = ms_ge if (pd.notna(p_ge) and p_ge < 0.05) else ms_err
      denom_df = df_ge if (pd.notna(p_ge) and p_ge < 0.05) else df_err
    else:
      df_err = df_ge
      ss_err = ss_ge
      ms_err = ms_ge if ms_ge > 0 else var_e_plot
      err_label = "G×E (Unreplicated Error)"
      f_ge, p_ge = np.nan, np.nan
      denom_g, denom_df = ms_err, df_err

    f_g = (ms_g / denom_g) if denom_g > 0 else np.nan
    p_g = (
        float(1 - f_dist.cdf(f_g, df_g, denom_df))
        if pd.notna(f_g)
        else np.nan
    )
    f_e = (ms_e / denom_g) if denom_g > 0 else np.nan
    p_e = (
        float(1 - f_dist.cdf(f_e, df_e, denom_df))
        if pd.notna(f_e)
        else np.nan
    )

    rows = [
        {
            "Source": "Environments (E)",
            "DF": df_e,
            "SS": round(ss_e, 3),
            "MS": round(ms_e, 3),
            "F_value": round(f_e, 3) if pd.notna(f_e) else np.nan,
            "p_value": round(p_e, 4) if pd.notna(p_e) else np.nan,
            "Sig": sig_stars(p_e),
        },
        {
            "Source": "Genotypes (G)",
            "DF": df_g,
            "SS": round(ss_g, 3),
            "MS": round(ms_g, 3),
            "F_value": round(f_g, 3) if pd.notna(f_g) else np.nan,
            "p_value": round(p_g, 4) if pd.notna(p_g) else np.nan,
            "Sig": sig_stars(p_g),
        },
        {
            "Source": "G×E Interaction",
            "DF": df_ge,
            "SS": round(ss_ge, 3),
            "MS": round(ms_ge, 3),
            "F_value": round(f_ge, 3) if pd.notna(f_ge) else np.nan,
            "p_value": round(p_ge, 4) if pd.notna(p_ge) else np.nan,
            "Sig": sig_stars(p_ge),
        },
        {
            "Source": err_label,
            "DF": df_err,
            "SS": round(ss_err, 3),
            "MS": round(ms_err, 3),
            "F_value": np.nan,
            "p_value": np.nan,
            "Sig": "—",
        },
        {
            "Source": "Total",
            "DF": max(1, N - 1),
            "SS": round(ss_tot, 3),
            "MS": np.nan,
            "F_value": np.nan,
            "p_value": np.nan,
            "Sig": "—",
        },
    ]
    eff_r = max(1, n_reps * n_e)
  else:
    df_err = N - n_g
    ss_err = max(0.0, ss_tot - ss_g)
    ms_err = (ss_err / df_err) if df_err > 0 else var_e_plot
    f_g = (ms_g / ms_err) if (df_err > 0 and ms_err > 0) else np.nan
    p_g = (
        float(1 - f_dist.cdf(f_g, df_g, df_err))
        if pd.notna(f_g) and df_err > 0
        else np.nan
    )
    rows = [
        {
            "Source": "Genotypes (G)",
            "DF": df_g,
            "SS": round(ss_g, 3),
            "MS": round(ms_g, 3),
            "F_value": round(f_g, 3) if pd.notna(f_g) else np.nan,
            "p_value": round(p_g, 4) if pd.notna(p_g) else np.nan,
            "Sig": sig_stars(p_g),
        },
        {
            "Source": "Residual / Plot Error",
            "DF": max(0, df_err),
            "SS": round(ss_err, 3),
            "MS": round(ms_err, 3),
            "F_value": np.nan,
            "p_value": np.nan,
            "Sig": "—",
        },
        {
            "Source": "Total",
            "DF": max(1, N - 1),
            "SS": round(ss_tot, 3),
            "MS": np.nan,
            "F_value": np.nan,
            "p_value": np.nan,
            "Sig": "—",
        },
    ]
    eff_r = max(1, n_reps)

  sem = np.sqrt(ms_err / eff_r) if ms_err > 0 else np.nan
  sed = np.sqrt(2 * ms_err / eff_r) if ms_err > 0 else np.nan
  t05 = float(t_dist.ppf(0.975, df_err)) if df_err > 0 else np.nan
  t01 = float(t_dist.ppf(0.995, df_err)) if df_err > 0 else np.nan
  lsd_5 = sed * t05 if pd.notna(sed) and pd.notna(t05) else np.nan
  lsd_1 = sed * t01 if pd.notna(sed) and pd.notna(t01) else np.nan

  return pd.DataFrame(rows), {
      "SEm": sem,
      "SEd": sed,
      "CD_5%": lsd_5,
      "CD_1%": lsd_1,
      "DF_Error": df_err,
  }


# ==========================================
# SAMPLE EXCEL TEMPLATE (MULTI-SHEET)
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
    df.reset_index(drop=True, inplace=True)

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
        if any(k in c.lower() for k in ["yield", "dff", "flower", "grain"])
    ] or [available_traits[0]]
    trait_cols = st.sidebar.multiselect(
        "Target Trait(s):", available_traits, default=default_traits
    )
    if not trait_cols:
      st.warning("⚠️ Select at least one trait to analyze.")
      st.stop()

    primary_trait = st.sidebar.selectbox("🎯 Primary Focus Trait:", trait_cols)

    for t in available_traits:
      df[t] = pd.to_numeric(df[t], errors="coerce")
    for m in marker_cols:
      df[m] = pd.to_numeric(df[m], errors="coerce")

    total_uploaded_rows = len(df)
    raw_clean_df = df.dropna(subset=[primary_trait]).copy()
    raw_clean_df = raw_clean_df[
        raw_clean_df[genotype_col] != "CHECK_OR_UNKNOWN"
    ]
    skipped_rows = total_uploaded_rows - len(raw_clean_df)
    if skipped_rows > 0:
      st.sidebar.warning(
          f"⚠️ {skipped_rows} row(s) skipped (blank/non-numeric `{primary_trait}` or missing entry ID)."
      )

    if raw_clean_df.empty:
      st.error(f"❌ No valid numeric rows found for `{primary_trait}`.")
      st.stop()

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

    st.sidebar.header("📏 Location Filter & Transformation")
    all_locs = sorted(raw_clean_df[env_col].unique().tolist(), key=str)
    loc_scope = st.sidebar.radio(
        "Locations Included in Analysis:",
        ["All Locations", "Single Location", "Selected Multi-Locations"],
    )
    if loc_scope == "Single Location":
      chosen_locs = [st.sidebar.selectbox("Choose Location:", all_locs)]
    elif loc_scope == "Selected Multi-Locations":
      chosen_locs = st.sidebar.multiselect(
          "Choose Locations to Include:", all_locs, default=all_locs
      )
      if not chosen_locs:
        st.warning("Select at least one location.")
        st.stop()
    else:
      chosen_locs = all_locs

    raw_clean_df = raw_clean_df[raw_clean_df[env_col].isin(chosen_locs)].copy()

    norm_mode = st.sidebar.radio(
        "Normalization / Transformation Method:",
        [
            "Raw Data (Original)",
            "Log10 Transformation (Lowers CV%)",
            "Square Root Transformation (Lowers CV%)",
            "% of Location Mean",
            "Z-Score per Location",
        ],
    )

    if norm_mode != "Raw Data (Original)":
      locs_to_normalize = st.sidebar.multiselect(
          "Select Location(s) to Transform (Unselected stay Raw):",
          chosen_locs,
          default=chosen_locs,
      )
    else:
      locs_to_normalize = []

    clean_df = raw_clean_df.copy()
    if norm_mode != "Raw Data (Original)" and locs_to_normalize:
      norm_mask = clean_df[env_col].isin(locs_to_normalize)
      for t in available_traits:
        sub = clean_df.loc[norm_mask]
        if norm_mode == "Log10 Transformation (Lowers CV%)":
          min_v = sub[t].min()
          shift = (abs(min_v) + 1.0) if pd.notna(min_v) and min_v <= 0 else 1.0
          clean_df.loc[norm_mask, t] = np.log10(sub[t] + shift)
        elif norm_mode == "Square Root Transformation (Lowers CV%)":
          min_v = sub[t].min()
          shift = abs(min_v) if pd.notna(min_v) and min_v < 0 else 0.0
          clean_df.loc[norm_mask, t] = np.sqrt(sub[t] + shift)
        elif norm_mode == "Z-Score per Location":
          gm = sub.groupby(env_col)[t].transform("mean")
          gs = sub.groupby(env_col)[t].transform("std").replace(0, 1).fillna(1)
          clean_df.loc[norm_mask, t] = (sub[t] - gm) / gs
        elif norm_mode == "% of Location Mean":
          gm = sub.groupby(env_col)[t].transform("mean")
          gm = gm.where(gm.abs() > 1e-9, 1.0)
          clean_df.loc[norm_mask, t] = (sub[t] / gm) * 100.0

    is_mixed_scale = (
        norm_mode != "Raw Data (Original)"
        and 0 < len(locs_to_normalize) < len(chosen_locs)
    )
    if is_mixed_scale:
      st.warning(
          f"⚠️ **Scale-Mismatch Guardrail:** Combining **{len(locs_to_normalize)} "
          f"transformed location(s)** (`{norm_mode}`) with **{len(chosen_locs) - len(locs_to_normalize)} "
          f"Raw location(s)**. Transform **all** selected locations together or keep **all** Raw for valid GGE/GCA."
      )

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

    # ====================================================
    # FULL MULTI-LOCATION HERITABILITY (H²) WITH SINGLE-LOC GUARDRAIL
    # ====================================================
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

    chk_error_vars = []
    if selected_checks:
      chk_sub = clean_df[clean_df[genotype_col].isin(selected_checks)]
      for (loc_k, chk_k), cg in chk_sub.groupby([env_col, genotype_col]):
        if len(cg) >= 2:
          chk_error_vars.append(float(cg[primary_trait].var(ddof=1)))

    h2_estimable = True
    if chk_error_vars and n_reps_used == 1:
      var_e_plot = float(np.mean(chk_error_vars))
      error_source = "Replicated Checks (1-Rep Augmented)"
    else:
      rep_vars = []
      for (loc_k, ent_k), eg in clean_df.groupby([env_col, genotype_col]):
        if len(eg) >= 2:
          rep_vars.append(float(eg[primary_trait].var(ddof=1)))
      if rep_vars:
        var_e_plot = float(np.mean(rep_vars))
        error_source = "Within-Location Replications"
      elif n_envs >= 2:
        var_e_plot = float((entry_stats["SD"] ** 2).mean())
        error_source = "Between-Env SD (Unreplicated Fallback)"
      else:
        var_e_plot = 0.0
        h2_estimable = False
        error_source = "N/A (Single-Loc, 1-Rep, No Checks)"

    if n_envs >= 2:
      ge_piv = clean_df.pivot_table(
          index=genotype_col,
          columns=env_col,
          values=primary_trait,
          aggfunc="mean",
      )
      if ge_piv.shape[0] >= 2 and ge_piv.shape[1] >= 2:
        mat_ge = ge_piv.fillna(ge_piv.mean())
        g_m_ge = mat_ge.mean(axis=1)
        e_m_ge = mat_ge.mean(axis=0)
        grand_ge = float(mat_ge.values.mean())
        gxe_res = mat_ge.sub(g_m_ge, axis=0).sub(e_m_ge, axis=1) + grand_ge
        ms_ge = float((gxe_res.values ** 2).sum()) / max(
            1, (mat_ge.shape[0] - 1) * (mat_ge.shape[1] - 1)
        )
        var_ge = max(0.0, ms_ge - (var_e_plot / max(1, n_reps_used)))
        var_p_entry = float(g_m_ge.var(ddof=1))
        var_g = max(
            0.0,
            var_p_entry
            - (var_ge / n_envs)
            - (var_e_plot / max(1, n_reps_used * n_envs)),
        )
      else:
        var_ge = 0.0
        var_p_entry = (
            float(entry_stats["Mean"].var()) if len(entry_stats) > 1 else 0.0
        )
        var_g = max(
            0.0, var_p_entry - (var_e_plot / max(1, n_reps_used * n_envs))
        )
    else:
      var_ge = 0.0
      var_p_entry = (
          float(entry_stats["Mean"].var()) if len(entry_stats) > 1 else 0.0
      )
      var_g = (
          max(0.0, var_p_entry - (var_e_plot / max(1, n_reps_used)))
          if h2_estimable
          else np.nan
      )

    var_p = (
        var_g
        + (var_ge / n_envs)
        + (var_e_plot / max(1, n_reps_used * n_envs))
        if h2_estimable
        else np.nan
    )
    h2_broad = (
        (var_g / var_p) if h2_estimable and pd.notna(var_p) and var_p > 0 else np.nan
    )
    gcv_pct = (
        (np.sqrt(var_g) / abs(grand_mean) * 100)
        if h2_estimable and pd.notna(var_g) and abs(grand_mean) > 1e-6
        else np.nan
    )
    pcv_pct = (
        (np.sqrt(var_p) / abs(grand_mean) * 100)
        if h2_estimable and pd.notna(var_p) and abs(grand_mean) > 1e-6
        else np.nan
    )
    ga_val = (
        2.06 * np.sqrt(var_p) * h2_broad
        if h2_estimable and pd.notna(h2_broad)
        else np.nan
    )
    gam_pct = (
        (ga_val / abs(grand_mean) * 100)
        if pd.notna(ga_val) and abs(grand_mean) > 1e-6
        else np.nan
    )
    h2_shrink = h2_broad if pd.notna(h2_broad) else 1.0
    entry_stats["BLUP"] = grand_mean + h2_shrink * (
        entry_stats["Mean"] - grand_mean
    )

    anova_df, lsd_info = compute_pooled_anova(
        clean_df, genotype_col, env_col, primary_trait, var_e_plot, n_reps_used
    )

    best_check_val = grand_mean
    best_check_name = "Grand Mean"
    if selected_checks:
      chk_df = entry_stats[entry_stats[genotype_col].isin(selected_checks)]
      if not chk_df.empty:
        best_check_val = float(chk_df["Mean"].max())
        best_check_name = str(chk_df.loc[chk_df["Mean"].idxmax(), genotype_col])

    sheet_label = f" | Sheet: **{selected_sheet}**" if selected_sheet else ""
    short_norm = (
        norm_mode.replace(" (Lowers CV%)", "")
        if norm_mode != "Raw Data (Original)"
        else "Raw"
    )
    norm_summary = (
        f"{short_norm} ({len(locs_to_normalize)}/{len(chosen_locs)} loc)"
        if norm_mode != "Raw Data (Original)" and locs_to_normalize
        else "Raw Data"
    )
    if has_genotypic_data:
      st.success(
          f"🧬 **GENOMIC + PHENOTYPIC MODE**{sheet_label} | Markers:"
          f" **{len(marker_cols)}** | Locations: **{len(chosen_locs)}** |"
          f" Error Source: **{error_source}** | Active: **{norm_summary}**"
      )
    else:
      st.info(
          f"📊 **PHENOTYPIC-ONLY MODE**{sheet_label} | Locations:"
          f" **{len(chosen_locs)}** | Error Source: **{error_source}** |"
          f" Active: **{norm_summary}**"
      )

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Observations", len(clean_df))
    m2.metric("Entries", clean_df[genotype_col].nunique())
    m3.metric("Environments", n_envs)
    m4.metric("Replications (r)", n_reps_used)
    m5.metric("Full G×E H²", f"{h2_broad:.3f}" if pd.notna(h2_broad) else "N/A")
    m6.metric("GAM% (i=5%)", f"{gam_pct:.1f}%" if pd.notna(gam_pct) else "N/A")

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
        "📊 ANOVA, LSD, CV% & H²",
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
    # TAB 1: POOLED ANOVA, LSD/CD, LOCATION CV% & FULL H²
    # ====================================================
    with tab1:
      st.subheader(
          f"📊 Pooled ANOVA, LSD/CD (5% & 1%), Location CV% & Full G×E"
          f" Heritability (H²): {primary_trait}"
      )
      gp1, gp2, gp3, gp4, gp5, gp6 = st.columns(6)
      gp1.metric("σ²G (Genotypic)", f"{var_g:.4f}" if pd.notna(var_g) else "N/A")
      gp2.metric("σ²GE (G×E)", f"{var_ge:.4f}")
      gp3.metric("σ²E (Plot Error)", f"{var_e_plot:.4f}")
      gp4.metric("GCV (%)", f"{gcv_pct:.2f}%" if pd.notna(gcv_pct) else "N/A")
      gp5.metric("PCV (%)", f"{pcv_pct:.2f}%" if pd.notna(pcv_pct) else "N/A")
      gp6.metric("Entry-Mean H²", f"{h2_broad:.3f}" if pd.notna(h2_broad) else "N/A")

      st.markdown("#### 📋 Pooled ANOVA Table & Critical Difference (LSD/CD)")
      ls1, ls2, ls3, ls4 = st.columns(4)
      ls1.metric("SE(m)", f"{lsd_info['SEm']:.3f}" if pd.notna(lsd_info["SEm"]) else "N/A")
      ls2.metric("SE(d)", f"{lsd_info['SEd']:.3f}" if pd.notna(lsd_info["SEd"]) else "N/A")
      ls3.metric("LSD / CD (5%)", f"{lsd_info['CD_5%']:.3f}" if pd.notna(lsd_info["CD_5%"]) else "N/A")
      ls4.metric("LSD / CD (1%)", f"{lsd_info['CD_1%']:.3f}" if pd.notna(lsd_info["CD_1%"]) else "N/A")
      st.dataframe(anova_df, use_container_width=True)

      st.markdown("#### 📍 Individual Location Normality, CV% & Check-Based CV%")
      loc_rows = []
      for loc, g in clean_df.groupby(env_col):
        vals = g[primary_trait].dropna().values
        raw_vals = (
            raw_clean_df.loc[raw_clean_df[env_col] == loc, primary_trait]
            .dropna()
            .values
        )
        if len(vals) >= 3:
          mean_v = float(np.mean(vals))
          sd_v = float(np.std(vals, ddof=1))
          raw_mean_v = float(np.mean(raw_vals)) if len(raw_vals) > 0 else np.nan
          raw_sd_v = (
              float(np.std(raw_vals, ddof=1)) if len(raw_vals) > 1 else np.nan
          )
          raw_cv_pct = (
              (raw_sd_v / abs(raw_mean_v) * 100.0)
              if pd.notna(raw_mean_v) and abs(raw_mean_v) > 1e-6
              else np.nan
          )
          is_norm_loc = (
              norm_mode != "Raw Data (Original)" and loc in locs_to_normalize
          )
          data_status = short_norm if is_norm_loc else "Raw (Fixed)"
          cv_pct = (sd_v / abs(mean_v) * 100.0) if abs(mean_v) > 1e-6 else np.nan

          chk_loc_vars = []
          if selected_checks:
            c_loc = g[g[genotype_col].isin(selected_checks)]
            for _, cg in c_loc.groupby(genotype_col):
              if len(cg) >= 2:
                chk_loc_vars.append(float(cg[primary_trait].var(ddof=1)))
          check_cv_pct = (
              np.sqrt(np.mean(chk_loc_vars)) / abs(mean_v) * 100.0
              if chk_loc_vars and abs(mean_v) > 1e-6
              else np.nan
          )

          w_stat, p_val = shapiro(vals[:5000])
          es_l = g.groupby(genotype_col)[primary_trait].agg(["mean", "std"])
          vp_l = float(es_l["mean"].var()) if len(es_l) > 1 else 0.0
          ve_l = (
              float(np.mean(chk_loc_vars))
              if chk_loc_vars
              else float((es_l["std"].fillna(0) ** 2).mean())
          )
          r_l = max(1, g[rep_col].nunique())
          vg_l = max(0.0, vp_l - ve_l / r_l)
          h2_l = (
              (vg_l / (vg_l + ve_l / r_l)) if (vg_l + ve_l / r_l) > 0 else np.nan
          )
          eval_cv = check_cv_pct if pd.notna(check_cv_pct) else cv_pct
          if pd.isna(eval_cv):
            quality = "N/A (Z-Score μ≈0)"
          elif eval_cv < 10:
            quality = "Excellent (<10%)"
          elif eval_cv <= 20:
            quality = "Good (10–20%)"
          else:
            quality = "High Error (>20%)"
          loc_rows.append({
              "Location": loc,
              "Data_Status": data_status,
              "N": len(vals),
              "Reps": r_l,
              "Raw_Mean": round(raw_mean_v, 2),
              "Active_Mean": round(mean_v, 3),
              "Raw_CV%": round(raw_cv_pct, 2) if pd.notna(raw_cv_pct) else np.nan,
              "Active_CV%": round(cv_pct, 2) if pd.notna(cv_pct) else np.nan,
              "Check_CV%": (
                  round(check_cv_pct, 2) if pd.notna(check_cv_pct) else np.nan
              ),
              "H2_Loc": round(h2_l, 3) if pd.notna(h2_l) else np.nan,
              "Quality": quality,
              "Shapiro_W": round(w_stat, 4),
              "p_value": round(p_val, 4),
              "Normality": "Normal (p>0.05)" if p_val > 0.05 else "Non-Normal",
              "Skewness": round(float(skew(vals)), 3),
              "Kurtosis": round(float(kurtosis(vals)), 3),
          })
      loc_cv_df = pd.DataFrame(loc_rows)
      st.dataframe(loc_cv_df, use_container_width=True)

      cv1, cv2 = st.columns(2)
      with cv1:
        if not loc_cv_df.empty and loc_cv_df["Active_CV%"].notna().any():
          max_cv = float(loc_cv_df["Active_CV%"].max())
          fig_cv_only = px.bar(
              loc_cv_df.dropna(subset=["Active_CV%"]),
              x="Location",
              y="Active_CV%",
              color="Quality",
              color_discrete_map={
                  "Excellent (<10%)": "#2e7d32",
                  "Good (10–20%)": "#f9a825",
                  "High Error (>20%)": "#c62828",
                  "N/A (Z-Score μ≈0)": "#64748b",
              },
              text_auto=".2f",
          )
          fig_cv_only.update_traces(textposition="outside", cliponaxis=False)
          fig_cv_only.add_hline(
              y=10,
              line_dash="dash",
              line_color="#2e7d32",
              annotation_text="10% Excellent",
              annotation_position="top left",
          )
          fig_cv_only.add_hline(
              y=20,
              line_dash="dash",
              line_color="#c62828",
              annotation_text="20% Limit",
              annotation_position="top left",
          )
          apply_pro_style(
              fig_cv_only,
              title=f"Individual Location CV% — {norm_summary}",
              height=500,
              legend_bottom=True,
          )
          fig_cv_only.update_layout(yaxis=dict(range=[0, max(25, max_cv * 1.28)]))
          st.plotly_chart(
              fig_cv_only, use_container_width=True, config=HD_PLOT_CONFIG
          )
        else:
          st.info(
              "CV% is undefined for Z-Score normalized locations because mean = 0."
          )

      with cv2:
        if not loc_cv_df.empty:
          fig_cv_h2 = go.Figure()
          if loc_cv_df["Active_CV%"].notna().any():
            max_cv = float(loc_cv_df["Active_CV%"].max())
            fig_cv_h2.add_trace(
                go.Bar(
                    x=loc_cv_df["Location"],
                    y=loc_cv_df["Active_CV%"],
                    name="Active CV (%)",
                    marker_color="#1565c0",
                    text=loc_cv_df["Active_CV%"].round(2),
                    textposition="outside",
                )
            )
          else:
            max_cv = 20.0
          fig_cv_h2.add_trace(
              go.Scatter(
                  x=loc_cv_df["Location"],
                  y=loc_cv_df["H2_Loc"],
                  name="Heritability (H²)",
                  yaxis="y2",
                  mode="lines+markers+text",
                  line=dict(color="#2e7d32", width=3.2),
                  marker=dict(size=11, color="#2e7d32"),
                  text=loc_cv_df["H2_Loc"].round(2),
                  textposition="top center",
              )
          )
          apply_pro_style(
              fig_cv_h2,
              title=f"CV% vs. Heritability (H²) — {norm_summary}",
              height=500,
              right_margin=75,
              legend_bottom=True,
          )
          fig_cv_h2.update_layout(
              yaxis=dict(title="CV (%)", range=[0, max(25, max_cv * 1.32)]),
              yaxis2=dict(
                  title="Heritability (H²)",
                  overlaying="y",
                  side="right",
                  range=[0, 1.25],
              ),
          )
          st.plotly_chart(
              fig_cv_h2, use_container_width=True, config=HD_PLOT_CONFIG
          )

      c3, c4 = st.columns(2)
      with c3:
        dist_view = st.radio(
            "Distribution Plot Type:",
            [
                "Box Plot",
                "Violin Plot",
                "Histogram + Box",
                "ECDF Cumulative",
                "Normal Q-Q Plot",
            ],
            horizontal=True,
        )
        if dist_view == "Box Plot":
          fig_d = px.box(
              clean_df,
              x=env_col,
              y=primary_trait,
              color=env_col,
              color_discrete_sequence=ENV_PALETTE,
              points="outliers",
          )
          apply_pro_style(
              fig_d,
              title=f"Box Plot by Location — {norm_summary}",
              height=490,
              legend_bottom=True,
          )
        elif dist_view == "Violin Plot":
          fig_d = px.violin(
              clean_df,
              x=env_col,
              y=primary_trait,
              color=env_col,
              color_discrete_sequence=ENV_PALETTE,
              box=True,
              points="outliers",
          )
          apply_pro_style(
              fig_d,
              title=f"Violin Plot by Location — {norm_summary}",
              height=490,
              legend_bottom=True,
          )
        elif dist_view == "Histogram + Box":
          fig_d = px.histogram(
              clean_df,
              x=primary_trait,
              marginal="box",
              nbins=25,
              color_discrete_sequence=["#00897b"],
          )
          apply_pro_style(
              fig_d, title=f"Histogram & Boxplot — {norm_summary}", height=490
          )
        elif dist_view == "ECDF Cumulative":
          fig_d = px.ecdf(
              clean_df,
              x=primary_trait,
              color=env_col,
              color_discrete_sequence=ENV_PALETTE,
          )
          apply_pro_style(
              fig_d,
              title=f"ECDF Cumulative Distribution — {norm_summary}",
              height=490,
              legend_bottom=True,
          )
        else:
          vals_all = clean_df[primary_trait].dropna().values
          if len(vals_all) >= 3 and np.std(vals_all) > 0:
            (osm, osr), (slope, intercept, r_qq) = probplot(
                vals_all, dist="norm"
            )
            fig_d = go.Figure()
            fig_d.add_trace(
                go.Scatter(
                    x=osm,
                    y=osr,
                    mode="markers",
                    name="Observed",
                    marker=dict(color="#1565c0", size=6),
                )
            )
            fig_d.add_trace(
                go.Scatter(
                    x=osm,
                    y=slope * osm + intercept,
                    mode="lines",
                    name="Normal Line",
                    line=dict(color="#d32f2f", width=2.5, dash="dash"),
                )
            )
            apply_pro_style(
                fig_d,
                title=f"Normal Q-Q Plot ({norm_summary}) — R = {r_qq:.3f}",
                height=490,
                legend_bottom=True,
            )
            fig_d.update_layout(
                xaxis_title="Theoretical Quantiles",
                yaxis_title=f"Ordered {primary_trait}",
            )
          else:
            fig_d = go.Figure()
            apply_pro_style(
                fig_d, title="Insufficient variance for Q-Q Plot", height=490
            )
        st.plotly_chart(fig_d, use_container_width=True, config=HD_PLOT_CONFIG)

      with c4:
        if len(trait_cols) >= 2:
          corr_mat = clean_df[trait_cols].corr()
          fig_corr = px.imshow(
              corr_mat,
              text_auto=".2f",
              color_continuous_scale="RdBu_r",
              zmin=-1,
              zmax=1,
          )
          apply_pro_style(
              fig_corr,
              title="Trait Correlation Matrix Heatmap (Pearson r)",
              height=490,
              left_margin=100,
              bottom_margin=100,
          )
          st.plotly_chart(
              fig_corr, use_container_width=True, config=HD_PLOT_CONFIG
          )
        else:
          st.info("Select ≥ 2 traits in the sidebar to view Trait Correlations.")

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
      gen_gain = h2_broad * sel_diff if pd.notna(h2_broad) else np.nan

      k1, k2, k3, k4 = st.columns(4)
      k1.metric("Full G×E H²", f"{h2_broad:.3f}" if pd.notna(h2_broad) else "N/A")
      k2.metric("Grand Mean", f"{grand_mean:.3f}")
      k3.metric(f"Selection Diff. (Top {sel_frac}%)", f"{sel_diff:.3f}")
      k4.metric("Expected Genetic Gain (ΔG)", f"{gen_gain:.3f}" if pd.notna(gen_gain) else "N/A")

      top_sub = entry_stats.sort_values("Mean", ascending=False).head(top_n_chk)
      t2_view = st.radio(
          "Select Tab 2 Chart View:",
          ["% Adv Grouped Bar", "Top Entries Box Plot", "Top Entries Violin Plot"],
          horizontal=True,
      )
      if t2_view == "% Adv Grouped Bar":
        if selected_checks:
          pct_cols = []
          for chk in selected_checks:
            chk_val = float(
                entry_stats.loc[entry_stats[genotype_col] == chk, "Mean"].values[0]
            )
            col_name = f"% Adv vs {chk}"
            entry_stats[col_name] = (
                ((entry_stats["Mean"] - chk_val) / abs(chk_val) * 100)
                if abs(chk_val) > 1e-6
                else 0.0
            )
            pct_cols.append(col_name)
          top_sub = entry_stats.sort_values("Mean", ascending=False).head(
              top_n_chk
          )
          melted_chk = top_sub.melt(
              id_vars=[genotype_col],
              value_vars=pct_cols,
              var_name="Check Comparison",
              value_name="% Advantage",
          )
          fig_mc = px.bar(
              melted_chk,
              x=genotype_col,
              y="% Advantage",
              color="Check Comparison",
              color_discrete_sequence=ENV_PALETTE,
              barmode="group",
              text_auto=".1f",
          )
          fig_mc.update_traces(textposition="outside", cliponaxis=False)
          fig_mc.add_hline(y=0, line_dash="dash", line_color="black")
          apply_pro_style(
              fig_mc,
              title=f"Top {top_n_chk} Entries: % Advantage Across {len(selected_checks)} Checks",
              height=560,
              bottom_margin=130,
              legend_bottom=True,
          )
          fig_mc.update_layout(xaxis={"tickangle": -45})
          st.plotly_chart(
              fig_mc, use_container_width=True, config=HD_PLOT_CONFIG
          )
        else:
          st.info("👈 Select 1 to 5 Check Hybrid(s) in the sidebar.")
      elif t2_view == "Top Entries Box Plot":
        sub_raw = clean_df[clean_df[genotype_col].isin(top_sub[genotype_col])]
        fig_tb = px.box(
            sub_raw,
            x=genotype_col,
            y=primary_trait,
            color=genotype_col,
            color_discrete_sequence=ENV_PALETTE,
        )
        apply_pro_style(
            fig_tb,
            title=f"Top {top_n_chk} Entries — Box Plot",
            height=560,
            bottom_margin=130,
        )
        fig_tb.update_layout(xaxis={"tickangle": -45}, showlegend=False)
        st.plotly_chart(fig_tb, use_container_width=True, config=HD_PLOT_CONFIG)
      else:
        sub_raw = clean_df[clean_df[genotype_col].isin(top_sub[genotype_col])]
        fig_tv = px.violin(
            sub_raw,
            x=genotype_col,
            y=primary_trait,
            color=genotype_col,
            color_discrete_sequence=ENV_PALETTE,
            box=True,
        )
        apply_pro_style(
            fig_tv,
            title=f"Top {top_n_chk} Entries — Violin Plot",
            height=560,
            bottom_margin=130,
        )
        fig_tv.update_layout(xaxis={"tickangle": -45}, showlegend=False)
        st.plotly_chart(fig_tv, use_container_width=True, config=HD_PLOT_CONFIG)

      st.dataframe(top_sub, use_container_width=True)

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
          st.plotly_chart(
              render_ranking_chart(
                  waasby_df.head(top_n_wb),
                  x_col="WAASBY",
                  y_col=genotype_col,
                  title=f"Top {top_n_wb} Genotypes by WAASBY ({w_y}/{w_s})",
                  style=global_chart_style,
                  color_col="WAASBY",
                  color_scale="Turbo",
                  ascending=True,
              ),
              use_container_width=True,
              config=HD_PLOT_CONFIG,
          )
        with wc2:
          fig_ws = px.scatter(
              waasby_df,
              x="WAASB_Score",
              y="Mean_Performance",
              hover_name=genotype_col,
              color="WAASBY",
              color_continuous_scale="Turbo",
          )
          fig_ws.update_traces(
              marker=dict(size=10, line=dict(width=1, color="white"))
          )
          fig_ws.add_hline(y=grand_m, line_dash="dash", line_color="black")
          apply_pro_style(
              fig_ws,
              title="WAASB vs. Mean Performance (Top-Left = Ideal)",
              height=540,
          )
          st.plotly_chart(
              fig_ws, use_container_width=True, config=HD_PLOT_CONFIG
          )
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
          st.plotly_chart(
              render_ranking_chart(
                  mgidi_df.head(top_n_mg),
                  x_col="MGIDI",
                  y_col=genotype_col,
                  title=f"Top {top_n_mg} Genotypes by MGIDI (Lower = Better)",
                  style=global_chart_style,
                  color_col="MGIDI",
                  color_scale="Viridis_r",
                  text_fmt=".2f",
                  ascending=False,
              ),
              use_container_width=True,
              config=HD_PLOT_CONFIG,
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
                    line=dict(color=ENV_PALETTE[idx % len(ENV_PALETTE)], width=2.5),
                )
            )
          fig_rad.update_layout(
              polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
              title=dict(
                  text=f"<b>Top {len(top_rad)} MGIDI Ideotype Radar</b>",
                  x=0.02,
                  y=0.96,
              ),
              height=540,
              margin=dict(l=70, r=70, t=90, b=115),
              legend=dict(
                  orientation="h",
                  yanchor="top",
                  y=-0.15,
                  xanchor="center",
                  x=0.5,
              ),
              font=dict(size=12, color="#0f172a"),
          )
          st.plotly_chart(
              fig_rad, use_container_width=True, config=HD_PLOT_CONFIG
          )
        st.dataframe(mgidi_df.head(top_n_mg), use_container_width=True)
      else:
        st.info("Select ≥ 2 traits in the sidebar to compute MGIDI.")

    # ====================================================
    # TAB 5: ENVIRONMENT-ADJUSTED (UNBALANCED-SAFE) GCA / SCA
    # ====================================================
    with tab5:
      st.subheader(
          f"🧬 Environment-Adjusted Parental GCA/SCA (Unbalanced-Safe, vs"
          f" {best_check_name})"
      )
      if lt_valid_df.empty:
        st.warning("⚠️ No valid Line × Tester crosses found.")
      else:
        top_n_gca = st.slider(
            "Select Top N Parents (Tab 5):", 5, 60, 15, step=5, key="slider_t5"
        )
        overall_lt = float(lt_valid_df[primary_trait].mean())
        env_means_lt = lt_valid_df.groupby(env_col)[primary_trait].transform("mean")
        lt_valid_df["_adj_trait"] = lt_valid_df[primary_trait] - env_means_lt + overall_lt

        gca_f = (
            lt_valid_df.groupby(line_col)
            .agg(
                N_Crosses=(tester_col, "nunique"),
                Mean_Yield=(primary_trait, "mean"),
                Env_Adj_Mean=("_adj_trait", "mean"),
            )
            .reset_index()
        )
        gca_f["GCA_Female"] = gca_f["Env_Adj_Mean"] - overall_lt
        gca_f["EBV_Female"] = overall_lt + 2 * gca_f["GCA_Female"]
        gca_f["Pct_Adv"] = (
            (gca_f["Env_Adj_Mean"] - best_check_val) / abs(best_check_val) * 100
            if abs(best_check_val) > 1e-6
            else 0.0
        )
        gca_f["Status"] = np.where(
            gca_f["GCA_Female"] >= 0, "Positive (+)", "Negative (-)"
        )
        gca_f["Bar_Label"] = gca_f.apply(
            lambda r: f"{r['GCA_Female']:+.2f} | n={int(r['N_Crosses'])} | {r['Pct_Adv']:+.1f}%",
            axis=1,
        )

        gca_m = (
            lt_valid_df.groupby(tester_col)
            .agg(
                N_Crosses=(line_col, "nunique"),
                Mean_Yield=(primary_trait, "mean"),
                Env_Adj_Mean=("_adj_trait", "mean"),
            )
            .reset_index()
        )
        gca_m["GCA_Male"] = gca_m["Env_Adj_Mean"] - overall_lt
        gca_m["EBV_Male"] = overall_lt + 2 * gca_m["GCA_Male"]
        gca_m["Pct_Adv"] = (
            (gca_m["Env_Adj_Mean"] - best_check_val) / abs(best_check_val) * 100
            if abs(best_check_val) > 1e-6
            else 0.0
        )
        gca_m["Status"] = np.where(
            gca_m["GCA_Male"] >= 0, "Positive (+)", "Negative (-)"
        )
        gca_m["Bar_Label"] = gca_m.apply(
            lambda r: f"{r['GCA_Male']:+.2f} | n={int(r['N_Crosses'])} | {r['Pct_Adv']:+.1f}%",
            axis=1,
        )

        cross_df = (
            lt_valid_df.groupby([line_col, tester_col, genotype_col])[
                "_adj_trait"
            ]
            .mean()
            .reset_index()
            .rename(columns={"_adj_trait": primary_trait})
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
        cross_df["Pct_Adv"] = (
            (cross_df[primary_trait] - best_check_val)
            / abs(best_check_val)
            * 100
            if abs(best_check_val) > 1e-6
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

        gf_top = gca_f.sort_values("GCA_Female", ascending=False).head(top_n_gca)
        st.plotly_chart(
            render_ranking_chart(
                gf_top,
                x_col="GCA_Female",
                y_col=line_col,
                title=f"Top {top_n_gca} Female Line GCA — Env-Adjusted ({norm_summary})",
                style=global_chart_style,
                color_col="Status",
                color_seq=["#2e7d32", "#c62828"],
                text_col="Bar_Label",
                ascending=True,
                left_margin=195,
                min_height=560,
            ),
            use_container_width=True,
            config=HD_PLOT_CONFIG,
        )
        st.dataframe(gf_top.drop(columns=["Bar_Label"]), use_container_width=True)

        gm_top = gca_m.sort_values("GCA_Male", ascending=False).head(top_n_gca)
        st.plotly_chart(
            render_ranking_chart(
                gm_top,
                x_col="GCA_Male",
                y_col=tester_col,
                title=f"Top {top_n_gca} Male Tester GCA — Env-Adjusted ({norm_summary})",
                style=global_chart_style,
                color_col="Status",
                color_seq=["#1565c0", "#ef6c00"],
                text_col="Bar_Label",
                ascending=True,
                left_margin=195,
                min_height=500,
            ),
            use_container_width=True,
            config=HD_PLOT_CONFIG,
        )
        st.dataframe(gm_top.drop(columns=["Bar_Label"]), use_container_width=True)

        sca_piv = cross_df.pivot_table(
            index=line_col,
            columns=tester_col,
            values="SCA_Cross",
            aggfunc="mean",
        ).head(top_n_gca)
        fig_sca = px.imshow(
            sca_piv,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            aspect="auto",
        )
        apply_pro_style(
            fig_sca,
            title=f"SCA Heatmap (Top {top_n_gca} Lines × Testers | {norm_summary})",
            height=max(540, top_n_gca * 32),
            left_margin=185,
            bottom_margin=110,
        )
        st.plotly_chart(fig_sca, use_container_width=True, config=HD_PLOT_CONFIG)

    # ====================================================
    # TAB 6: PREDICTIVE CROSSING PLAN (100% ACTIVE clean_df!)
    # ====================================================
    with tab6:
      st.subheader(
          f"🧪 Predictive Crossing Plan — Estimated F₁ Yield & DFF ({norm_summary})"
      )
      if lt_valid_df.empty:
        st.warning("⚠️ Need valid Line × Tester crosses to predict F₁s.")
      else:
        cp_sel1, cp_sel2, cp_sel3 = st.columns(3)
        yield_guess = next(
            (
                i
                for i, c in enumerate(available_traits)
                if any(k in c.lower() for k in ["yield", "grain", "kg"])
            ),
            0,
        )
        dff_guess = next(
            (
                i
                for i, c in enumerate(available_traits)
                if any(k in c.lower() for k in ["dff", "flower", "day"])
            ),
            min(1, len(available_traits) - 1),
        )
        with cp_sel1:
          cp_yield_col = st.selectbox(
              "Select Yield Trait for Prediction:",
              available_traits,
              index=yield_guess,
              key="cp_yield_sel",
          )
        with cp_sel2:
          cp_dff_col = st.selectbox(
              "Select DFF Trait for Prediction:",
              ["None"] + available_traits,
              index=(dff_guess + 1) if len(available_traits) > 1 else 0,
              key="cp_dff_sel",
          )
        with cp_sel3:
          top_n_cp = st.slider(
              "Select Top N Crosses:", 5, 60, 20, step=5, key="slider_t6_cp"
          )

        mu_y = float(lt_valid_df[cp_yield_col].mean())
        env_m_y = lt_valid_df.groupby(env_col)[cp_yield_col].transform("mean")
        lt_adj_y = lt_valid_df[cp_yield_col] - env_m_y + mu_y
        gca_l_y = lt_adj_y.groupby(lt_valid_df[line_col]).mean() - mu_y
        gca_t_y = lt_adj_y.groupby(lt_valid_df[tester_col]).mean() - mu_y

        has_dff = cp_dff_col != "None"
        if has_dff:
          mu_d = float(lt_valid_df[cp_dff_col].mean())
          env_m_d = lt_valid_df.groupby(env_col)[cp_dff_col].transform("mean")
          lt_adj_d = lt_valid_df[cp_dff_col] - env_m_d + mu_d
          gca_l_d = lt_adj_d.groupby(lt_valid_df[line_col]).mean() - mu_d
          gca_t_d = lt_adj_d.groupby(lt_valid_df[tester_col]).mean() - mu_d

        chk_y_val = mu_y
        if selected_checks:
          chk_y_df = clean_df.loc[clean_df[genotype_col].isin(selected_checks)]
          if not chk_y_df.empty and chk_y_df[cp_yield_col].notna().any():
            chk_y_val = float(
                chk_y_df.groupby(genotype_col)[cp_yield_col].mean().max()
            )

        existing_pairs = set(
            zip(lt_valid_df[line_col], lt_valid_df[tester_col])
        )
        plan_rows = []
        for l_name in gca_l_y.index:
          for t_name in gca_t_y.index:
            if pd.isna(gca_l_y[l_name]) or pd.isna(gca_t_y[t_name]):
              continue
            pred_y = mu_y + float(gca_l_y[l_name]) + float(gca_t_y[t_name])
            pct_adv = (
                (pred_y - chk_y_val) / abs(chk_y_val) * 100
                if abs(chk_y_val) > 1e-6
                else 0.0
            )
            row = {
                "Proposed_Cross": f"{l_name} × {t_name}",
                "Female_Line": l_name,
                "Male_Tester": t_name,
                "Status": (
                    "Tested"
                    if (l_name, t_name) in existing_pairs
                    else "New (Untested)"
                ),
                f"Predicted_{cp_yield_col}": round(pred_y, 3),
                f"%_Adv_vs_{best_check_name}": round(pct_adv, 2),
            }
            if (
                has_dff
                and not pd.isna(gca_l_d.get(l_name))
                and not pd.isna(gca_t_d.get(t_name))
            ):
              pred_d = mu_d + float(gca_l_d[l_name]) + float(gca_t_d[t_name])
              row[f"Predicted_{cp_dff_col}"] = round(pred_d, 2)
            plan_rows.append(row)

        plan_df = pd.DataFrame(plan_rows).sort_values(
            f"Predicted_{cp_yield_col}", ascending=False
        )
        filter_new = st.checkbox("Show ONLY New (Untested) Crosses", value=False)
        show_plan = (
            plan_df[plan_df["Status"] == "New (Untested)"]
            if filter_new
            else plan_df
        ).head(top_n_cp)

        pc1, pc2 = st.columns([1.25, 1])
        with pc1:
          st.plotly_chart(
              render_ranking_chart(
                  show_plan,
                  x_col=f"Predicted_{cp_yield_col}",
                  y_col="Proposed_Cross",
                  title=f"Top {top_n_cp} Predicted F₁ Crosses — {cp_yield_col}",
                  style=global_chart_style,
                  color_col="Status",
                  color_seq=["#2e7d32", "#1565c0"],
                  ascending=True,
                  left_margin=205,
                  min_height=540,
              ),
              use_container_width=True,
              config=HD_PLOT_CONFIG,
          )
        with pc2:
          if has_dff and f"Predicted_{cp_dff_col}" in show_plan.columns:
            fig_cp = px.scatter(
                show_plan,
                x=f"Predicted_{cp_dff_col}",
                y=f"Predicted_{cp_yield_col}",
                color="Status",
                hover_name="Proposed_Cross",
                color_discrete_sequence=["#2e7d32", "#1565c0"],
            )
            fig_cp.update_traces(
                marker=dict(size=12, line=dict(width=1, color="white"))
            )
            apply_pro_style(
                fig_cp,
                title=f"Predicted {cp_yield_col} vs. Predicted {cp_dff_col}",
                height=540,
                legend_bottom=True,
            )
            st.plotly_chart(
                fig_cp, use_container_width=True, config=HD_PLOT_CONFIG
            )
        st.dataframe(show_plan, use_container_width=True)

    # ====================================================
    # TAB 7: GENOMIC SELECTION & SINGLE-LOCUS EFFECT
    # ====================================================
    with tab7:
      st.subheader(
          "🔮 Genomic Selection (GEBV), Marker Profile & Single-Locus Δ Effect"
      )
      if has_genotypic_data and len(clean_df) >= 10:
        top_n_gen = st.slider(
            "Select Top N Entries for Marker Heatmap (Tab 7):",
            5,
            60,
            25,
            step=5,
            key="slider_t7_gen",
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
            fig_gebv = px.scatter(
                x=y,
                y=cv_preds,
                trendline="ols",
                labels={"x": "Observed", "y": "CV Predicted GEBV"},
                color_discrete_sequence=["#7b1fa2"],
            )
            apply_pro_style(
                fig_gebv, title="Observed vs. Cross-Validated GEBV", height=490
            )
            st.plotly_chart(
                fig_gebv, use_container_width=True, config=HD_PLOT_CONFIG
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
              )
              fig_eff.add_vline(x=0, line_color="black")
              apply_pro_style(
                  fig_eff,
                  title="Single-Locus Effect (Carriers minus Absent, Δ Score)",
                  height=490,
                  left_margin=140,
                  legend_bottom=True,
              )
              st.plotly_chart(
                  fig_eff, use_container_width=True, config=HD_PLOT_CONFIG
              )
          m_piv = clean_df.groupby(genotype_col)[marker_cols].mean().head(
              top_n_gen
          )
          fig_mp = px.imshow(
              m_piv, color_continuous_scale="YlGnBu", aspect="auto"
          )
          apply_pro_style(
              fig_mp,
              title=f"Marker Dosage Profile (Top {top_n_gen} Entries)",
              height=540,
              left_margin=175,
              bottom_margin=110,
          )
          st.plotly_chart(
              fig_mp, use_container_width=True, config=HD_PLOT_CONFIG
          )
      else:
        st.info(
            "📊 No molecular marker columns (`M_*`, `SNP_*`) detected — upload"
            " genotypic data to unlock GEBV."
        )

    # ====================================================
    # TAB 8: COLOR-CODED GGE, AMMI-1 & REACTION NORMS
    # ====================================================
    with tab8:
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
        g_ctrl1, g_ctrl2 = st.columns([2, 1])
        with g_ctrl1:
          top_n_gge = st.slider(
              "Select Top N Entries (Tab 8):", 5, 60, 20, step=5, key="slider_t8_g"
          )
        with g_ctrl2:
          show_geno_labels = st.checkbox(
              "Show Genotype Text Labels on Biplot",
              value=(top_n_gge <= 20),
              help="Uncheck when displaying 25+ entries so labels never overlap (full names still appear on hover).",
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
            fig_lc = px.imshow(
                mat.corr(),
                text_auto=".2f",
                color_continuous_scale="RdYlGn",
                zmin=-1,
                zmax=1,
            )
            apply_pro_style(
                fig_lc,
                title="Inter-Location Correlation Heatmap (r)",
                height=540,
                left_margin=95,
                bottom_margin=95,
            )
            st.plotly_chart(
                fig_lc, use_container_width=True, config=HD_PLOT_CONFIG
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
                    mode="markers+text" if show_geno_labels else "markers",
                    text=mat.index.astype(str) if show_geno_labels else None,
                    hovertext=mat.index.astype(str),
                    textposition="top center",
                    textfont=dict(size=9),
                    marker=dict(size=9, color="#37474f"),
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
                      textfont=dict(size=12, color=clr),
                      marker=dict(
                          size=14,
                          symbol="diamond",
                          color=clr,
                          line=dict(width=1.2, color="black"),
                      ),
                      name=f"Loc: {en}",
                  )
              )
            apply_pro_style(
                fig_ammi,
                title=f"AMMI-1 Biplot (Top {top_n_gge})",
                height=540,
                legend_bottom=True,
            )
            fig_ammi.update_layout(
                xaxis_title=f"Mean {primary_trait}", yaxis_title="IPCA1 Score"
            )
            st.plotly_chart(
                fig_ammi, use_container_width=True, config=HD_PLOT_CONFIG
            )
        elif gge_view == "5. Reaction Norm Lines (Env × Entry)":
          rn_df = mat.reset_index().melt(
              id_vars=genotype_col,
              var_name="Location",
              value_name=primary_trait,
          )
          fig_rn = px.line(
              rn_df,
              x="Location",
              y=primary_trait,
              color=genotype_col,
              markers=True,
              color_discrete_sequence=ENV_PALETTE,
          )
          apply_pro_style(
              fig_rn,
              title=f"Reaction Norms Across Locations (Top {top_n_gge})",
              height=580,
              right_margin=165,
          )
          st.plotly_chart(
              fig_rn, use_container_width=True, config=HD_PLOT_CONFIG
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
                    line=dict(color="#2e7d32", width=2.8),
                    fill="toself",
                    fillcolor="rgba(46, 125, 50, 0.08)",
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
                        line=dict(color="#607d8b", width=1.4, dash="dash"),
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
                      line=dict(color="#1565c0", width=3),
                      name="AEA Axis",
                  )
              )
              fig_gge.add_trace(
                  go.Scatter(
                      x=[-aea_perp[0] * span, aea_perp[0] * span],
                      y=[-aea_perp[1] * span, aea_perp[1] * span],
                      mode="lines",
                      line=dict(color="#c62828", width=2.4, dash="dash"),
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
                        line=dict(color="#94a3b8", width=1.0, dash="dot"),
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
                      line=dict(color="#90a4ae", width=1.2, dash="dot"),
                      showlegend=False,
                  )
              )

          fig_gge.add_trace(
              go.Scatter(
                  x=g_sc[:, 0],
                  y=g_sc[:, 1],
                  mode="markers+text" if show_geno_labels else "markers",
                  text=centered.index.astype(str) if show_geno_labels else None,
                  hovertext=centered.index.astype(str),
                  textposition="top center",
                  textfont=dict(size=10, color="#0f172a"),
                  marker=dict(
                      size=9, color="#334155", line=dict(width=1.2, color="white")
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
                    textfont=dict(size=13, color=clr),
                    line=dict(color=clr, width=3.2),
                    marker=dict(
                        size=[0, 14],
                        symbol=["circle", "diamond"],
                        color=clr,
                        line=dict(width=1.2, color="black"),
                    ),
                    name=f"Loc: {en}",
                )
            )
          apply_pro_style(
              fig_gge,
              title=f"{gge_view} (Top {top_n_gge}) — PC1 ({ve[0]:.1f}%) vs PC2 ({ve[1]:.1f}%) | Total: {total_ve:.1f}%",
              height=650,
              legend_bottom=True,
          )
          fig_gge.update_layout(
              xaxis_title=f"PC1 ({ve[0]:.1f}%)",
              yaxis_title=f"PC2 ({ve[1]:.1f}%)",
              yaxis=dict(scaleanchor="x", scaleratio=1),
          )
          st.plotly_chart(
              fig_gge, use_container_width=True, config=HD_PLOT_CONFIG
          )
      else:
        st.info("ℹ️ GGE Biplot requires ≥ 2 environments and ≥ 3 genotypes.")

    # ====================================================
    # TAB 9: ELITE CONTRAST & 4-QUADRANT (WITH TABLES)
    # ====================================================
    with tab9:
      st.subheader("🎨 Elite vs. Bottom Contrast & 4-Quadrant Classification")
      top_n_eb = st.slider(
          "Select Top / Bottom N Entries (Tab 9):",
          5,
          60,
          15,
          step=5,
          key="slider_t9_eb",
      )
      e_mean_df = (
          clean_df.groupby(genotype_col)[primary_trait]
          .agg(["mean", "std", "count"])
          .sort_values("mean", ascending=False)
          .reset_index()
      )
      e_mean_df.columns = [genotype_col, primary_trait, "SD", "Count"]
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
                left_margin=175,
            ),
            use_container_width=True,
            config=HD_PLOT_CONFIG,
        )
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
                left_margin=175,
            ),
            use_container_width=True,
            config=HD_PLOT_CONFIG,
        )
        st.dataframe(bot_e, use_container_width=True)

      q_df = (
          clean_df.groupby(genotype_col)[primary_trait]
          .agg(["mean", "std"])
          .reset_index()
      )
      q_df["std"] = q_df["std"].fillna(0)
      med_mean, med_sd = (
          float(q_df["mean"].median()),
          float(q_df["std"].median()),
      )

      def assign_tier(row):
        if row["mean"] >= med_mean and row["std"] <= med_sd:
          return "Tier 1: Elite & Consistent"
        elif row["mean"] < med_mean and row["std"] <= med_sd:
          return "Tier 2: Ultra-Consistent"
        elif row["mean"] >= med_mean and row["std"] > med_sd:
          return "Tier 3: High-Mean Specific Adaptation"
        return "Tier 4: Low Mean / Variable"

      q_df["Tier"] = q_df.apply(assign_tier, axis=1)
      fig_quad = px.scatter(
          q_df,
          x="std",
          y="mean",
          color="Tier",
          hover_name=genotype_col,
          color_discrete_map={
              "Tier 1: Elite & Consistent": "#2e7d32",
              "Tier 2: Ultra-Consistent": "#1565c0",
              "Tier 3: High-Mean Specific Adaptation": "#ef6c00",
              "Tier 4: Low Mean / Variable": "#c62828",
          },
      )
      fig_quad.update_traces(
          marker=dict(size=11, line=dict(width=1, color="white"))
      )
      fig_quad.add_vline(x=med_sd, line_dash="dash", line_color="black")
      fig_quad.add_hline(y=med_mean, line_dash="dash", line_color="black")
      apply_pro_style(
          fig_quad,
          title=f"4-Quadrant Classification — {primary_trait} (Top-Left = Elite)",
          height=560,
          legend_bottom=True,
      )
      st.plotly_chart(
          fig_quad, use_container_width=True, config=HD_PLOT_CONFIG
      )
      st.dataframe(
          q_df.sort_values(["Tier", "mean"], ascending=[True, False]),
          use_container_width=True,
      )

    # ====================================================
    # TAB 10: DIVERSITY & CLUSTER-COLOR-SYNCED DENDROGRAM
    # ====================================================
    with tab10:
      st.subheader("🌳 Diversity Clustering & Cluster-Synced Dendrogram")
      d1, d2 = st.columns(2)
      with d1:
        top_n_dend = st.slider(
            "Select Top N Entries (Tab 10):",
            5,
            60,
            30,
            step=5,
            key="slider_t10_d",
        )
      feat_df = (
          clean_df.groupby(genotype_col)[
              marker_cols if has_genotypic_data else trait_cols
          ]
          .mean()
          .fillna(0)
          .astype(np.float64)
      )
      if len(feat_df) >= 2:
        with d2:
          k = st.slider(
              "Clusters (K):", 2, min(6, len(feat_df)), min(3, len(feat_df))
          )
        coords = PCA(n_components=min(2, feat_df.shape[1])).fit_transform(
            feat_df.values
        )
        cl = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(
            feat_df.values
        )
        cl_df = pd.DataFrame({
            genotype_col: feat_df.index.astype(str),
            "PC1": coords[:, 0],
            "PC2": coords[:, 1] if coords.shape[1] > 1 else 0,
            "Cluster": [f"Cluster_{c+1}" for c in cl],
        })
        fig_pca = px.scatter(
            cl_df,
            x="PC1",
            y="PC2",
            color="Cluster",
            color_discrete_sequence=ENV_PALETTE,
            hover_name=genotype_col,
        )
        fig_pca.update_traces(
            marker=dict(size=12, line=dict(width=1, color="white"))
        )
        apply_pro_style(
            fig_pca,
            title=f"2D PCA Diversity Clusters (K = {k})",
            height=520,
            legend_bottom=True,
        )
        st.plotly_chart(
            fig_pca, use_container_width=True, config=HD_PLOT_CONFIG
        )

        dend = feat_df.head(top_n_dend)
        Z = linkage(dend.values, method="ward")
        dist_list = sorted(Z[:, 2], reverse=True)
        ct = (
            float((dist_list[k - 2] + dist_list[k - 1]) / 2.0)
            if len(dist_list) >= k and k >= 2
            else 0.7 * float(max(Z[:, 2]))
        )
        fig_d = ff.create_dendrogram(
            dend.values,
            labels=dend.index.astype(str).tolist(),
            linkagefun=lambda x: Z,
            color_threshold=ct,
            colorscale=ENV_PALETTE[: max(k + 1, 4)],
        )
        apply_pro_style(
            fig_d,
            title=f"Hierarchical Dendrogram (Top {top_n_dend} | Colored for K={k} Clusters)",
            height=560,
            bottom_margin=140,
        )
        fig_d.update_layout(xaxis=dict(tickangle=-45))
        st.plotly_chart(fig_d, use_container_width=True, config=HD_PLOT_CONFIG)

    # ====================================================
    # TAB 11: CUSTOM UPLOADED IMAGE GALLERY
    # ====================================================
    with tab11:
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
    # TAB 12: COMPLETE FINAL EXECUTIVE REPORT & EXPORTS
    # ====================================================
    with tab12:
      st.subheader("📄 Complete Predictive Breeding Executive Report")
      top_entry_name = entry_stats.sort_values("Mean", ascending=False).iloc[0][
          genotype_col
      ]
      top_entry_val = entry_stats.sort_values("Mean", ascending=False).iloc[0][
          "Mean"
      ]
      h2_str = f"{h2_broad:.3f}" if pd.notna(h2_broad) else "N/A (1-Rep, No Checks)"
      gcv_str = f"{gcv_pct:.2f}%" if pd.notna(gcv_pct) else "N/A"
      pcv_str = f"{pcv_pct:.2f}%" if pd.notna(pcv_pct) else "N/A"
      gam_str = f"{gam_pct:.2f}%" if pd.notna(gam_pct) else "N/A"
      cd5_str = f"{lsd_info['CD_5%']:.3f}" if pd.notna(lsd_info["CD_5%"]) else "N/A"
      cd1_str = f"{lsd_info['CD_1%']:.3f}" if pd.notna(lsd_info["CD_1%"]) else "N/A"

      report_md = f"""# Predictive Breeding & Trial Analysis Report
**Dataset:** `{uploaded_file.name}` {f"| **Sheet:** `{selected_sheet}`" if selected_sheet else ""}
**Primary Trait:** `{primary_trait}` | **Locations:** `{len(chosen_locs)}` ({loc_scope}) | **Active Data:** `{norm_summary}`
**Mode:** `{"Genomic + Phenotypic" if has_genotypic_data else "Phenotypic-Only"}` | **Replications Used (r):** `{n_reps_used}` | **Error Source:** `{error_source}`

---

## 1. Full Multi-Location Genetic Parameters, LSD/CD & Heritability
* **Total Observations:** {len(clean_df)} | **Entries:** {clean_df[genotype_col].nunique()} | **Environments:** {n_envs}
* **Grand Mean:** {grand_mean:.3f}
* **Genotypic Variance (σ²G):** {f"{var_g:.4f}" if pd.notna(var_g) else "N/A"} | **G×E Variance (σ²GE):** {var_ge:.4f} | **Plot Error (σ²E):** {var_e_plot:.4f}
* **GCV (%):** {gcv_str} | **PCV (%):** {pcv_str}
* **Broad-Sense Heritability (Full G×E Entry-Mean H²):** {h2_str}
* **Genetic Advance as % of Mean (GAM%, i=5%):** {gam_str}
* **Critical Difference — LSD/CD (5%):** {cd5_str} | **LSD/CD (1%):** {cd1_str}

## 2. Top Performing Entry & Multi-Check Comparison
* **Top Overall Entry:** **{top_entry_name}** (Mean: **{top_entry_val:.3f}**)
* **Selected Checks ({len(selected_checks)}):** {", ".join(selected_checks) if selected_checks else "None selected"}
* **Best Check Benchmark:** **{best_check_name}** ({best_check_val:.3f})
"""
      st.markdown(report_md)

      ex1, ex2 = st.columns(2)
      with ex1:
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="xlsxwriter") as writer:
          clean_df.to_excel(
              writer, sheet_name="Active_Transformed_Data", index=False
          )
          anova_df.to_excel(writer, sheet_name="Pooled_ANOVA", index=False)
          if "loc_cv_df" in locals():
            loc_cv_df.to_excel(
                writer, sheet_name="Normality_CV_CheckCV_H2", index=False
            )
          entry_stats.to_excel(
              writer, sheet_name="BLUP_5Check_Advantage", index=False
          )
          if "waasby_df" in locals():
            waasby_df.to_excel(writer, sheet_name="WAASBY", index=False)
          if "mgidi_df" in locals():
            mgidi_df.to_excel(writer, sheet_name="MGIDI", index=False)
          if "gca_f" in locals():
            gca_f.drop(columns=["Bar_Label"], errors="ignore").to_excel(
                writer, sheet_name="Female_GCA_EBV", index=False
            )
            gca_m.drop(columns=["Bar_Label"], errors="ignore").to_excel(
                writer, sheet_name="Male_GCA_EBV", index=False
            )
            cross_df.to_excel(writer, sheet_name="SCA_Crosses", index=False)
          if "plan_df" in locals():
            plan_df.to_excel(
                writer, sheet_name="Predictive_Crossing_Plan", index=False
            )
          q_df.to_excel(writer, sheet_name="4_Quadrant_Tiers", index=False)

        st.download_button(
            "📥 Download Master Excel Report (.xlsx)",
            buf.getvalue(),
            "Enterprise_Predictive_Breeding_Report.xlsx",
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
      "👈 Upload your Excel/CSV file in the sidebar (or download a multi-sheet"
      " sample template to test all 12 tabs)."
  )
