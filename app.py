import io
import itertools
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
import plotly.graph_objects as go
from scipy.spatial.distance import pdist, squareform
from scipy.stats import kurtosis, linregress, pearsonr, probplot, shapiro, skew
from sklearn.cluster import KMeans
from sklearn.decomposition import FactorAnalysis, PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_predict
import streamlit as st

# ==========================================
# PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="Enterprise Predictive Breeding & Phenome Portal",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("🌾 Enterprise Predictive Breeding & Trial Portal")
st.markdown(
    "Phenome-Grade Analytics: **Normality & Location CV%**, **Location"
    " Normalization**, **Yield Advantage Over Checks**, **WAASBY**, **MGIDI**,"
    " **GGE Biplots**, **GCA/SCA**, **GEBV** & **Genetic Gain**."
)


# ==========================================
# HELPER: SAMPLE EXCEL TEMPLATE
# ==========================================
def generate_sample_template(include_markers=True):
  np.random.seed(42)
  lines = [f"Line_{i:02d}" for i in range(1, 9)]
  testers = [f"Tester_{j:02d}" for j in range(1, 4)]
  envs = ["KAR", "HYD", "DEL"]
  reps = [1, 2]

  data = []
  for env in envs:
    env_offset = {"KAR": 0, "HYD": 600, "DEL": -500}[env]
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
      # Add a commercial check with blank parents
      data.append({
          "Genotype_ID": "27P37",
          "Line": None,
          "Tester": None,
          "Location_Env": env,
          "Replication": rep,
          "Trait_Yield kg/h": round(
              np.random.normal(6800 + env_offset, 400), 2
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

    # Location Normalization Control
    st.sidebar.header("📏 Normalization & Checks")
    norm_mode = st.sidebar.radio(
        "Location Normalization:",
        [
            "Raw Data (Original)",
            "Z-Score per Location",
            "% of Location Mean",
        ],
    )

    raw_clean_df = df.dropna(subset=[primary_trait]).copy()
    raw_clean_df = raw_clean_df[
        raw_clean_df[genotype_col] != "CHECK_OR_UNKNOWN"
    ]

    clean_df = raw_clean_df.copy()
    if norm_mode == "Z-Score per Location":
      for t in trait_cols:
        grp_mean = clean_df.groupby(env_col)[t].transform("mean")
        grp_std = clean_df.groupby(env_col)[t].transform("std").replace(0, 1)
        clean_df[t] = (clean_df[t] - grp_mean) / grp_std
    elif norm_mode == "% of Location Mean":
      for t in trait_cols:
        grp_mean = clean_df.groupby(env_col)[t].transform("mean").replace(0, 1)
        clean_df[t] = (clean_df[t] / grp_mean) * 100.0

    # Commercial Check Selection for Yield Advantage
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
        "Select Check Hybrid(s):",
        all_entries_sorted,
        default=auto_checks[:2] if auto_checks else [],
    )

    lt_valid_df = clean_df[
        (clean_df[line_col] != "CHECK_OR_UNKNOWN")
        & (clean_df[tester_col] != "CHECK_OR_UNKNOWN")
    ].copy()

    # Mode Banner
    if has_genotypic_data:
      st.success(
          f"🧬 **GENOMIC + PHENOTYPIC MODE** | Markers: **{len(marker_cols)}**"
          f" | Traits: **{len(trait_cols)}** | Normalization: **{norm_mode}**"
      )
    else:
      st.info(
          f"📊 **PHENOTYPIC-ONLY MODE** | Traits: **{len(trait_cols)}** |"
          f" Normalization: **{norm_mode}**"
      )

    # Top KPI Metrics
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Observations", len(clean_df))
    m2.metric("Entries", clean_df[genotype_col].nunique())
    m3.metric("Environments", clean_df[env_col].nunique())
    m4.metric("Female Lines", lt_valid_df[line_col].nunique())
    m5.metric("Male Testers", lt_valid_df[tester_col].nunique())

    # Navigation Tabs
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
    ) = st.tabs([
        "📊 Normality & Loc CV%",
        "🏆 Yield Adv. Over Checks",
        "⚖️ WAASBY Stability",
        "🎯 MGIDI Multi-Trait",
        "🧬 Parental GCA/SCA",
        "🔮 Genomic & Cross Pred.",
        "📈 GGE Biplot & GxE",
        "🌳 Diversity & Dendrogram",
        "📥 Export Master Report",
    ])

    # ====================================================
    # TAB 1: NORMALITY, LOCATION CV% & NORMALIZATION
    # ====================================================
    with tab1:
      st.subheader(
          f"📊 Normality Diagnostics, Location CV% & Data Quality:"
          f" {primary_trait}"
      )

      # Location-wise CV%, Mean, SD & Shapiro-Wilk Normality
      loc_rows = []
      for loc, g in raw_clean_df.groupby(env_col):
        vals = g[primary_trait].dropna().values
        if len(vals) >= 3:
          mean_v = float(np.mean(vals))
          sd_v = float(np.std(vals, ddof=1))
          cv_pct = (sd_v / mean_v * 100) if mean_v != 0 else np.nan
          w_stat, p_val = shapiro(vals[:5000])
          sk = float(skew(vals))
          ku = float(kurtosis(vals))
          quality = (
              "Excellent (<10%)"
              if cv_pct < 10
              else ("Good (10–20%)" if cv_pct <= 20 else "High Error (>20%)")
          )
          loc_rows.append({
              "Location": loc,
              "N": len(vals),
              "Mean": round(mean_v, 2),
              "SD": round(sd_v, 2),
              "CV%": round(cv_pct, 2),
              "Quality": quality,
              "Shapiro_W": round(w_stat, 4),
              "p_value": round(p_val, 4),
              "Normality": "Normal (p>0.05)" if p_val > 0.05 else "Non-Normal",
              "Skewness": round(sk, 3),
              "Kurtosis": round(ku, 3),
          })
      loc_cv_df = pd.DataFrame(loc_rows)

      st.write("#### Location-Wise CV%, Quality & Shapiro-Wilk Normality Table")
      st.dataframe(loc_cv_df, use_container_width=True)

      c1, c2 = st.columns(2)
      with c1:
        if not loc_cv_df.empty:
          fig_cv = px.bar(
              loc_cv_df,
              x="Location",
              y="CV%",
              color="Quality",
              color_discrete_map={
                  "Excellent (<10%)": "#2e7d32",
                  "Good (10–20%)": "#f9a825",
                  "High Error (>20%)": "#c62828",
              },
              text_auto=".1f",
              title="Location-Wise Coefficient of Variation (CV%)",
          )
          fig_cv.add_hline(y=10, line_dash="dash", line_color="green")
          fig_cv.add_hline(y=20, line_dash="dash", line_color="red")
          st.plotly_chart(fig_cv, use_container_width=True)

      with c2:
        # Normal Q-Q Plot
        vals_all = clean_df[primary_trait].dropna().values
        (osm, osr), (slope, intercept, r_qq) = probplot(vals_all, dist="norm")
        fig_qq = go.Figure()
        fig_qq.add_trace(
            go.Scatter(
                x=osm,
                y=osr,
                mode="markers",
                name="Observed",
                marker=dict(color="#1f77b4", size=5),
            )
        )
        fig_qq.add_trace(
            go.Scatter(
                x=osm,
                y=slope * osm + intercept,
                mode="lines",
                name="Normal Line",
                line=dict(color="#d62728", dash="dash"),
            )
        )
        fig_qq.update_layout(
            title=f"Normal Q-Q Plot ({norm_mode}) — R = {r_qq:.3f}",
            xaxis_title="Theoretical Quantiles",
            yaxis_title=f"Ordered {primary_trait}",
        )
        st.plotly_chart(fig_qq, use_container_width=True)

      c3, c4 = st.columns(2)
      with c3:
        fig_hist = px.histogram(
            clean_df,
            x=primary_trait,
            marginal="box",
            nbins=25,
            color_discrete_sequence=["#2e7d32"],
            title=f"Histogram & Boxplot ({norm_mode})",
        )
        st.plotly_chart(fig_hist, use_container_width=True)
      with c4:
        fig_viol = px.violin(
            clean_df,
            x=env_col,
            y=primary_trait,
            color=env_col,
            box=True,
            points="outliers",
            title=f"Violin Plot by Location ({norm_mode})",
        )
        st.plotly_chart(fig_viol, use_container_width=True)

    # ====================================================
    # TAB 2: YIELD ADVANTAGE OVER CHECKS (PHENOME-STYLE)
    # ====================================================
    with tab2:
      st.subheader(
          f"🏆 Yield Advantage Over Commercial Checks & Genetic Gain:"
          f" {primary_trait}"
      )

      entry_stats = (
          clean_df.groupby(genotype_col)[primary_trait]
          .agg(["mean", "std", "count"])
          .reset_index()
      )
      entry_stats.columns = [genotype_col, "Mean", "SD", "Count"]
      entry_stats["SD"] = entry_stats["SD"].fillna(0)
      entry_stats["SE"] = entry_stats["SD"] / np.sqrt(entry_stats["Count"])

      # BLUP shrinkage
      grand_mean = clean_df[primary_trait].mean()
      var_g = entry_stats["Mean"].var()
      var_e = (entry_stats["SD"] ** 2).mean()
      h2 = var_g / (var_g + var_e / max(1, entry_stats["Count"].mean())) if (var_g + var_e) > 0 else 0.0
      entry_stats["BLUP"] = grand_mean + h2 * (entry_stats["Mean"] - grand_mean)

      # Selection Differential & Genetic Gain (Top 10%)
      sel_frac = st.slider("Selection Intensity (Top %):", 5, 50, 15, step=5)
      n_sel = max(1, int(len(entry_stats) * sel_frac / 100))
      top_mean = entry_stats.nlargest(n_sel, "Mean")["Mean"].mean()
      sel_diff = top_mean - grand_mean
      gen_gain = h2 * sel_diff

      k1, k2, k3, k4 = st.columns(4)
      k1.metric("Broad-Sense H² (Approx.)", f"{h2:.2f}")
      k2.metric("Grand Mean", f"{grand_mean:.2f}")
      k3.metric(f"Selection Differential (Top {sel_frac}%)", f"{sel_diff:.2f}")
      k4.metric("Expected Genetic Gain (ΔG)", f"{gen_gain:.2f}")

      if selected_checks:
        check_means = entry_stats[entry_stats[genotype_col].isin(selected_checks)]
        best_check_val = float(check_means["Mean"].max())
        best_check_name = check_means.loc[
            check_means["Mean"].idxmax(), genotype_col
        ]

        entry_stats["Adv_vs_BestCheck"] = entry_stats["Mean"] - best_check_val
        entry_stats["Pct_Adv_vs_BestCheck"] = (
            (entry_stats["Mean"] - best_check_val) / abs(best_check_val) * 100
            if best_check_val != 0
            else 0.0
        )
        entry_stats["Status"] = np.where(
            entry_stats["Adv_vs_BestCheck"] >= 0,
            f"Beats {best_check_name}",
            f"Below {best_check_name}",
        )

        st.success(
            f"✅ Comparing all entries against Best Check **{best_check_name}**"
            f" (Mean: **{best_check_val:.2f}**)."
        )

        fig_adv = px.bar(
            entry_stats.sort_values("Pct_Adv_vs_BestCheck", ascending=False).head(25),
            x="Pct_Adv_vs_BestCheck",
            y=genotype_col,
            orientation="h",
            color="Status",
            color_discrete_map={
                f"Beats {best_check_name}": "#2e7d32",
                f"Below {best_check_name}": "#d32f2f",
            },
            title=f"% Yield Advantage Over Best Check ({best_check_name})",
            text_auto=".1f",
        )
        fig_adv.add_vline(x=0, line_dash="dash", line_color="black")
        fig_adv.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig_adv, use_container_width=True)
      else:
        st.info(
            "👈 Select one or more Check Hybrid(s) in the left sidebar to"
            " calculate % Yield Advantage Over Checks."
        )

      st.dataframe(
          entry_stats.sort_values("Mean", ascending=False),
          use_container_width=True,
      )

    # ====================================================
    # TAB 3: WAASBY SCORE (OLIVOTO ET AL.)
    # ====================================================
    with tab3:
      st.subheader(f"⚖️ WAASBY Stability & Productivity Index: {primary_trait}")
      st.markdown(
          "**WAASBY** (Olivoto et al., 2019) integrates mean performance (**Y**)"
          " and **WAASB** (Weighted Average of Absolute Scores from SVD of GxE"
          " matrix) into a single **0–100 index**."
      )

      gxe_piv = clean_df.pivot_table(
          index=genotype_col,
          columns=env_col,
          values=primary_trait,
          aggfunc="mean",
      )

      if gxe_piv.shape[1] >= 2 and gxe_piv.shape[0] >= 3:
        w_y = st.slider("Weight for Performance (Y):", 0, 100, 60, step=5)
        w_s = 100 - w_y
        st.caption(f"Current weighting: **{w_y}% Performance / {w_s}% Stability**")

        mat = gxe_piv.fillna(gxe_piv.mean())
        # Double-centered GxE interaction matrix
        g_mean = mat.mean(axis=1)
        e_mean = mat.mean(axis=0)
        grand_m = mat.values.mean()
        gxe_int = mat.sub(g_mean, axis=0).sub(e_mean, axis=1) + grand_m

        U, S, Vt = np.linalg.svd(gxe_int.values, full_matrices=False)
        ev_weights = (S**2) / np.sum(S**2) if np.sum(S**2) > 0 else np.ones_like(S)
        waasb_vals = np.sum(np.abs(U) * ev_weights, axis=1)

        # Rescale to 0-100 (higher = better)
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
            "Rescaled_Y": r_y,
            "Rescaled_Stability": r_s,
            "WAASBY": waasby_score,
        }).sort_values("WAASBY", ascending=False)

        wc1, wc2 = st.columns(2)
        with wc1:
          fig_wb = px.bar(
              waasby_df.head(20),
              x="WAASBY",
              y=genotype_col,
              orientation="h",
              color="WAASBY",
              color_continuous_scale="Viridis",
              title=f"Top 20 Genotypes by WAASBY ({w_y}/{w_s})",
              text_auto=".1f",
          )
          fig_wb.update_layout(yaxis={"categoryorder": "total ascending"})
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
              labels={"WAASB_Score": "WAASB (Lower = More Stable)"},
          )
          fig_ws.add_hline(
              y=grand_m, line_dash="dash", annotation_text="Grand Mean"
          )
          st.plotly_chart(fig_ws, use_container_width=True)

        st.dataframe(waasby_df, use_container_width=True)
      else:
        st.info(
            "ℹ️ WAASBY requires at least **2 environments** and **3 genotypes**."
        )

    # ====================================================
    # TAB 4: MGIDI (MULTI-TRAIT GENOTYPE-IDEOTYPE DISTANCE INDEX)
    # ====================================================
    with tab4:
      st.subheader("🎯 MGIDI — Multi-Trait Genotype-Ideotype Distance Index")
      st.markdown(
          "Uses **Factor Analysis** to rank genotypes by their distance from the"
          " **Ideotype** (optimal value across all traits). **Lower MGIDI ="
          " Closer to Ideal.**"
      )

      if len(trait_cols) >= 2:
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
        # Rescale 0-100 toward ideotype (100 = best)
        scaled = pd.DataFrame(index=mg_df.index)
        for t in trait_cols:
          col_min, col_max = mg_df[t].min(), mg_df[t].max()
          rng = (col_max - col_min) if (col_max - col_min) > 0 else 1.0
          if directions[t] == "Higher is Better":
            scaled[t] = (mg_df[t] - col_min) / rng * 100.0
          else:
            scaled[t] = (col_max - mg_df[t]) / rng * 100.0

        n_factors = min(2, len(trait_cols))
        fa = FactorAnalysis(n_components=n_factors, random_state=42)
        f_scores = fa.fit_transform(scaled.values)
        ideotype = f_scores.max(axis=0)
        mgidi_vals = np.sqrt(np.sum((f_scores - ideotype) ** 2, axis=1))

        mgidi_df = pd.DataFrame({
            genotype_col: mg_df.index.astype(str),
            "MGIDI": mgidi_vals,
        }).sort_values("MGIDI", ascending=True)

        mc1, mc2 = st.columns(2)
        with mc1:
          fig_mg = px.bar(
              mgidi_df.head(20),
              x="MGIDI",
              y=genotype_col,
              orientation="h",
              color="MGIDI",
              color_continuous_scale="Teal_r",
              title="Top 20 Genotypes by MGIDI (Lower = Closer to Ideotype)",
              text_auto=".2f",
          )
          fig_mg.update_layout(yaxis={"categoryorder": "total descending"})
          st.plotly_chart(fig_mg, use_container_width=True)
        with mc2:
          top5 = mgidi_df.head(5)[genotype_col].tolist()
          fig_rad = go.Figure()
          for g in top5:
            fig_rad.add_trace(
                go.Scatterpolar(
                    r=scaled.loc[g, trait_cols].values,
                    theta=trait_cols,
                    fill="toself",
                    name=str(g),
                )
            )
          fig_rad.update_layout(
              polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
              title="Top 5 MGIDI Ideotype Profile (0–100 Scale)",
          )
          st.plotly_chart(fig_rad, use_container_width=True)

        st.dataframe(mgidi_df, use_container_width=True)
      else:
        st.info("Select **2 or more traits** in the sidebar to compute MGIDI.")

    # ====================================================
    # TAB 5: PARENTAL GCA / SCA & BAKER'S RATIO
    # ====================================================
    with tab5:
      st.subheader(f"🧬 Parental Lines GCA, SCA & Baker's Ratio: {primary_trait}")
      if lt_valid_df.empty:
        st.warning("⚠️ No valid Line × Tester crosses found.")
      else:
        overall_lt = float(lt_valid_df[primary_trait].mean())
        gca_f = (
            lt_valid_df.groupby(line_col)[primary_trait].mean() - overall_lt
        ).reset_index()
        gca_f.columns = [line_col, "GCA_Female"]
        gca_f["EBV_Female"] = overall_lt + 2 * gca_f["GCA_Female"]
        gca_f["Status"] = np.where(
            gca_f["GCA_Female"] >= 0, "Positive (+)", "Negative (-)"
        )

        gca_m = (
            lt_valid_df.groupby(tester_col)[primary_trait].mean() - overall_lt
        ).reset_index()
        gca_m.columns = [tester_col, "GCA_Male"]
        gca_m["EBV_Male"] = overall_lt + 2 * gca_m["GCA_Male"]
        gca_m["Status"] = np.where(
            gca_m["GCA_Male"] >= 0, "Positive (+)", "Negative (-)"
        )

        cross_df = (
            lt_valid_df.groupby([line_col, tester_col, genotype_col])[
                primary_trait
            ]
            .mean()
            .reset_index()
            .merge(gca_f, on=line_col)
            .merge(gca_m, on=tester_col)
        )
        cross_df["SCA_Cross"] = (
            cross_df[primary_trait]
            - overall_lt
            - cross_df["GCA_Female"]
            - cross_df["GCA_Male"]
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
          st.plotly_chart(
              px.bar(
                  gca_f.sort_values("GCA_Female"),
                  x="GCA_Female",
                  y=line_col,
                  orientation="h",
                  color="Status",
                  color_discrete_map={
                      "Positive (+)": "#2ca02c",
                      "Negative (-)": "#d62728",
                  },
                  title="Female Line GCA",
              ),
              use_container_width=True,
          )
        with p2:
          st.plotly_chart(
              px.bar(
                  gca_m.sort_values("GCA_Male"),
                  x="GCA_Male",
                  y=tester_col,
                  orientation="h",
                  color="Status",
                  color_discrete_map={
                      "Positive (+)": "#1f77b4",
                      "Negative (-)": "#ff7f0e",
                  },
                  title="Male Tester GCA",
              ),
              use_container_width=True,
          )

        sca_piv = cross_df.pivot_table(
            index=line_col,
            columns=tester_col,
            values="SCA_Cross",
            aggfunc="mean",
        )
        st.plotly_chart(
            px.imshow(
                sca_piv,
                text_auto=".1f",
                color_continuous_scale="RdBu_r",
                title="SCA Heatmap",
                aspect="auto",
            ),
            use_container_width=True,
        )

    # ====================================================
    # TAB 6: GENOMIC SELECTION & CROSS PREDICTION
    # ====================================================
    with tab6:
      st.subheader("🔮 Genomic Selection (GEBV) & Cross Prediction")
      if has_genotypic_data and len(clean_df) >= 10:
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
          st.plotly_chart(
              px.scatter(
                  x=y,
                  y=cv_preds,
                  trendline="ols",
                  labels={"x": "Observed", "y": "CV Predicted GEBV"},
                  title="Observed vs. Cross-Validated GEBV",
              ),
              use_container_width=True,
          )
      else:
        st.info(
            "📊 No molecular marker columns (`M_*`, `SNP_*`) detected — upload"
            " genotypic data to unlock GEBV and Cross-Validation."
        )

    # ====================================================
    # TAB 7: GGE BIPLOT & REACTION NORMS
    # ====================================================
    with tab7:
      st.subheader(f"📈 GGE Biplot & Reaction Norms: {primary_trait}")
      gxe_piv = clean_df.pivot_table(
          index=genotype_col,
          columns=env_col,
          values=primary_trait,
          aggfunc="mean",
      )
      if gxe_piv.shape[1] >= 2 and gxe_piv.shape[0] >= 3:
        mat = gxe_piv.fillna(gxe_piv.mean())
        centered = mat - mat.mean(axis=0)
        pca_gge = PCA(n_components=2)
        g_sc = pca_gge.fit_transform(centered.values)
        e_ld = pca_gge.components_.T * np.sqrt(pca_gge.explained_variance_)
        ve = pca_gge.explained_variance_ratio_ * 100

        fig_gge = go.Figure()
        fig_gge.add_trace(
            go.Scatter(
                x=g_sc[:, 0],
                y=g_sc[:, 1],
                mode="markers+text",
                text=centered.index,
                textposition="top center",
                name="Genotypes",
            )
        )
        for i, en in enumerate(centered.columns):
          fig_gge.add_trace(
              go.Scatter(
                  x=[0, e_ld[i, 0]],
                  y=[0, e_ld[i, 1]],
                  mode="lines+text",
                  text=["", str(en)],
                  name=f"Env: {en}",
                  line=dict(color="red", dash="dash"),
              )
          )
        fig_gge.update_layout(
            title=f"GGE Biplot — PC1 ({ve[0]:.1f}%) vs PC2 ({ve[1]:.1f}%)",
            height=520,
        )
        st.plotly_chart(fig_gge, use_container_width=True)
      else:
        st.info("ℹ️ GGE Biplot requires ≥ 2 environments and ≥ 3 genotypes.")

    # ====================================================
    # TAB 8: DIVERSITY & HIERARCHICAL DENDROGRAM
    # ====================================================
    with tab8:
      st.subheader("🌳 Diversity Clustering & Hierarchical Dendrogram")
      feat_df = (
          clean_df.groupby(genotype_col)[
              marker_cols if has_genotypic_data else trait_cols
          ]
          .mean()
          .fillna(0)
          .astype(np.float64)
      )
      if len(feat_df) >= 2:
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
        st.plotly_chart(
            px.scatter(
                cl_df,
                x="PC1",
                y="PC2",
                color="Cluster",
                hover_name=genotype_col,
                title="2D PCA Diversity Clusters",
            ),
            use_container_width=True,
        )
        dend = feat_df.head(30)
        fig_d = ff.create_dendrogram(
            dend.values, labels=dend.index.astype(str).tolist()
        )
        fig_d.update_layout(height=420, title="Hierarchical Dendrogram (Top 30)")
        st.plotly_chart(fig_d, use_container_width=True)

    # ====================================================
    # TAB 9: EXPORT MASTER EXCEL REPORT
    # ====================================================
    with tab9:
      st.subheader("📥 Export Complete Multi-Sheet Report")
      buf = io.BytesIO()
      with pd.ExcelWriter(buf, engine="xlsxwriter") as writer:
        clean_df.to_excel(writer, sheet_name="Normalized_Data", index=False)
        if "loc_cv_df" in locals():
          loc_cv_df.to_excel(writer, sheet_name="Normality_Loc_CV", index=False)
        entry_stats.to_excel(
            writer, sheet_name="BLUP_Check_Advantage", index=False
        )
        if "waasby_df" in locals():
          waasby_df.to_excel(writer, sheet_name="WAASBY", index=False)
        if "mgidi_df" in locals():
          mgidi_df.to_excel(writer, sheet_name="MGIDI", index=False)
        if "gca_f" in locals():
          gca_f.to_excel(writer, sheet_name="Female_GCA_EBV", index=False)
          gca_m.to_excel(writer, sheet_name="Male_GCA_EBV", index=False)
          cross_df.to_excel(writer, sheet_name="SCA_Crosses", index=False)

      st.download_button(
          "📥 Download Enterprise Breeding Report (.xlsx)",
          buf.getvalue(),
          "Enterprise_Predictive_Breeding_Report.xlsx",
          mime="application/vnd.ms-excel",
      )

  except Exception as err:
    st.error(f"❌ Error executing analysis: {err}")

else:
  st.info(
      "👈 Upload your Excel/CSV file in the sidebar (or download a sample"
      " template to test all 9 tabs)."
  )
