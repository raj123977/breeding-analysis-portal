import io
import itertools
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist, squareform
from scipy.stats import kurtosis, mannwhitneyu, pearsonr, probplot, shapiro, skew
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

plt.rcParams.update({
    "font.sans-serif": "DejaVu Sans",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
    "grid.color": "#E0E0E0",
    "grid.linestyle": "--",
    "grid.alpha": 0.7,
})

st.title("🌾 Enterprise Predictive Breeding & Trial Portal")
st.markdown(
    "Publication-Grade 2D Analytics: **Multi-Check Yield Advantage (5+"
    " Checks)**, **Convex-Hull GGE Biplot**, **4-Quadrant Elite Matrix**,"
    " **Top 15 vs. Bottom 15 Contrast**, **WAASBY**, **MGIDI**, **Single-Locus"
    " Effect (Δ)**, **Breeding Action Dashboard** & **Complete Final Report**."
)


# ==========================================
# HELPER: SAMPLE EXCEL TEMPLATE
# ==========================================
def generate_sample_template(include_markers=True):
  np.random.seed(42)
  lines = [f"Line_{i:02d}" for i in range(1, 13)]
  testers = [f"Tester_{j:02d}" for j in range(1, 4)]
  envs = ["KAR", "HYD", "DEL", "LUD"]
  reps = [1, 2]
  checks = ["27P37", "Check_A", "Check_B", "Check_C", "Check_D"]

  data = []
  for env in envs:
    env_offset = {"KAR": 0, "HYD": 600, "DEL": -450, "LUD": 300}[env]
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
                  np.random.normal(6500 + env_offset, 680), 2
              ),
              "Trait_DFF": int(np.random.normal(90, 4)),
              "Trait_PH_cm": round(np.random.normal(115, 9), 1),
          }
          if include_markers:
            for m in range(1, 13):
              row[f"M_SNP{m:02d}"] = np.random.choice(
                  [0, 1, 2], p=[0.25, 0.5, 0.25]
              )
          data.append(row)
      for chk in checks:
        chk_base = {
            "27P37": 6850,
            "Check_A": 6400,
            "Check_B": 6600,
            "Check_C": 6200,
            "Check_D": 6700,
        }[chk]
        row = {
            "Genotype_ID": chk,
            "Line": None,
            "Tester": None,
            "Location_Env": env,
            "Replication": rep,
            "Trait_Yield kg/h": round(
                np.random.normal(chk_base + env_offset, 350), 2
            ),
            "Trait_DFF": int(np.random.normal(89, 2)),
            "Trait_PH_cm": round(np.random.normal(112, 5), 1),
        }
        if include_markers:
          for m in range(1, 13):
            row[f"M_SNP{m:02d}"] = np.random.choice([0, 1, 2])
        data.append(row)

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
  return pd.read_excel(file) if file.name.endswith(".xlsx") else pd.read_csv(file)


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
      st.warning("⚠️ Select at least one trait.")
      st.stop()

    primary_trait = st.sidebar.selectbox("🎯 Primary Focus Trait:", trait_cols)

    for t in trait_cols:
      df[t] = pd.to_numeric(df[t], errors="coerce")
    for m in marker_cols:
      df[m] = pd.to_numeric(df[m], errors="coerce")

    st.sidebar.header("📏 Normalization & Multi-Check")
    norm_mode = st.sidebar.radio(
        "Location Normalization:",
        ["Raw Data (Original)", "Z-Score per Location", "% of Location Mean"],
    )

    raw_clean_df = df.dropna(subset=[primary_trait]).copy()
    raw_clean_df = raw_clean_df[
        raw_clean_df[genotype_col] != "CHECK_OR_UNKNOWN"
    ]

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

    # Multi-check selection (up to 5+ checks)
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
        "Select Check Hybrid(s) (Select 5+ if needed):",
        all_entries_sorted,
        default=auto_checks[:5] if auto_checks else [],
    )

    lt_valid_df = clean_df[
        (clean_df[line_col] != "CHECK_OR_UNKNOWN")
        & (clean_df[tester_col] != "CHECK_OR_UNKNOWN")
    ].copy()

    # Mode Banner
    if has_genotypic_data:
      st.success(
          f"🧬 **GENOMIC + PHENOTYPIC MODE** | Markers: **{len(marker_cols)}**"
          f" | Traits: **{len(trait_cols)}** | Checks Selected:"
          f" **{len(selected_checks)}**"
      )
    else:
      st.info(
          f"📊 **PHENOTYPIC-ONLY MODE** | Traits: **{len(trait_cols)}** |"
          f" Checks Selected: **{len(selected_checks)}**"
      )

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Observations", len(clean_df))
    m2.metric("Entries", clean_df[genotype_col].nunique())
    m3.metric("Locations", clean_df[env_col].nunique())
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
        "🏆 Multi-Check Advantage",
        "🎯 Contrast & 4-Quadrant",
        "⚖️ WAASBY & MGIDI",
        "🧬 GCA/SCA & Action Plan",
        "🔮 Genomic Δ-Effect",
        "📈 Upgraded GGE Biplot",
        "📋 Complete Final Report",
        "📥 Export Excel Report",
    ])

    # ====================================================
    # TAB 1: NORMALITY & LOCATION CV%
    # ====================================================
    with tab1:
      st.subheader(
          f"📊 Normality Diagnostics & Location-Wise CV%: {primary_trait}"
      )
      loc_rows = []
      for loc, g in raw_clean_df.groupby(env_col):
        vals = g[primary_trait].dropna().values
        if len(vals) >= 3:
          mean_v, sd_v = float(np.mean(vals)), float(np.std(vals, ddof=1))
          cv_pct = (sd_v / mean_v * 100) if mean_v != 0 else np.nan
          w_stat, p_val = shapiro(vals[:5000])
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
              "Normality": "Normal" if p_val > 0.05 else "Non-Normal",
              "Skewness": round(float(skew(vals)), 3),
              "Kurtosis": round(float(kurtosis(vals)), 3),
          })
      loc_cv_df = pd.DataFrame(loc_rows)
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
        vals_all = clean_df[primary_trait].dropna().values
        (osm, osr), (slope, intercept, r_qq) = probplot(vals_all, dist="norm")
        fig_qq = go.Figure()
        fig_qq.add_trace(
            go.Scatter(x=osm, y=osr, mode="markers", name="Observed")
        )
        fig_qq.add_trace(
            go.Scatter(
                x=osm,
                y=slope * osm + intercept,
                mode="lines",
                name="Normal Line",
                line=dict(color="red", dash="dash"),
            )
        )
        fig_qq.update_layout(
            title=f"Normal Q-Q Plot ({norm_mode}) — R = {r_qq:.3f}"
        )
        st.plotly_chart(fig_qq, use_container_width=True)

    # ====================================================
    # TAB 2: MULTI-CHECK YIELD ADVANTAGE (5+ CHECKS)
    # ====================================================
    with tab2:
      st.subheader(
          f"🏆 Multi-Check Yield Advantage Comparison ({len(selected_checks)}"
          f" Check(s)): {primary_trait}"
      )

      entry_stats = (
          clean_df.groupby(genotype_col)[primary_trait]
          .agg(["mean", "std", "count"])
          .reset_index()
      )
      entry_stats.columns = [genotype_col, "Mean", "SD", "Count"]
      entry_stats["SD"] = entry_stats["SD"].fillna(0)

      grand_mean = clean_df[primary_trait].mean()
      var_g = entry_stats["Mean"].var()
      var_e = (entry_stats["SD"] ** 2).mean()
      h2 = (
          var_g / (var_g + var_e / max(1, entry_stats["Count"].mean()))
          if (var_g + var_e) > 0
          else 0.0
      )
      entry_stats["BLUP"] = grand_mean + h2 * (entry_stats["Mean"] - grand_mean)

      if selected_checks:
        check_df = entry_stats[entry_stats[genotype_col].isin(selected_checks)]
        st.write("#### Selected Check Performance Benchmarks")
        chk_cols = st.columns(min(5, len(selected_checks)))
        for idx, (_, row) in enumerate(check_df.iterrows()):
          chk_cols[idx % 5].metric(
              f"Check: {row[genotype_col]}", f"{row['Mean']:.1f}"
          )

        # Compute % Advantage over EVERY selected check individually
        pct_adv_matrix = pd.DataFrame({genotype_col: entry_stats[genotype_col]})
        for chk in selected_checks:
          chk_row = entry_stats[entry_stats[genotype_col] == chk]
          if not chk_row.empty:
            c_val = float(chk_row["Mean"].values[0])
            col_name = f"% Adv vs {chk}"
            pct_adv_matrix[col_name] = (
                (entry_stats["Mean"] - c_val) / abs(c_val) * 100
                if c_val != 0
                else 0.0
            )
            entry_stats[col_name] = pct_adv_matrix[col_name]

        # Best Check & Mean of Checks
        best_chk_val = float(check_df["Mean"].max())
        best_chk_name = check_df.loc[check_df["Mean"].idxmax(), genotype_col]
        mean_chk_val = float(check_df["Mean"].mean())

        entry_stats["% Adv vs Best Check"] = (
            (entry_stats["Mean"] - best_chk_val) / abs(best_chk_val) * 100
            if best_chk_val != 0
            else 0.0
        )
        entry_stats["% Adv vs Check Mean"] = (
            (entry_stats["Mean"] - mean_chk_val) / abs(mean_chk_val) * 100
            if mean_chk_val != 0
            else 0.0
        )

        # Heatmap of Top 20 Entries across ALL selected checks
        st.write("#### Multi-Check % Yield Advantage Heatmap (Top 20 Entries)")
        top20_entries = (
            entry_stats.sort_values("Mean", ascending=False).head(20)
        )
        adv_cols = [c for c in pct_adv_matrix.columns if c.startswith("% Adv vs")]
        hm_data = top20_entries.set_index(genotype_col)[adv_cols]
        fig_hm = px.imshow(
            hm_data,
            text_auto=".1f",
            color_continuous_scale="RdYlGn",
            color_continuous_midpoint=0,
            title=f"% Advantage of Top 20 Entries Over All {len(selected_checks)} Checks",
            aspect="auto",
        )
        st.plotly_chart(fig_hm, use_container_width=True)

        # Diverging Bar Chart vs Best Check
        fig_adv = px.bar(
            top20_entries.sort_values("% Adv vs Best Check", ascending=True),
            x="% Adv vs Best Check",
            y=genotype_col,
            orientation="h",
            color=top20_entries.sort_values("% Adv vs Best Check", ascending=True)[
                "% Adv vs Best Check"
            ]
            >= 0,
            color_discrete_map={True: "#2e7d32", False: "#c62828"},
            text_auto=".1f",
            title=f"Top 20 Entries: % Advantage vs Best Check ({best_chk_name})",
        )
        fig_adv.add_vline(x=0, line_dash="dash", line_color="black")
        fig_adv.update_layout(showlegend=False)
        st.plotly_chart(fig_adv, use_container_width=True)

        st.write("#### Full Multi-Check Comparison Table")
        st.dataframe(
            entry_stats.sort_values("Mean", ascending=False),
            use_container_width=True,
        )
      else:
        st.warning(
            "👈 Please select **1 to 5+ Check Hybrid(s)** in the left sidebar"
            " to generate Multi-Check Advantage charts."
        )

    # ====================================================
    # TAB 3: DIRECT CONTRAST (TOP 15 VS BOTTOM 15) & 4-QUADRANT MATRIX
    # ====================================================
    with tab3:
      st.subheader(
          f"🎯 Direct Contrast & 4-Quadrant Elite Classification:"
          f" {primary_trait}"
      )

      # 1. Direct Contrast: Top 15 vs Bottom 15 (Publication Matplotlib)
      sorted_e = entry_stats.sort_values("Mean", ascending=False)
      top15 = sorted_e.head(15).iloc[::-1]
      bot15 = sorted_e.tail(15)

      fig_c, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5), dpi=130)
      fig_c.suptitle(
          f"Direct Contrast: Top 15 Elite vs. Bottom 15 Entries ({primary_trait})",
          fontsize=14,
          fontweight="bold",
      )

      ax1.barh(top15[genotype_col], top15["Mean"], color="#1b7837", height=0.72)
      ax1.set_title("Top 15 Elite Entries", color="#1b7837", fontweight="bold")
      ax1.set_xlabel(primary_trait)
      ax1.grid(axis="x", alpha=0.4)
      for i, v in enumerate(top15["Mean"]):
        ax1.text(v + (sorted_e["Mean"].max() * 0.01), i, f"{v:.0f}", va="center", fontsize=8)
      ax1.set_xlim(0, top15["Mean"].max() * 1.18)

      ax2.barh(bot15[genotype_col], bot15["Mean"], color="#d73027", height=0.72)
      ax2.set_title("Bottom 15 Entries", color="#d73027", fontweight="bold")
      ax2.set_xlabel(primary_trait)
      ax2.grid(axis="x", alpha=0.4)
      for i, v in enumerate(bot15["Mean"]):
        ax2.text(v + (bot15["Mean"].max() * 0.02 + 1), i, f"{v:.0f}", va="center", fontsize=8)
      ax2.set_xlim(0, max(bot15["Mean"].max(), 1) * 1.25)

      plt.tight_layout(rect=[0, 0, 1, 0.94])
      st.pyplot(fig_c)
      plt.close(fig_c)

      # 2. 4-Quadrant Elite Matrix (Consistency SD vs Mean)
      st.write("#### 4-Quadrant Classification: Consistency (SD) vs. Mean")
      sd_med = float(entry_stats["SD"].median())
      mean_med = float(entry_stats["Mean"].mean())

      fig_q, axq = plt.subplots(figsize=(11, 5.5), dpi=130)
      # Shade Top-Left Target Elite Quadrant
      axq.axvspan(0, sd_med, ymin=0.5, ymax=1.0, color="#e8f5e9", alpha=0.6)
      axq.axvline(sd_med, color="#444444", linestyle="--", linewidth=1.2)
      axq.axhline(mean_med, color="#444444", linestyle="--", linewidth=1.2)

      colors_q = np.where(
          (entry_stats["SD"] <= sd_med) & (entry_stats["Mean"] >= mean_med),
          "#1b7837",
          np.where(
              (entry_stats["SD"] > sd_med) & (entry_stats["Mean"] >= mean_med),
              "#f57c00",
              np.where(
                  (entry_stats["SD"] <= sd_med) & (entry_stats["Mean"] < mean_med),
                  "#1976d2",
                  "#d32f2f",
              ),
          ),
      )
      axq.scatter(
          entry_stats["SD"],
          entry_stats["Mean"],
          c=colors_q,
          s=65,
          edgecolors="white",
          linewidth=0.6,
          zorder=4,
      )
      # Annotate only Top 12 Elite entries to prevent overlap
      elite_lbl = entry_stats[
          (entry_stats["SD"] <= sd_med) & (entry_stats["Mean"] >= mean_med)
      ].sort_values("Mean", ascending=False).head(12)
      for _, r in elite_lbl.iterrows():
        axq.annotate(
            str(r[genotype_col]),
            (r["SD"], r["Mean"]),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=7.5,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#1b7837", alpha=0.85),
        )
      axq.set_title(
          f"4-Quadrant Matrix: Consistency (SD) vs. Mean {primary_trait}",
          fontweight="bold",
      )
      axq.set_xlabel("Instability: Standard Deviation Across Locations (Lower = More Consistent)")
      axq.set_ylabel(f"Mean {primary_trait}")
      axq.grid(True, alpha=0.4)
      legend_patches = [
          mpatches.Patch(color="#1b7837", label="Tier 1: High Mean & Consistent"),
          mpatches.Patch(color="#f57c00", label="Tier 2: High Mean, Variable"),
          mpatches.Patch(color="#1976d2", label="Tier 3: Low Mean, Consistent"),
          mpatches.Patch(color="#d32f2f", label="Tier 4: Low Mean & Variable"),
      ]
      axq.legend(handles=legend_patches, loc="lower right", fontsize=8.5)
      st.pyplot(fig_q)
      plt.close(fig_q)

    # ====================================================
    # TAB 4: WAASBY & MGIDI
    # ====================================================
    with tab4:
      st.subheader(f"⚖️ WAASBY Stability & MGIDI Multi-Trait Ideotype")
      gxe_piv = clean_df.pivot_table(
          index=genotype_col,
          columns=env_col,
          values=primary_trait,
          aggfunc="mean",
      )
      if gxe_piv.shape[1] >= 2 and gxe_piv.shape[0] >= 3:
        w_y = st.slider("WAASBY Weight for Performance (Y):", 0, 100, 60, 5)
        w_s = 100 - w_y
        mat = gxe_piv.fillna(gxe_piv.mean())
        g_mean = mat.mean(axis=1)
        gxe_int = mat.sub(g_mean, axis=0).sub(mat.mean(axis=0), axis=1) + mat.values.mean()
        U, S, _ = np.linalg.svd(gxe_int.values, full_matrices=False)
        ev_w = (S**2) / np.sum(S**2) if np.sum(S**2) > 0 else np.ones_like(S)
        waasb = np.sum(np.abs(U) * ev_w, axis=1)
        r_y = (g_mean.values - g_mean.min()) / max(g_mean.max() - g_mean.min(), 1e-6) * 100
        r_s = (waasb.max() - waasb) / max(waasb.max() - waasb.min(), 1e-6) * 100
        waasby_df = pd.DataFrame({
            genotype_col: mat.index.astype(str),
            "Mean": g_mean.values,
            "WAASB": waasb,
            "WAASBY": (r_y * w_y + r_s * w_s) / 100.0,
        }).sort_values("WAASBY", ascending=False)
        st.plotly_chart(
            px.bar(
                waasby_df.head(20),
                x="WAASBY",
                y=genotype_col,
                orientation="h",
                color="WAASBY",
                color_continuous_scale="Viridis",
                title=f"Top 20 Entries by WAASBY ({w_y}/{w_s})",
                text_auto=".1f",
            ).update_layout(yaxis={"categoryorder": "total ascending"}),
            use_container_width=True,
        )
        st.dataframe(waasby_df, use_container_width=True)

      if len(trait_cols) >= 2:
        st.write("#### MGIDI (Multi-Trait Genotype-Ideotype Distance Index)")
        mg_df = clean_df.groupby(genotype_col)[trait_cols].mean().fillna(clean_df[trait_cols].mean())
        scaled = pd.DataFrame(index=mg_df.index)
        for t in trait_cols:
          rng = max(mg_df[t].max() - mg_df[t].min(), 1e-6)
          if "dff" in t.lower() or "day" in t.lower():
            scaled[t] = (mg_df[t].max() - mg_df[t]) / rng * 100
          else:
            scaled[t] = (mg_df[t] - mg_df[t].min()) / rng * 100
        fa = FactorAnalysis(n_components=min(2, len(trait_cols)), random_state=42)
        f_sc = fa.fit_transform(scaled.values)
        mgidi_vals = np.sqrt(np.sum((f_sc - f_sc.max(axis=0)) ** 2, axis=1))
        mgidi_df = pd.DataFrame({
            genotype_col: mg_df.index.astype(str),
            "MGIDI": mgidi_vals,
        }).sort_values("MGIDI")
        st.plotly_chart(
            px.bar(
                mgidi_df.head(15),
                x="MGIDI",
                y=genotype_col,
                orientation="h",
                color="MGIDI",
                color_continuous_scale="Teal_r",
                title="Top 15 Entries by MGIDI (Lower = Closer to Ideotype)",
                text_auto=".2f",
            ).update_layout(yaxis={"categoryorder": "total descending"}),
            use_container_width=True,
        )

    # ====================================================
    # TAB 5: GCA/SCA & BREEDING ACTION DASHBOARD
    # ====================================================
    with tab5:
      st.subheader(f"🧬 Parental GCA/SCA & Crossing Action Plan: {primary_trait}")
      if lt_valid_df.empty:
        st.warning("⚠️ No valid Line × Tester crosses found.")
      else:
        overall_lt = float(lt_valid_df[primary_trait].mean())
        gca_f = (lt_valid_df.groupby(line_col)[primary_trait].mean() - overall_lt).reset_index()
        gca_f.columns = [line_col, "GCA_Female"]
        gca_m = (lt_valid_df.groupby(tester_col)[primary_trait].mean() - overall_lt).reset_index()
        gca_m.columns = [tester_col, "GCA_Male"]

        cross_df = (
            lt_valid_df.groupby([line_col, tester_col, genotype_col])[primary_trait]
            .mean()
            .reset_index()
            .merge(gca_f, on=line_col)
            .merge(gca_m, on=tester_col)
        )
        cross_df["SCA_Cross"] = (
            cross_df[primary_trait] - overall_lt - cross_df["GCA_Female"] - cross_df["GCA_Male"]
        )
        var_gca = gca_f["GCA_Female"].var() + gca_m["GCA_Male"].var()
        var_sca = cross_df["SCA_Cross"].var()
        bakers = (2 * var_gca) / (2 * var_gca + var_sca) if (2 * var_gca + var_sca) > 0 else 0.0
        st.metric("Baker's Ratio (2σ²GCA / (2σ²GCA + σ²SCA))", f"{bakers:.2f}")

        # Top 12 Complementary Crosses Dashboard (Parent 1 vs Parent 2 overlay)
        top12_p = cross_df.sort_values(primary_trait, ascending=False).head(12).iloc[::-1]
        fig_act, axa = plt.subplots(figsize=(11, 5.2), dpi=130)
        y_pos = np.arange(len(top12_p))
        axa.barh(y_pos, top12_p[primary_trait], color="#2e7d32", alpha=0.88, height=0.65, label="Hybrid Mean")
        p1_vals = overall_lt + top12_p["GCA_Female"]
        p2_vals = overall_lt + top12_p["GCA_Male"]
        axa.scatter(p1_vals, y_pos, color="white", edgecolors="black", s=60, zorder=5, label="Female Parent (GCA + μ)")
        axa.scatter(p2_vals, y_pos, color="#ffeb3b", edgecolors="black", marker="s", s=55, zorder=5, label="Male Parent (GCA + μ)")
        axa.set_yticks(y_pos)
        axa.set_yticklabels(top12_p[genotype_col], fontsize=8.5)
        axa.set_xlabel(primary_trait)
        axa.set_title("Breeding Action Dashboard: Top 12 Hybrids & Parental Contributions", fontweight="bold")
        axa.legend(loc="lower right", fontsize=8.5)
        axa.grid(axis="x", alpha=0.4)
        st.pyplot(fig_act)
        plt.close(fig_act)

    # ====================================================
    # TAB 6: GENOMIC SINGLE-LOCUS PROTECTIVE EFFECT (Δ SCORE)
    # ====================================================
    with tab6:
      st.subheader("🔮 Single-Locus Marker Effect Analysis (Δ Score, Mann-Whitney Test)")
      if has_genotypic_data:
        eff_rows = []
        for m in marker_cols:
          sub = clean_df[[m, primary_trait]].dropna()
          carriers = sub[sub[m] > 0][primary_trait].values
          absent = sub[sub[m] == 0][primary_trait].values
          if len(carriers) >= 2 and len(absent) >= 2:
            delta = float(np.mean(carriers) - np.mean(absent))
            _, p_v = mannwhitneyu(carriers, absent, alternative="two-sided")
            eff_rows.append({
                "Marker": m,
                "Delta": delta,
                "p_val": p_v,
                "n_carrier": len(carriers),
                "n_absent": len(absent),
            })
        if eff_rows:
          eff_df = pd.DataFrame(eff_rows).sort_values("Delta", ascending=True)
          fig_eff, axe = plt.subplots(figsize=(10.5, max(4, len(eff_df) * 0.35)), dpi=130)
          cols_e = [
              "#1b7837" if (r["p_val"] < 0.05 and r["Delta"] > 0) else (
                  "#a6d96a" if (r["p_val"] < 0.15 and r["Delta"] > 0) else (
                      "#92c5de" if r["Delta"] > 0 else "#d73027"
                  )
              )
              for _, r in eff_df.iterrows()
          ]
          axe.barh(eff_df["Marker"], eff_df["Delta"], color=cols_e, height=0.68)
          axe.axvline(0, color="black", linewidth=1.1)
          for i, (_, r) in enumerate(eff_df.iterrows()):
            star = "**" if r["p_val"] < 0.01 else ("*" if r["p_val"] < 0.05 else ("†" if r["p_val"] < 0.10 else ""))
            ha = "left" if r["Delta"] >= 0 else "right"
            offset = (eff_df["Delta"].abs().max() * 0.02) * (1 if r["Delta"] >= 0 else -1)
            axe.text(r["Delta"] + offset, i, f"Δ={r['Delta']:+.1f} (n={int(r['n_carrier'])}, p={r['p_val']:.3f}) {star}", va="center", ha=ha, fontsize=7.5)
          axe.set_title(f"Single-Locus Effect (Carriers minus Absent) on {primary_trait}", fontweight="bold")
          axe.set_xlabel(f"Mean {primary_trait} Difference (Δ)")
          axe.grid(axis="x", alpha=0.4)
          st.pyplot(fig_eff)
          plt.close(fig_eff)
      else:
        st.info("📊 No genotypic markers (`M_*`, `SNP_*`) found in this file.")

    # ====================================================
    # TAB 7: UPGRADED HIGH-CLARITY GGE BIPLOT (CONVEX HULL)
    # ====================================================
    with tab7:
      st.subheader(f"📈 Publication-Grade 2D GGE Biplot (Which-Won-Where): {primary_trait}")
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

        fig_g, axg = plt.subplots(figsize=(10.5, 6.8), dpi=140)
        axg.axhline(0, color="#aaaaaa", linestyle="--", linewidth=0.9)
        axg.axvline(0, color="#aaaaaa", linestyle="--", linewidth=0.9)

        # Draw Which-Won-Where Convex Hull Polygon
        if len(g_sc) >= 3:
          hull = ConvexHull(g_sc)
          hull_pts = np.append(hull.vertices, hull.vertices[0])
          axg.plot(g_sc[hull_pts, 0], g_sc[hull_pts, 1], color="#2e7d32", linestyle="-", linewidth=1.6, alpha=0.85, label="Convex Hull (Vertex Genotypes)")

        # Scale environment vectors to match genotype spread
        scale = np.max(np.abs(g_sc)) / max(np.max(np.abs(e_ld)), 1e-6) * 0.85
        e_scaled = e_ld * scale

        for i, env_name in enumerate(centered.columns):
          axg.plot([0, e_scaled[i, 0]], [0, e_scaled[i, 1]], color="#c62828", linewidth=1.8, linestyle="--")
          axg.scatter(e_scaled[i, 0], e_scaled[i, 1], color="#c62828", marker="D", s=55, zorder=5)
          axg.annotate(
              str(env_name),
              (e_scaled[i, 0], e_scaled[i, 1]),
              xytext=(6, 6),
              textcoords="offset points",
              fontsize=9.5,
              fontweight="bold",
              color="#c62828",
              bbox=dict(boxstyle="round,pad=0.2", fc="#ffebee", ec="#c62828", alpha=0.9),
          )

        axg.scatter(g_sc[:, 0], g_sc[:, 1], color="#1565c0", s=55, alpha=0.85, edgecolors="white", linewidth=0.6, zorder=4)
        # Label top 12 entries + convex hull vertices to guarantee zero clutter
        hull_set = set(hull.vertices) if len(g_sc) >= 3 else set()
        top_idx = set(np.argsort(mat.mean(axis=1).values)[-8:])
        for idx in (hull_set | top_idx):
          axg.annotate(
              str(centered.index[idx]),
              (g_sc[idx, 0], g_sc[idx, 1]),
              xytext=(5, 4),
              textcoords="offset points",
              fontsize=7.8,
              color="#0d47a1",
          )

        axg.set_title(
            f"GGE Biplot ({primary_trait}) — Which-Won-Where | Total Variance: {ve[0]+ve[1]:.1f}%",
            fontsize=13,
            fontweight="bold",
        )
        axg.set_xlabel(f"PC1 ({ve[0]:.1f}%)", fontweight="bold")
        axg.set_ylabel(f"PC2 ({ve[1]:.1f}%)", fontweight="bold")
        axg.grid(True, alpha=0.35)
        axg.legend(loc="best", fontsize=8.5)
        st.pyplot(fig_g)
        plt.close(fig_g)
      else:
        st.info("ℹ️ GGE Biplot requires ≥ 2 environments and ≥ 3 genotypes.")

    # ====================================================
    # TAB 8: COMPLETE EXECUTIVE FINAL REPORT
    # ====================================================
    with tab8:
      st.subheader("📋 Complete Executive Analysis Report")
      top5_entries = entry_stats.sort_values("Mean", ascending=False).head(5)[genotype_col].tolist()
      avg_cv = loc_cv_df["CV%"].mean() if not loc_cv_df.empty else 0.0
      best_chk_txt = (
          f"{selected_checks[0]} (and {len(selected_checks)-1} other checks)"
          if selected_checks
          else "No check selected"
      )
      bakers_txt = f"{bakers:.2f}" if "bakers" in locals() else "N/A"
      top_waasby_txt = waasby_df.head(3)[genotype_col].tolist() if "waasby_df" in locals() else ["N/A"]

      report_md = f"""
### Executive Summary — Predictive Breeding Analysis
* **Primary Focus Trait:** {primary_trait} | **Normalization:** {norm_mode}
* **Trial Scale:** {len(clean_df)} observations | {clean_df[genotype_col].nunique()} entries | {clean_df[env_col].nunique()} locations
* **Data Quality:** Average Trial CV% = **{avg_cv:.2f}%** | Broad-Sense Heritability ($H^2$ approx.) = **{h2:.2f}**
* **Mode:** {"Genomic + Phenotypic (" + str(len(marker_cols)) + " markers)" if has_genotypic_data else "Phenotypic-Only Mode"}

#### 1. Top Performing Trial Entries
The top 5 entries by mean performance are: **{', '.join(map(str, top5_entries))}**.

#### 2. Multi-Check Advantage ({len(selected_checks)} Checks Evaluated)
Evaluated against: **{best_chk_txt}**. See **Tab 2 (Multi-Check Advantage)** for the full % Yield Advantage matrix across all selected checks.

#### 3. Stability & Multi-Trait Selection
Top stable & productive entries by **WAASBY**: **{', '.join(map(str, top_waasby_txt))}**.

#### 4. Parental Strategy & Crossing Recommendations
* **Baker's Ratio:** **{bakers_txt}** — guides selection toward additive GCA pure-line breeding (ratio > 0.7) vs. hybrid SCA testcrossing (ratio < 0.3).
* Review **Tab 5 (Breeding Action Dashboard)** for the top 12 complementary crosses.
"""
      st.markdown(report_md)
      st.download_button(
          "📥 Download Complete Executive Report (.txt)",
          report_md.encode("utf-8"),
          "Complete_Breeding_Executive_Report.txt",
          mime="text/plain",
      )

    # ====================================================
    # TAB 9: EXPORT MASTER EXCEL REPORT
    # ====================================================
    with tab9:
      st.subheader("📥 Export Complete Multi-Sheet Excel Report")
      buf = io.BytesIO()
      with pd.ExcelWriter(buf, engine="xlsxwriter") as writer:
        clean_df.to_excel(writer, sheet_name="Normalized_Data", index=False)
        if "loc_cv_df" in locals():
          loc_cv_df.to_excel(writer, sheet_name="Normality_Loc_CV", index=False)
        entry_stats.to_excel(writer, sheet_name="MultiCheck_Advantage", index=False)
        if "waasby_df" in locals():
          waasby_df.to_excel(writer, sheet_name="WAASBY", index=False)
        if "mgidi_df" in locals():
          mgidi_df.to_excel(writer, sheet_name="MGIDI", index=False)
        if "cross_df" in locals():
          cross_df.to_excel(writer, sheet_name="GCA_SCA_Crosses", index=False)
        if "eff_df" in locals():
          eff_df.to_excel(writer, sheet_name="Marker_Delta_Effects", index=False)

      st.download_button(
          "📥 Download Master Excel Report (.xlsx)",
          buf.getvalue(),
          "Enterprise_Phenome_Breeding_Report.xlsx",
          mime="application/vnd.ms-excel",
      )

  except Exception as err:
    st.error(f"❌ Error executing analysis: {err}")
else:
  st.info(
      "👈 Upload your Excel/CSV file in the sidebar (or download a sample"
      " template with 5 built-in checks to test all 9 tabs)."
  )
