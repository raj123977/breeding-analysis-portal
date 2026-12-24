import io
import itertools
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
import plotly.graph_objects as go
from scipy.spatial.distance import pdist, squareform
from scipy.stats import linregress, pearsonr
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_predict
import streamlit as st

# ==========================================
# PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="All-In-One Predictive Breeding Portal",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("🌾 All-In-One Predictive Breeding & Trial Portal")
st.markdown(
    "Dual-Mode Quantitative Genetics Engine with complete **2D Visuals**:"
    " **Histograms, Violins, Bar Charts, Diverging GCA Plots, Heatmaps,"
    " Dendrograms, GGE Biplots, Reaction Norms, Radar Charts & GEBV Models**."
)


# ==========================================
# HELPER: GENERATE SAMPLE EXCEL TEMPLATE
# ==========================================
def generate_sample_template(include_markers=True):
  np.random.seed(42)
  lines = [f"Line_{i:02d}" for i in range(1, 9)]
  testers = [f"Tester_{j:02d}" for j in range(1, 4)]
  envs = ["Env_North", "Env_South", "Env_Dry"]
  reps = [1, 2]

  data = []
  for env in envs:
    for rep in reps:
      for line in lines:
        for tester in testers:
          row = {
              "Genotype_ID": f"{line} × {tester}",
              "Line": line,
              "Tester": tester,
              "Location_Env": env,
              "Replication": rep,
              "Trait_Yield kg/h": round(np.random.normal(6500, 800), 2),
              "Trait_DFF": int(np.random.normal(90, 4)),
          }
          if include_markers:
            for m in range(1, 11):
              row[f"M_SNP{m:02d}"] = np.random.choice(
                  [0, 1, 2], p=[0.25, 0.5, 0.25]
              )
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

col_t1, col_t2 = st.sidebar.columns(2)
with col_t1:
  st.download_button(
      label="📥 Genomic Template",
      data=generate_sample_template(True),
      file_name="breeding_template_genomic.xlsx",
      mime="application/vnd.ms-excel",
  )
with col_t2:
  st.download_button(
      label="📥 Pheno Template",
      data=generate_sample_template(False),
      file_name="breeding_template_pheno.xlsx",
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

    # Auto-detect genotypic marker columns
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

    line_idx = get_default_index(
        ["line", "female", "parent1", "mother"], cols, fallback=0
    )
    tester_idx = get_default_index(
        ["tester", "male", "parent2", "father"],
        cols,
        fallback=min(1, len(cols) - 1),
    )
    env_idx = get_default_index(
        ["location", "loc", "env", "site"], cols, fallback=min(2, len(cols) - 1)
    )
    rep_idx = get_default_index(
        ["replication", "rep", "block"], cols, fallback=min(3, len(cols) - 1)
    )

    line_col = st.sidebar.selectbox("Female Parent / Line:", cols, index=line_idx)
    tester_col = st.sidebar.selectbox(
        "Male Parent / Tester:", cols, index=tester_idx
    )
    env_col = st.sidebar.selectbox(
        "Location / Environment:", cols, index=env_idx
    )
    rep_col = st.sidebar.selectbox("Replication / Block:", cols, index=rep_idx)

    # Clean ID columns safely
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

    primary_trait = st.selectbox("🎯 Primary Focus Trait:", trait_cols)

    for t in trait_cols:
      df[t] = pd.to_numeric(df[t], errors="coerce")
    for m in marker_cols:
      df[m] = pd.to_numeric(df[m], errors="coerce")

    clean_df = df.dropna(subset=[primary_trait]).copy()
    clean_df = clean_df[clean_df[genotype_col] != "CHECK_OR_UNKNOWN"]

    lt_valid_df = clean_df[
        (clean_df[line_col] != "CHECK_OR_UNKNOWN")
        & (clean_df[tester_col] != "CHECK_OR_UNKNOWN")
    ].copy()

    # ==========================================
    # AUTO-MODE DETECTION BANNER
    # ==========================================
    if has_genotypic_data:
      st.success(
          f"🧬 **GENOMIC + PHENOTYPIC MODE ACTIVE:** Detected"
          f" **{len(marker_cols)} molecular marker(s)** and"
          f" **{len(trait_cols)} phenotypic trait(s)**."
      )
    else:
      st.info(
          f"📊 **PHENOTYPIC-ONLY MODE ACTIVE:** No genotypic marker columns"
          f" (`M_*`, `SNP_*`, `Marker_*`) detected. Running complete"
          f" **BLUP, GCA/SCA, GGE Biplot, Dendrogram & Multi-Trait Selection**"
          f" on **{len(trait_cols)} phenotypic trait(s)**."
      )

    # Top KPI Metrics
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Observations", len(clean_df))
    m2.metric("Trial Entries", clean_df[genotype_col].nunique())
    m3.metric("Female Lines", lt_valid_df[line_col].nunique())
    m4.metric("Male Testers", lt_valid_df[tester_col].nunique())
    m5.metric(f"Mean {primary_trait}", f"{clean_df[primary_trait].mean():.2f}")

    # Navigation Tabs
    tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs([
        "📋 Data & Distributions",
        "🏆 Trial & Hybrid Evaluation",
        "🧬 Parental Lines (GCA/SCA)",
        "🔮 Genomic & Cross Prediction",
        "📈 GGE Biplot & GxE Stability",
        "🌳 Diversity & Dendrogram",
        "🕸️ Multi-Trait Index",
        "📥 Export Master Report",
    ])

    # ====================================================
    # TAB 1: DATA SUMMARY, DISTRIBUTIONS & CORRELATIONS
    # ====================================================
    with tab1:
      st.subheader("📋 Dataset Quality, Distributions & Correlations")

      c1, c2 = st.columns(2)
      with c1:
        st.write("#### Data Completeness per Column (%)")
        comp = (1 - df[trait_cols + [env_col, genotype_col]].isna().mean()) * 100
        fig_comp = px.bar(
            x=comp.index,
            y=comp.values,
            text_auto=".1f",
            labels={"x": "Column", "y": "Completeness (%)"},
            color=comp.values,
            color_continuous_scale="Greens",
            title="Data Completeness Audit",
        )
        fig_comp.update_layout(yaxis_range=[0, 105])
        st.plotly_chart(fig_comp, use_container_width=True)

      with c2:
        st.write(f"#### Distribution of {primary_trait}")
        fig_hist = px.histogram(
            clean_df,
            x=primary_trait,
            marginal="box",
            nbins=25,
            color_discrete_sequence=["#2e7d32"],
            title=f"Histogram & Boxplot of {primary_trait}",
        )
        st.plotly_chart(fig_hist, use_container_width=True)

      c3, c4 = st.columns(2)
      with c3:
        st.write(f"#### Trait Spread Across Locations (Violin Plot)")
        fig_violin = px.violin(
            clean_df,
            x=env_col,
            y=primary_trait,
            color=env_col,
            box=True,
            points="outliers",
            title=f"{primary_trait} Distribution by Location",
        )
        st.plotly_chart(fig_violin, use_container_width=True)

      with c4:
        if len(trait_cols) > 1:
          st.write("#### Pairwise Trait Correlation Heatmap")
          corr = clean_df[trait_cols].corr()
          fig_corr = px.imshow(
              corr,
              text_auto=".2f",
              color_continuous_scale="RdBu_r",
              zmin=-1,
              zmax=1,
              title="Trait Correlation Matrix (r)",
              aspect="auto",
          )
          st.plotly_chart(fig_corr, use_container_width=True)
        else:
          st.info(
              "Select 2 or more traits in the sidebar to view the Trait"
              " Correlation Heatmap."
          )

      st.write("#### Trait Summary Statistics")
      st.dataframe(clean_df[trait_cols].describe().T, use_container_width=True)

    # ====================================================
    # TAB 2: TRIAL & HYBRID EVALUATION
    # ====================================================
    with tab2:
      st.subheader(f"🏆 Trial Entry & Check Evaluation: {primary_trait}")

      entry_stats = (
          clean_df.groupby(genotype_col)[primary_trait]
          .agg(["mean", "std", "count"])
          .reset_index()
      )
      entry_stats.columns = [genotype_col, "Mean", "SD", "Count"]
      entry_stats["SD"] = entry_stats["SD"].fillna(0)
      entry_stats["SE"] = entry_stats["SD"] / np.sqrt(entry_stats["Count"])
      entry_stats = entry_stats.sort_values("Mean", ascending=False)

      # Shrinkage BLUP
      grand_mean = clean_df[primary_trait].mean()
      var_g = entry_stats["Mean"].var()
      var_e = (entry_stats["SD"] ** 2).mean()
      shrinkage = (
          var_g / (var_g + var_e / max(1, entry_stats["Count"].mean()))
          if (var_g + var_e) > 0
          else 0.5
      )
      entry_stats["BLUP_Est"] = grand_mean + shrinkage * (
          entry_stats["Mean"] - grand_mean
      )

      col_e1, col_e2 = st.columns(2)
      with col_e1:
        fig_top = px.bar(
            entry_stats.head(20),
            x="BLUP_Est",
            y=genotype_col,
            orientation="h",
            error_x="SE",
            color="BLUP_Est",
            color_continuous_scale="Viridis",
            title=f"Top 20 Trial Entries by BLUP ({primary_trait})",
            text_auto=".1f",
        )
        fig_top.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig_top, use_container_width=True)

      with col_e2:
        fig_msd = px.scatter(
            entry_stats,
            x="SD",
            y="Mean",
            hover_name=genotype_col,
            color="BLUP_Est",
            color_continuous_scale="Plasma",
            title="Mean Performance vs. Consistency (Std Dev)",
            labels={"SD": "Standard Deviation (Lower = More Consistent)"},
        )
        fig_msd.add_hline(
            y=grand_mean, line_dash="dash", annotation_text="Grand Mean"
        )
        st.plotly_chart(fig_msd, use_container_width=True)

      # Cumulative Distribution Curve
      sorted_vals = np.sort(entry_stats["Mean"].values)
      pct = np.arange(1, len(sorted_vals) + 1) / len(sorted_vals) * 100
      fig_ecdf = go.Figure(
          go.Scatter(
              x=sorted_vals,
              y=pct,
              mode="lines+markers",
              line=dict(color="#1f77b4", width=2),
              name="Entries",
          )
      )
      fig_ecdf.update_layout(
          title=f"Cumulative Percentile Distribution of {primary_trait}",
          xaxis_title=f"Mean {primary_trait}",
          yaxis_title="Percentile Rank (%)",
      )
      st.plotly_chart(fig_ecdf, use_container_width=True)

      st.write("#### Full Trial Entry BLUP Ranking Table")
      st.dataframe(entry_stats, use_container_width=True)

    # ====================================================
    # TAB 3: PARENTAL LINES EVALUATION (GCA, SCA, EBV, BAKER'S RATIO)
    # ====================================================
    with tab3:
      st.subheader(
          f"🧬 Parental Line Evaluation (GCA, SCA & EBV): {primary_trait}"
      )
      if lt_valid_df.empty:
        st.warning("⚠️ No valid Line × Tester crosses found for parental math.")
      else:
        overall_lt = float(lt_valid_df[primary_trait].mean())

        gca_female = (
            lt_valid_df.groupby(line_col)[primary_trait].mean() - overall_lt
        ).reset_index()
        gca_female.columns = [line_col, "GCA_Female"]
        gca_female["EBV_Female"] = overall_lt + 2 * gca_female["GCA_Female"]
        gca_female["Status"] = np.where(
            gca_female["GCA_Female"] >= 0, "Positive (+)", "Negative (-)"
        )

        gca_male = (
            lt_valid_df.groupby(tester_col)[primary_trait].mean() - overall_lt
        ).reset_index()
        gca_male.columns = [tester_col, "GCA_Male"]
        gca_male["EBV_Male"] = overall_lt + 2 * gca_male["GCA_Male"]
        gca_male["Status"] = np.where(
            gca_male["GCA_Male"] >= 0, "Positive (+)", "Negative (-)"
        )

        cross_df = (
            lt_valid_df.groupby([line_col, tester_col, genotype_col])[
                primary_trait
            ]
            .mean()
            .reset_index()
        )
        cross_df = cross_df.merge(gca_female, on=line_col).merge(
            gca_male, on=tester_col
        )
        cross_df["SCA_Cross"] = (
            cross_df[primary_trait]
            - overall_lt
            - cross_df["GCA_Female"]
            - cross_df["GCA_Male"]
        )

        # Baker's Ratio Gauge
        var_gca = gca_female["GCA_Female"].var() + gca_male["GCA_Male"].var()
        var_sca = cross_df["SCA_Cross"].var()
        bakers_ratio = (
            (2 * var_gca) / (2 * var_gca + var_sca)
            if (2 * var_gca + var_sca) > 0
            else 0.0
        )

        bk1, bk2 = st.columns([1, 2])
        with bk1:
          fig_gauge = go.Figure(
              go.Indicator(
                  mode="gauge+number",
                  value=bakers_ratio,
                  title={"text": "Baker's Ratio"},
                  gauge={
                      "axis": {"range": [0, 1]},
                      "bar": {"color": "#2e7d32"},
                      "steps": [
                          {"range": [0, 0.3], "color": "#ffcdd2"},
                          {"range": [0.3, 0.7], "color": "#fff9c4"},
                          {"range": [0.7, 1.0], "color": "#c8e6c9"},
                      ],
                  },
              )
          )
          fig_gauge.update_layout(height=250)
          st.plotly_chart(fig_gauge, use_container_width=True)
        with bk2:
          if bakers_ratio > 0.7:
            st.success(
                "Strategy: **Additive gene action dominates** (Ratio > 0.70) —"
                " favors pure-line selection & GCA-based parent selection."
            )
          elif bakers_ratio < 0.3:
            st.info(
                "Strategy: **Non-additive gene action dominates** (Ratio <"
                " 0.30) — favors hybrid breeding & SCA testcross evaluation."
            )
          else:
            st.info(
                "Strategy: **Both additive & non-additive effects matter**"
                " (0.30 – 0.70) — favors Reciprocal Recurrent Selection (RRS)."
            )

        c1, c2 = st.columns(2)
        with c1:
          fig_gcal = px.bar(
              gca_female.sort_values("GCA_Female"),
              x="GCA_Female",
              y=line_col,
              orientation="h",
              color="Status",
              color_discrete_map={
                  "Positive (+)": "#2ca02c",
                  "Negative (-)": "#d62728",
              },
              title="Female Line GCA Effects",
              text_auto=".1f",
          )
          fig_gcal.add_vline(x=0, line_dash="dash")
          st.plotly_chart(fig_gcal, use_container_width=True)
        with c2:
          fig_gcat = px.bar(
              gca_male.sort_values("GCA_Male"),
              x="GCA_Male",
              y=tester_col,
              orientation="h",
              color="Status",
              color_discrete_map={
                  "Positive (+)": "#1f77b4",
                  "Negative (-)": "#ff7f0e",
              },
              title="Male Tester GCA Effects",
              text_auto=".1f",
          )
          fig_gcat.add_vline(x=0, line_dash="dash")
          st.plotly_chart(fig_gcat, use_container_width=True)

        c3, c4 = st.columns(2)
        with c3:
          sca_pivot = cross_df.pivot_table(
              index=line_col,
              columns=tester_col,
              values="SCA_Cross",
              aggfunc="mean",
          )
          fig_sca = px.imshow(
              sca_pivot,
              text_auto=".1f",
              color_continuous_scale="RdBu_r",
              title="SCA Matrix Heatmap (Line × Tester)",
              aspect="auto",
          )
          st.plotly_chart(fig_sca, use_container_width=True)
        with c4:
          top_sca = cross_df.sort_values("SCA_Cross", ascending=False).head(15)
          fig_sca_bar = px.bar(
              top_sca,
              x="SCA_Cross",
              y=genotype_col,
              orientation="h",
              color="SCA_Cross",
              color_continuous_scale="Tealrose",
              title="Top 15 Hybrids by SCA",
              text_auto=".1f",
          )
          fig_sca_bar.update_layout(yaxis={"categoryorder": "total ascending"})
          st.plotly_chart(fig_sca_bar, use_container_width=True)

        st.dataframe(cross_df, use_container_width=True)

    # ====================================================
    # TAB 4: GENOMIC SELECTION (GEBV) & IN-SILICO CROSS PREDICTION
    # ====================================================
    with tab4:
      st.subheader("🔮 Genomic Selection & In-Silico Cross Prediction")

      has_gebv = False
      parent_gebv_dict = {}

      if has_genotypic_data and len(clean_df) >= 10:
        X = clean_df[marker_cols].fillna(0).astype(np.float64)
        y = clean_df[primary_trait].astype(np.float64)

        if X.var().sum() > 0:
          model = Ridge(alpha=1.0)
          n_splits = min(5, len(clean_df))
          kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
          cv_preds = cross_val_predict(model, X, y, cv=kf)
          r_acc, _ = pearsonr(y, cv_preds)

          model.fit(X, y)
          clean_df["Predicted_GEBV"] = model.predict(X)
          has_gebv = True

          parent_m = (
              lt_valid_df.groupby(line_col)[marker_cols]
              .mean()
              .fillna(0)
              .astype(np.float64)
          )
          for p_name, g_val in zip(parent_m.index, model.predict(parent_m)):
            parent_gebv_dict[str(p_name)] = float(g_val)

          st.metric(
              f"{n_splits}-Fold Cross-Validation Accuracy (r)", f"{r_acc:.3f}"
          )

          g1, g2 = st.columns(2)
          with g1:
            cv_df = pd.DataFrame({
                genotype_col: clean_df[genotype_col],
                "Observed": y,
                "CV_Predicted": cv_preds,
            })
            fig_cv = px.scatter(
                cv_df,
                x="Observed",
                y="CV_Predicted",
                hover_name=genotype_col,
                trendline="ols",
                title=f"Observed vs. Cross-Validated GEBV ({primary_trait})",
            )
            st.plotly_chart(fig_cv, use_container_width=True)

          with g2:
            # Marker Effects Bar Chart
            m_eff = pd.DataFrame({
                "Marker": marker_cols,
                "Effect": model.coef_,
            }).sort_values("Effect", key=abs, ascending=False)
            fig_meff = px.bar(
                m_eff.head(15),
                x="Effect",
                y="Marker",
                orientation="h",
                color="Effect",
                color_continuous_scale="RdBu_r",
                title="Top 15 Influential SNP Marker Effects",
            )
            fig_meff.update_layout(yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig_meff, use_container_width=True)
      else:
        st.info(
            "📊 No genotypic markers detected — Cross Prediction below uses"
            " **Phenotypic Mid-Parent EBV**."
        )

      # In-Silico Cross Prediction
      if not lt_valid_df.empty and "gca_female" in locals():
        all_parents = sorted(
            list(
                set(lt_valid_df[line_col].tolist()).union(
                    set(lt_valid_df[tester_col].tolist())
                )
            ),
            key=str,
        )
        if len(all_parents) > 40:
          all_parents = all_parents[:40]

        parent_ebvs = {}
        overall_lt = float(lt_valid_df[primary_trait].mean())
        for p in all_parents:
          if p in gca_female[line_col].values:
            parent_ebvs[p] = float(
                gca_female.loc[gca_female[line_col] == p, "EBV_Female"].values[
                    0
                ]
            )
          elif p in gca_male[tester_col].values:
            parent_ebvs[p] = float(
                gca_male.loc[gca_male[tester_col] == p, "EBV_Male"].values[0]
            )
          else:
            parent_ebvs[p] = overall_lt

        p_prof = (
            pd.concat([
                lt_valid_df.groupby(line_col)[trait_cols].mean(),
                lt_valid_df.groupby(tester_col)[trait_cols].mean(),
            ])
            .groupby(level=0)
            .mean()
            .fillna(0)
            .astype(np.float64)
        )
        p_dist = pd.DataFrame(
            squareform(pdist(p_prof.values, metric="euclidean")),
            index=p_prof.index.astype(str),
            columns=p_prof.index.astype(str),
        )

        cross_preds = []
        for p1, p2 in itertools.combinations(all_parents, 2):
          mid_ebv = (
              parent_ebvs.get(p1, overall_lt) + parent_ebvs.get(p2, overall_lt)
          ) / 2.0
          val = (
              p_dist.loc[p1, p2]
              if (p1 in p_dist.index and p2 in p_dist.columns)
              else 0.0
          )
          dist_v = float(val.iloc[0]) if isinstance(val, pd.Series) else float(val)
          cross_preds.append({
              "Predicted_Cross": f"{p1} × {p2}",
              "Mid_Parent_EBV": mid_ebv,
              "Genetic_Distance": dist_v,
          })

        pred_cross_df = pd.DataFrame(cross_preds).sort_values(
            "Mid_Parent_EBV", ascending=False
        )
        cp1, cp2 = st.columns(2)
        with cp1:
          fig_cp = px.bar(
              pred_cross_df.head(15),
              x="Mid_Parent_EBV",
              y="Predicted_Cross",
              orientation="h",
              color="Genetic_Distance",
              color_continuous_scale="Viridis",
              title="Top 15 Predicted Crosses (P1 × P2)",
              text_auto=".1f",
          )
          fig_cp.update_layout(yaxis={"categoryorder": "total ascending"})
          st.plotly_chart(fig_cp, use_container_width=True)
        with cp2:
          fig_cps = px.scatter(
              pred_cross_df.head(200),
              x="Genetic_Distance",
              y="Mid_Parent_EBV",
              hover_name="Predicted_Cross",
              title="Predicted Cross Value vs. Parental Diversity",
          )
          st.plotly_chart(fig_cps, use_container_width=True)

    # ====================================================
    # TAB 5: GGE BIPLOT, FINLAY-WILKINSON & REACTION NORMS
    # ====================================================
    with tab5:
      st.subheader(f"📈 GGE Biplot & GxE Stability: {primary_trait}")

      gxe_pivot = clean_df.pivot_table(
          index=genotype_col,
          columns=env_col,
          values=primary_trait,
          aggfunc="mean",
      )

      if gxe_pivot.shape[1] >= 2 and gxe_pivot.shape[0] >= 3:
        # 1. GGE Biplot
        gge_mat = gxe_pivot.fillna(gxe_pivot.mean())
        gge_centered = gge_mat - gge_mat.mean(axis=0)
        pca_gge = PCA(n_components=2)
        g_scores = pca_gge.fit_transform(gge_centered.values)
        e_loadings = pca_gge.components_.T * np.sqrt(
            pca_gge.explained_variance_
        )
        var_exp = pca_gge.explained_variance_ratio_ * 100

        fig_gge = go.Figure()
        fig_gge.add_trace(
            go.Scatter(
                x=g_scores[:, 0],
                y=g_scores[:, 1],
                mode="markers+text",
                text=gge_centered.index,
                textposition="top center",
                name="Genotypes",
                marker=dict(size=8, color="#1f77b4"),
            )
        )
        for i, env_name in enumerate(gge_centered.columns):
          fig_gge.add_trace(
              go.Scatter(
                  x=[0, e_loadings[i, 0]],
                  y=[0, e_loadings[i, 1]],
                  mode="lines+text",
                  text=["", str(env_name)],
                  textposition="top center",
                  name=f"Env: {env_name}",
                  line=dict(color="#d62728", width=2, dash="dash"),
              )
          )
        fig_gge.update_layout(
            title=(
                f"GGE Biplot ({primary_trait}) — PC1 ({var_exp[0]:.1f}%) vs PC2"
                f" ({var_exp[1]:.1f}%)"
            ),
            xaxis_title=f"PC1 ({var_exp[0]:.1f}%)",
            yaxis_title=f"PC2 ({var_exp[1]:.1f}%)",
            height=500,
        )
        st.plotly_chart(fig_gge, use_container_width=True)

        # 2. Reaction Norm + Finlay-Wilkinson
        rn1, rn2 = st.columns(2)
        with rn1:
          rn_df = (
              clean_df.groupby([genotype_col, env_col])[primary_trait]
              .mean()
              .reset_index()
          )
          fig_rn = px.line(
              rn_df,
              x=env_col,
              y=primary_trait,
              color=genotype_col,
              markers=True,
              title="Reaction Norm Plot (Crossover Interactions)",
          )
          st.plotly_chart(fig_rn, use_container_width=True)
        with rn2:
          env_sum = (
              clean_df.groupby(env_col)[primary_trait]
              .agg(["mean", "std", "count"])
              .reset_index()
          )
          env_sum["se"] = env_sum["std"].fillna(0) / np.sqrt(env_sum["count"])
          fig_env = px.bar(
              env_sum,
              x=env_col,
              y="mean",
              error_y="se",
              color="mean",
              color_continuous_scale="Viridis",
              title=f"Mean {primary_trait} by Location (with SE)",
              text_auto=".1f",
          )
          st.plotly_chart(fig_env, use_container_width=True)
      else:
        st.info(
            "ℹ️ GGE Biplot and Reaction Norms require at least **2"
            " environments** and **3 genotypes**."
        )

    # ====================================================
    # TAB 6: DIVERSITY, PCA & HIERARCHICAL DENDROGRAM
    # ====================================================
    with tab6:
      st.subheader("🌳 Genetic Diversity, PCA & Dendrogram")

      if has_genotypic_data:
        source = st.radio(
            "Clustering Based On:",
            ["Genotypic Markers (SNP)", "Phenotypic Traits"],
            horizontal=True,
        )
      else:
        source = "Phenotypic Traits"

      if source == "Genotypic Markers (SNP)":
        feat_df = (
            clean_df.groupby(genotype_col)[marker_cols]
            .mean()
            .fillna(0)
            .astype(np.float64)
        )
      else:
        feat_df = (
            clean_df.groupby(genotype_col)[trait_cols]
            .mean()
            .fillna(clean_df[trait_cols].mean())
            .astype(np.float64)
        )

      if len(feat_df) >= 2:
        k = st.slider(
            "Number of Clusters (K):",
            2,
            min(6, len(feat_df)),
            min(3, len(feat_df)),
        )
        n_comp = min(2, feat_df.shape[1])
        coords = PCA(n_components=n_comp).fit_transform(feat_df.values)
        clusters = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(
            feat_df.values
        )

        cluster_df = pd.DataFrame({
            genotype_col: feat_df.index.astype(str),
            "PC1": coords[:, 0],
            "PC2": coords[:, 1] if n_comp > 1 else np.zeros(len(coords)),
            "Cluster": [f"Cluster_{c+1}" for c in clusters],
        })

        d1, d2 = st.columns(2)
        with d1:
          fig_pca = px.scatter(
              cluster_df,
              x="PC1",
              y="PC2",
              color="Cluster",
              hover_name=genotype_col,
              title=f"2D PCA Diversity Clustering ({source})",
          )
          st.plotly_chart(fig_pca, use_container_width=True)
        with d2:
          dist_mat = squareform(pdist(feat_df.values, metric="euclidean"))
          dist_df = pd.DataFrame(
              dist_mat, index=feat_df.index, columns=feat_df.index
          )
          fig_dm = px.imshow(
              dist_df,
              color_continuous_scale="Viridis_r",
              title="Pairwise Genetic Distance Heatmap",
              aspect="auto",
          )
          st.plotly_chart(fig_dm, use_container_width=True)

        # Dendrogram (top 30 entries max so labels stay readable)
        st.write("#### Hierarchical Clustering Dendrogram")
        dend_df = feat_df.head(30)
        fig_dend = ff.create_dendrogram(
            dend_df.values, labels=dend_df.index.astype(str).tolist()
        )
        fig_dend.update_layout(
            height=450,
            title="Hierarchical Clustering Tree (First 30 Genotypes)",
            xaxis_title="Genotype",
            yaxis_title="Euclidean Distance",
        )
        st.plotly_chart(fig_dend, use_container_width=True)

    # ====================================================
    # TAB 7: MULTI-TRAIT SELECTION INDEX & RADAR
    # ====================================================
    with tab7:
      st.subheader("🕸️ Multi-Trait Selection Index & Radar Comparison")

      if len(trait_cols) > 1:
        weights = {}
        w_cols = st.columns(len(trait_cols))
        for idx, t in enumerate(trait_cols):
          with w_cols[idx]:
            weights[t] = st.slider(f"Weight: {t}", -5.0, 5.0, 1.0, step=0.5)

        p_means = (
            clean_df.groupby(genotype_col)[trait_cols]
            .mean()
            .astype(np.float64)
        )
        stds = p_means.std().fillna(1.0)
        stds[stds == 0] = 1.0
        z = (p_means - p_means.mean()) / stds
        idx_score = sum(z[t].fillna(0) * weights[t] for t in trait_cols)
        p_means["Selection_Index"] = idx_score
        p_means = p_means.sort_values("Selection_Index", ascending=False)

        r1, r2 = st.columns(2)
        with r1:
          fig_idx = px.bar(
              p_means.head(15).reset_index(),
              x="Selection_Index",
              y=genotype_col,
              orientation="h",
              color="Selection_Index",
              color_continuous_scale="Viridis",
              title="Top 15 Entries by Selection Index",
              text_auto=".2f",
          )
          fig_idx.update_layout(yaxis={"categoryorder": "total ascending"})
          st.plotly_chart(fig_idx, use_container_width=True)
        with r2:
          top5 = p_means.head(5).index
          min_v, max_v = p_means[trait_cols].min(), p_means[trait_cols].max()
          diff_v = max_v - min_v
          diff_v[diff_v == 0] = 1.0
          norm_r = ((p_means[trait_cols] - min_v) / diff_v).fillna(0)

          fig_radar = go.Figure()
          for g in top5:
            fig_radar.add_trace(
                go.Scatterpolar(
                    r=norm_r.loc[g].values,
                    theta=trait_cols,
                    fill="toself",
                    name=str(g),
                )
            )
          fig_radar.update_layout(
              polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
              title="Top 5 Multi-Trait Radar Profile",
          )
          st.plotly_chart(fig_radar, use_container_width=True)
      else:
        st.info("Select 2 or more traits in the sidebar for Multi-Trait Index.")

    # ====================================================
    # TAB 8: EXPORT MASTER REPORT
    # ====================================================
    with tab8:
      st.subheader("📥 Export Complete Analysis Report")
      buf = io.BytesIO()
      with pd.ExcelWriter(buf, engine="xlsxwriter") as writer:
        clean_df.to_excel(writer, sheet_name="Clean_Data", index=False)
        entry_stats.to_excel(writer, sheet_name="Trial_BLUP_Ranking", index=False)
        if "gca_female" in locals():
          gca_female.to_excel(writer, sheet_name="Female_GCA_EBV", index=False)
          gca_male.to_excel(writer, sheet_name="Male_GCA_EBV", index=False)
          cross_df.to_excel(writer, sheet_name="SCA_Crosses", index=False)
        if "pred_cross_df" in locals():
          pred_cross_df.to_excel(
              writer, sheet_name="InSilico_Crosses", index=False
          )
        if "cluster_df" in locals():
          cluster_df.to_excel(writer, sheet_name="Clusters", index=False)
        if "p_means" in locals():
          p_means.to_excel(writer, sheet_name="Selection_Index", index=True)

      st.download_button(
          label="📥 Download Master Excel Report (.xlsx)",
          data=buf.getvalue(),
          file_name="AllInOne_Predictive_Breeding_Report.xlsx",
          mime="application/vnd.ms-excel",
      )

  except Exception as err:
    st.error(f"❌ Error executing analysis: {err}")

else:
  st.info(
      "👈 Upload your Excel/CSV file in the sidebar (or download one of the"
      " ready-to-use templates)."
  )
