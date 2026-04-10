import pandas as pd
import numpy as np
from scipy import stats
from scipy.stats import chi2_contingency
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

from src.config import (
    AH_LEN, AH_WID, AH_LG, OS_LEN, OS_LG, UA_LEN, UA_LG,
    AH_WEIGHT, OS_WEIGHT, UA_WEIGHT,
    BIG_STATES, MIN_ROWS_PER_ZIP,
)


## ── Part 1: correlation between before-dims and changes ───────
def run_dimension_correlations(full):
    pairs = {
        "lg_before vs L_after":  ("LG_before", "length_after"),
        "L_before vs LG_change": ("length_before", "ΔL+G"),
        "L_before vs L_after":   ("length_before", "length_after"),
        "LG_before vs LG_change":("LG_before", "ΔL+G"),
    }

    results = []
    for name, (x_col, y_col) in pairs.items():
        x, y = full[x_col], full[y_col]
        pearson_r, pearson_p = stats.pearsonr(x, y)
        spearman_r, spearman_p = stats.spearmanr(x, y)
        lr = stats.linregress(x, y)
        results.append({
            "Pair": name,
            "Pearson r": pearson_r,
            "Spearman ρ": spearman_r,
            "slope (Δy/Δx)": lr.slope,
            "intercept": lr.intercept,
            "R²": lr.rvalue ** 2,
            "std err": lr.stderr,
            "p-value": lr.pvalue,
        })

    print("\n=== Dimension pair correlations ===")
    for n in results:
        print(n)
    return results


## ── weight vs dimension-change correlations ───────────────────
def run_weight_correlations(full):
    delta_cols = ["length_change", "height_change", "width_change", "girth_change"]
    weight_cols = ["weight_before", "weight_after"]

    print("\n=== Descriptive statistics (inches) ===")
    print(full[delta_cols].describe().round(2))

    corr_rows = []
    for wcol in weight_cols:
        for dcol in delta_cols:
            pear_r, _ = stats.pearsonr(full[wcol], full[dcol])
            spear_r, _ = stats.spearmanr(full[wcol], full[dcol])
            corr_rows.append({
                "weight_col": wcol,
                "dimension": dcol,
                "Pearson_r": round(pear_r, 3),
                "Spearman_rho": round(spear_r, 3),
            })

    corr_df = pd.DataFrame(corr_rows)
    print("\n=== Weight vs. dimension-change correlations ===")
    print(corr_df.pivot(
        index="dimension",
        columns="weight_col",
        values=["Pearson_r", "Spearman_rho"],
    ))
    return corr_df


## ── weight-change vs dimension-change (rounding-filtered) ─────
def run_weight_change_analysis(df_w):
    targets = {"length_change": "length_change", "ΔL+G": "Δ(L+G)"}
    print(f"Rows analysed (weight truly changed): {len(df_w):,}\n")

    for col, label in targets.items():
        pear_r, pear_p = stats.pearsonr(df_w["weight_change"], df_w[col])
        spear_r, _ = stats.spearmanr(df_w["weight_change"], df_w[col])
        slope, _, _, p_slope, _ = stats.linregress(df_w["weight_change"], df_w[col])

        print(f"=== Δweight  vs  {label} ===")
        print(f" Pearson r  : {pear_r:.3f}  (p = {pear_p:.3g})")
        print(f" Spearman ρ : {spear_r:.3f}")
        print(f" Slope      : {slope:.3f}  {label} per 1-lb weight gain\n")

    pct = [i / 100 for i in range(10, 100, 10)]
    print("\n=== Descriptive statistics (lb) ===")
    print(df_w["weight_change"].describe(percentiles=pct).round(2))


## ── descriptive stats by weight band ──────────────────────────
def run_weight_band_stats(full):
    dims = ["length_change", "width_change", "height_change"]
    melt = (
        full.melt(
            id_vars="weight_band",
            value_vars=dims,
            var_name="dimension",
            value_name="delta",
        )
        .dropna(subset=["weight_band"])
    )

    band_stats = (
        melt.groupby(["weight_band", "dimension"])["delta"]
            .agg(["count", "mean", "std", "min", "max"])
            .round(2)
    )
    print("\n=== Descriptive stats of Δdimensions by weight band ===")
    print(band_stats)
    return band_stats


## ── Part 2: shipping methods chi-square ───────────────────────
def run_shipping_chi_square(full):
    for dep_col, label in [("length_after", "length"), ("girth_after", "girth")]:
        table = pd.crosstab(full["shipping_methods"], full[dep_col])
        chi2, p, dof, exp = chi2_contingency(table)

        n = table.values.sum()
        k = min(table.shape) - 1
        cramers_v = np.sqrt(chi2 / (n * k))

        effect = "small" if cramers_v < 0.1 else "medium" if cramers_v < 0.3 else "large"
        print(f"\n shipping methods vs change in {label} ")
        print(table)
        print(f"chi² = {chi2:.2f}  (dof={dof}),  p = {p:.4g}")
        print(f"Cramér's V = {cramers_v:.3f}  → {effect} effect\n")


## ── Part 3: geographic analysis by origin state ───────────────
def run_origin_state_analysis(full):
    missing = full["state"].isna().sum()
    print(f"Rows with no state match: {missing}")

    state_counts = full["state"].value_counts().sort_index()
    print("\nPackages by origin state:")
    print(state_counts)

    avg_change = (
        full.groupby("state", as_index=True)
            .agg(
                avg_Δlength=("length_after", "mean"),
                avg_Δgirth=("ΔL+G", "mean"),
                n_packages=("length_after", "size"),
            )
            .round(2)
    )

    pd.set_option("display.max_rows", None)
    pd.set_option("display.width", None)
    print(avg_change)
    return avg_change


## ── ANOVA by ZIP-3 within big states ──────────────────────────
def anova_by_zip3(df_state, metric):
    groups = df_state.groupby("zip3_origin")[metric]
    samples = [g for _, g in groups if len(g) >= MIN_ROWS_PER_ZIP]
    labels = [zip3 for zip3, g in groups if len(g) >= MIN_ROWS_PER_ZIP]

    if len(samples) < 2:
        return None, None

    F, p = stats.f_oneway(*samples)
    means = groups.mean().round(2).sort_values(ascending=False)
    return (F, p), means[labels]


def run_zip3_anova(full):
    metrics = ["length_change", "width_change", "height_change", "weight_change"]

    for st in BIG_STATES:
        df_state = full[full["state"] == st]
        print(f"\n########  {st}  (n = {len(df_state):,})  ########")

        for metric in metrics:
            result, means = anova_by_zip3(df_state, metric)

            print(f"\n--- {metric} by ZIP-3 (state = {st}) ---")
            if result is None:
                print("Not enough ZIP-3 cells with", MIN_ROWS_PER_ZIP, "rows.")
                continue

            F, p = result
            print("ANOVA  F = {:.2f} ,  p = {:.3g}".format(F, p))
            print("Mean change per ZIP-3:")
            print(means)


## ── destination state outlier analysis ────────────────────────
def run_dest_outlier_analysis(full):
    big_jump = (
        (full["length_change"].abs() > 5)
        | (full["width_change"].abs() > 5)
        | (full["height_change"].abs() > 5)
    )
    df_out = full.loc[big_jump].copy()

    totals_state = full.groupby("dest_state").size()
    outlier_state = df_out.groupby("dest_state").size()

    summary = (
        pd.concat([totals_state, outlier_state], axis=1, keys=["total_rows", "outlier_rows"])
          .fillna(0).astype(int)
    )
    summary["pct_outliers"] = (summary["outlier_rows"] / summary["total_rows"] * 100).round(2)

    print("\n=== Dimension-change outliers by destination state ===")
    print(summary)

    ## filter out big jumps for clean destination analysis
    mask = (
        full["length_change"].between(-5, 5)
        & full["width_change"].between(-5, 5)
        & full["height_change"].between(-5, 5)
    )
    full_temp = full[mask].copy()
    return summary, full_temp


## ── destination state average changes ─────────────────────────
def run_dest_avg_change(full_temp):
    dest_avg = (
        full_temp.groupby("dest_state", as_index=True)
            .agg(
                avg_Δlength=("length_after", "mean"),
                avg_ΔLg=("ΔL+G", "mean"),
                n_packages=("length_after", "size"),
            )
            .round(2)
    )
    print("\nAverage change by destination state:")
    print(dest_avg)
    return dest_avg


## ── volume analysis by destination ────────────────────────────
def run_dest_volume_analysis(full_temp):
    full_temp["vol_after"] = (
        full_temp["length_after_new"] * full_temp["width_after"] * full_temp["height_after"]
    )
    full_temp["vol_before_new"] = (
        full_temp["length_before"] * full_temp["width_before"] * full_temp["height_before"]
    )
    full_temp["vol_change"] = full_temp["vol_after"] - full_temp["vol_before_new"]

    dest_extra = (
        full_temp.groupby("dest_state", as_index=True)
            .agg(
                avg_Δwidth=("width_change", "mean"),
                avg_Δheight=("height_change", "mean"),
                avg_Δvolume=("vol_change", "mean"),
                n_packages=("width_change", "size"),
            )
            .round(2)
    )
    return dest_extra


## ── zone-based descriptive stats ──────────────────────────────
def run_zone_analysis(sample_z):
    metrics = ["length_change", "width_change", "height_change", "weight_change", "ΔL+G"]
    pct = [i / 100 for i in range(10, 100, 10)]

    desc_by_zone = (
        sample_z.groupby("zone_digit")[metrics]
            .describe(percentiles=pct)
            .round(2)
    )
    print(desc_by_zone)

    print("\nMean Δlength / Δgirth per zone digit:")
    print(sample_z.groupby("zone_digit")[["length_after", "girth_after"]].mean().round(2))

    counts = sample_z.groupby("zone_digit").size().sort_index()
    print(counts)
    return desc_by_zone


## ── % of parcels re-measured by zone ──────────────────────────
def run_zone_changed_pct(no_drop_z, sample_z):
    total_cnt = no_drop_z["zone_digit"].value_counts().sort_index()
    changed_cnt = sample_z["zone_digit"].value_counts().sort_index()

    summary = (
        pd.concat([total_cnt, changed_cnt], axis=1, keys=["total", "changed"])
          .fillna(0).astype(int)
    )
    summary["pct_changed"] = (summary["changed"] / summary["total"] * 100).round(2)

    print("\n=== Zone-digit volume vs. % parcels re-measured ===")
    print(summary)
    return summary


## ── Part 5: surcharge threshold crossing (dimensions) ─────────
def run_surcharge_analysis(full):
    ah_before_ok = (
        (full["length_before"] <= AH_LEN)
        & (full["width_before"] <= AH_WID)
        & (full["length_before"] + full["girth_before"] <= AH_LG)
    )
    ah_after_hit = (
        (full["length_after_new"] > AH_LEN)
        | (full["width_after"] > AH_WID)
        | (full["length_after_new"] + full["girth_after_new"] > AH_LG)
    )

    os_before_ok = (
        (full["length_before"] <= OS_LEN)
        & (full["length_before"] + full["girth_before"] <= OS_LG)
    )
    os_after_hit = (
        (full["length_after_new"] > OS_LEN)
        | (full["length_after_new"] + full["girth_after_new"] > OS_LG)
    )

    ua_before_ok = (
        (full["length_before"] <= UA_LEN)
        & (full["length_before"] + full["girth_before"] <= UA_LG)
    )
    ua_after_hit = (
        (full["length_after_new"] > UA_LEN)
        | (full["length_after_new"] + full["girth_after_new"] > UA_LG)
    )

    full["cross_additional"] = ah_before_ok & ah_after_hit
    full["cross_oversize"]   = os_before_ok & os_after_hit
    full["cross_unauth"]     = ua_before_ok & ua_after_hit

    ## which specific dimension caused the crossing
    ah_len_hit = (full["length_before"] <= AH_LEN) & (full["length_after_new"] > AH_LEN)
    ah_wid_hit = (full["width_before"] <= AH_WID) & (full["width_after"] > AH_WID)
    ah_gir_hit = (
        ((full["length_before"] + full["girth_before"]) <= AH_LG)
        & ((full["length_after_new"] + full["girth_after_new"]) > AH_LG)
    )

    full["add_cross_type"] = np.select(
        [ah_len_hit, ah_wid_hit, ah_gir_hit],
        ["length", "width", "girth"],
        default=np.nan,
    )

    os_len_hit = (full["length_before"] <= OS_LEN) & (full["length_after_new"] > OS_LEN)
    os_gir_hit = (
        ((full["length_before"] + full["girth_before"]) <= OS_LG)
        & ((full["length_after_new"] + full["girth_after_new"]) > OS_LG)
    )

    full["os_cross_type"] = np.select(
        [os_len_hit, os_gir_hit],
        ["length", "girth"],
        default=np.nan,
    )

    ua_len_hit = (full["length_before"] <= UA_LEN) & (full["length_after_new"] > UA_LEN)
    ua_gir_hit = (
        ((full["length_before"] + full["girth_before"]) <= UA_LG)
        & ((full["length_after_new"] + full["girth_after_new"]) > UA_LG)
    )

    full["ua_cross_type"] = np.select(
        [ua_len_hit, ua_gir_hit],
        ["length", "girth"],
        default=np.nan,
    )

    ## summary table
    add_cnt = full["add_cross_type"].value_counts(dropna=True)
    os_cnt  = full["os_cross_type"].value_counts(dropna=True)
    ua_cnt  = full["ua_cross_type"].value_counts(dropna=True)

    summary = (
        pd.DataFrame({
            "Additional-Handling": add_cnt,
            "Oversize": os_cnt,
            "Unauthorized": ua_cnt,
        })
        .fillna(0).astype(int)
        .rename_axis("cross_type")
    )
    print("\n=== Surcharge crossing summary (dimension) ===")
    print(summary)

    ## pack the hit masks for plotting
    hit_masks = {
        "ah_len": ah_len_hit, "ah_gir": ah_gir_hit,
        "os_len": os_len_hit, "os_gir": os_gir_hit,
        "ua_len": ua_len_hit, "ua_gir": ua_gir_hit,
    }
    return full, hit_masks


## ── surcharge threshold crossing (weight) ─────────────────────
def run_weight_surcharge(df_w):
    add_before_ok = df_w["weight_before"] <= AH_WEIGHT
    add_after_hit = df_w["weight_after"] > AH_WEIGHT

    os_before_ok = df_w["weight_before"] <= OS_WEIGHT
    os_after_hit = df_w["weight_after"] > OS_WEIGHT

    ua_before_ok = df_w["weight_before"] <= UA_WEIGHT
    ua_after_hit = df_w["weight_after"] > UA_WEIGHT

    df_w["cross_w_add"] = add_before_ok & add_after_hit
    df_w["cross_w_os"]  = os_before_ok & os_after_hit
    df_w["cross_w_ua"]  = ua_before_ok & ua_after_hit

    df_w["weight_cross_type"] = np.select(
        [df_w["cross_w_add"], df_w["cross_w_os"], df_w["cross_w_ua"]],
        ["Additional-Handling", "Oversize", "Unauthorized"],
        default=np.nan,
    )

    w_cnt = df_w["weight_cross_type"].value_counts(dropna=True).rename_axis("rule")
    print("\nCount of weight-only surcharge triggers:")
    print(w_cnt)
    return df_w


## ── Part 6: irregular changes (multiples of 10) ──────────────
def run_irregular_analysis(full):
    irregular_mask = (
        (np.mod(np.abs(full["length_after"]), 10) == 0)
        | (np.mod(np.abs(full["girth_after"]), 10) == 0)
    )
    irregular = full.loc[irregular_mask].copy()

    state_counts = irregular["state"].value_counts(dropna=False).sort_index()
    total_state_counts = full["state"].value_counts(dropna=False).sort_index()

    zip_counts = irregular["zip3_origin"].value_counts(dropna=False).sort_index()
    total_zip_counts = full["zip3_origin"].value_counts(dropna=False).sort_index()

    irreg_per_state = (state_counts / total_state_counts * 100).round(2)
    irreg_per_zip = (zip_counts / total_zip_counts * 100).round(2)

    irreg_per_summary = (
        pd.DataFrame({
            "total_shipments_state": total_state_counts,
            "irreg_count_state": state_counts,
            "irreg_per_state": irreg_per_state,
        }).sort_values("irreg_per_state", ascending=False)
    )

    irreg_per_summary_zip = (
        pd.DataFrame({
            "total_shipments_zip": total_zip_counts,
            "irreg_count_zip": zip_counts,
            "irreg_per_zip": irreg_per_zip,
        }).sort_values("irreg_per_zip", ascending=False)
    )

    print("\n=== Irregular changes by state ===")
    print(irreg_per_summary)
    print("\n=== Irregular changes by ZIP-3 ===")
    print(irreg_per_summary_zip)
    return irreg_per_summary, irreg_per_summary_zip


## ── IQR outlier detection ─────────────────────────────────────
def iqr_outlier(series):
    q1, q3 = np.nanpercentile(series, [25, 75])
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    return (series < lower) | (series > upper)


def run_outlier_analysis(full):
    full["pct_length"] = (full["length_change"] / full["length_before"]).replace([np.inf, -np.inf], np.nan)
    full["pct_width"]  = (full["width_change"] / full["width_before"]).replace([np.inf, -np.inf], np.nan)
    full["pct_height"] = (full["height_change"] / full["height_before"]).replace([np.inf, -np.inf], np.nan)
    full["pct_weight"] = (full["weight_change"] / full["weight_before"]).replace([np.inf, -np.inf], np.nan)

    for col in ["length_change", "width_change", "height_change", "weight_change",
                "pct_length", "pct_width", "pct_height", "pct_weight"]:
        full[f"out_{col}"] = iqr_outlier(full[col])

    summary = pd.DataFrame({
        "metric": ["length_change", "width_change", "height_change", "weight_change"],
        "outlier_cnt": [
            full["out_length_change"].sum(),
            full["out_width_change"].sum(),
            full["out_height_change"].sum(),
            full["out_weight_change"].sum(),
        ],
    })
    summary["outlier_pct"] = (summary["outlier_cnt"] / len(full) * 100).round(2)

    print("\n=== Outlier counts based on IQR rule ===")
    print(summary)

    ## high-ratio subset
    mask_high = (
        (full["length_change"].abs() > 1) & (full["pct_length"].abs() > 0.20)
        | (full["width_change"].abs() > 1) & (full["pct_width"].abs() > 0.20)
        | (full["height_change"].abs() > 1) & (full["pct_height"].abs() > 0.20)
        | (full["weight_change"].abs() > 1) & (full["pct_weight"].abs() > 0.20)
    )
    hi = full.loc[mask_high].copy()
    return full, hi


## ── shape classification ──────────────────────────────────────
def classify_shapes(df):
    dims = ["length_before", "width_before", "height_before"]
    df["sum_LWH"] = df[dims].sum(axis=1)
    for d in dims:
        df[f"p_{d.split('_')[0]}"] = df[d] / df["sum_LWH"]

    p_cols = ["p_length", "p_width", "p_height"]
    P = df[p_cols].values
    max_p = P.max(axis=1)
    min_p = P.min(axis=1)

    shape = np.where(
        (max_p > 0.70) & (min_p < 0.15), "long-thin",
        np.where(
            (np.sort(P, axis=1)[:, 1] > 0.35) & (min_p < 0.20),
            "flat / slab",
            "box-like",
        ),
    )
    df["shape"] = shape

    shape_counts = df["shape"].value_counts().rename_axis("shape")
    shape_pct = (shape_counts / len(df) * 100).round(2)

    summary_per = pd.concat(
        [shape_counts, shape_pct], axis=1, keys=["parcel_count", "percent"]
    )
    print("\nshape distribution:")
    print(summary_per)
    return df


## ── OLS regression ────────────────────────────────────────────
def run_regression(full):
    X = full[["length_before", "width_before", "height_before"]]
    X_const = sm.add_constant(X)

    ## ΔLength model
    y_len = full["length_change"]
    model_len = sm.OLS(y_len, X_const).fit()
    print("\n=== Multiple regression: ΔLength ===")
    print(model_len.summary())

    vif = pd.DataFrame({
        "variable": X.columns,
        "VIF": [variance_inflation_factor(X.values, i) for i in range(X.shape[1])],
    }).round(2)
    print("\nVIF (predictor multicollinearity):")
    print(vif)

    ## Δ(L+G) model
    y_lg = full["ΔL+G"]
    model_lg = sm.OLS(y_lg, X_const).fit()
    print("\n=== Multiple regression: Δ(L + G) ===")
    print(model_lg.summary())

    return model_len, model_lg
