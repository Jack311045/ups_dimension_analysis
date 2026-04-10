import pandas as pd
import numpy as np

from src.load_data import (
    load_and_engineer, attach_states, assign_weight_bands,
    build_weight_changed, extract_zip3,
)
from src.zone_lookup import attach_zones
from src.analysis import (
    run_dimension_correlations, run_weight_correlations,
    run_weight_change_analysis, run_weight_band_stats,
    run_shipping_chi_square, run_origin_state_analysis,
    run_zip3_anova, run_dest_outlier_analysis,
    run_dest_avg_change, run_dest_volume_analysis,
    run_zone_analysis, run_zone_changed_pct,
    run_surcharge_analysis, run_weight_surcharge,
    run_irregular_analysis, run_outlier_analysis,
    classify_shapes, run_regression,
)
from src.visualize import (
    plot_dest_outliers, plot_dest_avg_change, plot_dest_volume,
    plot_zone_histograms, plot_length_bucket_histograms,
    plot_volume_bucket_histograms, plot_distribution,
    plot_surcharge_histograms, plot_surcharge_buckets,
    plot_weight_surcharge_histograms, plot_outlier_boxplots,
    plot_shape_stats,
)

pd.set_option("display.max_rows", None)
pd.set_option("display.width", None)
pd.set_option("display.max_columns", None)
pd.set_option("display.max_colwidth", None)


def main():
    ## ── 1. load data + feature engineering ────────────────────
    print("Loading data...")
    full, no_drop = load_and_engineer()
    print(f"Rows after filtering: {len(full):,}")
    print(full.head())

    ## build weight-changed subset (removes rounding artefacts)
    df_w = build_weight_changed(no_drop)

    ## ── 2. weight-change analysis ─────────────────────────────
    print("\n" + "=" * 60)
    print("WEIGHT-CHANGE ANALYSIS")
    print("=" * 60)
    run_weight_change_analysis(df_w)

    ## ── 3. dimension pair correlations ────────────────────────
    print("\n" + "=" * 60)
    print("DIMENSION PAIR CORRELATIONS")
    print("=" * 60)
    run_dimension_correlations(full)

    ## ── 4. weight vs dimension-change correlations ────────────
    run_weight_correlations(full)

    ## ── 5. weight band descriptive stats ──────────────────────
    full = assign_weight_bands(full)
    run_weight_band_stats(full)

    ## ── 6. shipping methods chi-square ────────────────────────
    print("\n" + "=" * 60)
    print("SHIPPING METHODS CHI-SQUARE")
    print("=" * 60)
    run_shipping_chi_square(full)

    ## ── 7. geographic analysis (state + ZIP-3) ────────────────
    print("\n" + "=" * 60)
    print("GEOGRAPHIC ANALYSIS")
    print("=" * 60)
    full, map_df = attach_states(full)
    run_origin_state_analysis(full)
    run_zip3_anova(full)

    ## ── 8. destination state analysis ─────────────────────────
    print("\n" + "=" * 60)
    print("DESTINATION STATE ANALYSIS")
    print("=" * 60)
    outlier_summary, full_temp = run_dest_outlier_analysis(full)
    plot_dest_outliers(outlier_summary)

    dest_avg = run_dest_avg_change(full_temp)
    plot_dest_avg_change(dest_avg)

    dest_extra = run_dest_volume_analysis(full_temp)
    plot_dest_volume(dest_extra)

    ## ── 9. UPS zone analysis ──────────────────────────────────
    print("\n" + "=" * 60)
    print("UPS ZONE ANALYSIS")
    print("=" * 60)
    sample = full.dropna()
    sample = attach_zones(sample)
    sample_z = sample.dropna(subset=["zone_digit"]).copy()

    run_zone_analysis(sample_z)
    plot_zone_histograms(sample_z)

    ## zone analysis for weight-changed subset
    df_w["zip3_origin"] = df_w["fromAddress"].apply(extract_zip3)
    df_w["zip3_des"] = df_w["toAddress"].apply(extract_zip3)
    df_w = attach_zones(df_w)
    sample_w = df_w.dropna(subset=["zone_digit"]).copy()

    ## no_drop zone attach for % changed calculation
    no_drop["zip3_origin"] = no_drop["fromAddress"].apply(extract_zip3)
    no_drop["zip3_des"] = no_drop["toAddress"].apply(extract_zip3)
    no_drop = attach_zones(no_drop)
    no_drop_z = no_drop.dropna(subset=["zone_digit"]).copy()

    run_zone_changed_pct(no_drop_z, sample_z)

    ## ── 10. length + volume bucket histograms ─────────────────
    print("\n" + "=" * 60)
    print("LENGTH & VOLUME BUCKET ANALYSIS")
    print("=" * 60)
    plot_length_bucket_histograms(sample_z.copy())
    plot_distribution(full["length_before"], "length_before", "length_before (in)")

    plot_volume_bucket_histograms(full.copy())
    dims = ["length_before", "width_before", "height_before"]
    full["vol_before"] = full[dims].prod(axis=1)
    plot_distribution(full["vol_before"], "vol_before", "vol_before (in³)")

    ## ── 11. surcharge threshold analysis ──────────────────────
    print("\n" + "=" * 60)
    print("SURCHARGE THRESHOLD ANALYSIS")
    print("=" * 60)
    full, hit_masks = run_surcharge_analysis(full)
    plot_surcharge_histograms(full)
    plot_surcharge_buckets(full, hit_masks)

    ## weight surcharges
    df_w = run_weight_surcharge(df_w)
    plot_weight_surcharge_histograms(df_w)

    ## ── 12. irregular changes ─────────────────────────────────
    print("\n" + "=" * 60)
    print("IRREGULAR CHANGES")
    print("=" * 60)
    run_irregular_analysis(full)

    ## ── 13. outlier analysis ──────────────────────────────────
    print("\n" + "=" * 60)
    print("OUTLIER ANALYSIS")
    print("=" * 60)
    full, hi = run_outlier_analysis(full)
    plot_outlier_boxplots(full, hi)

    ## ── 14. shape classification ──────────────────────────────
    print("\n" + "=" * 60)
    print("SHAPE CLASSIFICATION")
    print("=" * 60)

    ## classify violators
    violators = full[
        full["cross_additional"] | full["cross_oversize"] | full["cross_unauth"]
    ].copy()
    print("\n--- Surcharge violators ---")
    classify_shapes(violators)

    ## classify all
    print("\n--- All parcels ---")
    full = classify_shapes(full)
    plot_shape_stats(full)

    ## ── 15. OLS regression ────────────────────────────────────
    print("\n" + "=" * 60)
    print("OLS REGRESSION")
    print("=" * 60)
    run_regression(full)

    print("\n✓ Analysis complete.")


if __name__ == "__main__":
    main()
