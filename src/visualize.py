import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import (
    LENGTH_BINS, LENGTH_LABELS, VOL_BINS, VOL_LABELS,
    AH_LEN, AH_LG, OS_LEN, OS_LG, UA_LEN, UA_LG,
    AH_WEIGHT, OS_WEIGHT, UA_WEIGHT,
)


## ── destination state outlier bar chart ───────────────────────
def plot_dest_outliers(summary):
    summary_plot = summary.sort_values("pct_outliers", ascending=False)
    plt.figure(figsize=(12, 4))
    sns.barplot(x=summary_plot.index, y=summary_plot["pct_outliers"], color="#4c72b0")
    plt.ylabel("% outlier rows")
    plt.xlabel("Destination state")
    plt.title("Share of large-dimension outliers (|ΔLength|, |ΔWidth|, |ΔHeight| > 5 in)")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.show()


## ── destination avg change bar plots ──────────────────────────
def plot_dest_avg_change(dest_avg):
    big_dest = dest_avg[dest_avg["n_packages"] >= 1000].copy()
    big_dest = big_dest.sort_values("avg_Δlength", ascending=False)
    states = big_dest.index.tolist()

    plt.figure(figsize=(10, 4))
    sns.barplot(x=states, y=big_dest["avg_Δlength"], color="#4c72b0")
    plt.ylabel("Average ΔLength (in)")
    plt.xlabel("Destination state")
    plt.title("Average ΔLength by destination state (≥1 000 parcels)")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(10, 4))
    sns.barplot(x=states, y=big_dest["avg_ΔLg"], color="#55a868")
    plt.ylabel("Average Δ(L + G) (in)")
    plt.xlabel("Destination state")
    plt.title("Average Δ(L + G) by destination state (≥1 000 parcels)")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.show()


## ── destination volume change bar plots ───────────────────────
def plot_dest_volume(dest_extra):
    big_dest = dest_extra[dest_extra["n_packages"] >= 1000].copy()
    big_dest = big_dest.sort_values("avg_Δwidth", ascending=False)
    states = big_dest.index.tolist()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharex=True)
    axes = axes.ravel()

    sns.barplot(x=states, y=big_dest["avg_Δwidth"],  color="#4c72b0", ax=axes[0])
    axes[0].set_ylabel("Avg ΔWidth (in)")
    axes[0].set_title("ΔWidth")

    sns.barplot(x=states, y=big_dest["avg_Δheight"], color="#55a868", ax=axes[1])
    axes[1].set_ylabel("Avg ΔHeight (in)")
    axes[1].set_title("ΔHeight")

    sns.barplot(x=states, y=big_dest["avg_Δvolume"], color="#c44e52", ax=axes[2])
    axes[2].set_ylabel("Avg ΔVolume (in³)")
    axes[2].set_title("ΔVolume")

    for ax in axes:
        ax.set_xlabel("Destination state")
        ax.tick_params(axis="x", rotation=45)

    fig.suptitle("Mean dimensional change by destination state (≥1 000 parcels)")
    fig.tight_layout()
    plt.show()


## ── zone histograms ──────────────────────────────────────────
def plot_zone_histograms(sample_z):
    metrics = ["length_change", "width_change", "height_change", "weight_change"]
    zones = sorted(sample_z["zone_digit"].dropna().unique())

    for metric in metrics:
        for z in zones:
            data = sample_z.loc[sample_z["zone_digit"] == z, metric].dropna()
            data = data[(data >= -10) & (data <= 10)]
            if data.empty:
                continue
            plt.figure(figsize=(6, 4))
            sns.histplot(data, bins=100, kde=False)
            plt.axvline(0, color="red", linewidth=1)
            plt.xlim(-10, 10)
            plt.title(f"Zone-{int(z)} Δ{metric} distribution")
            plt.xlabel(metric)
            plt.ylabel("Count")
            plt.tight_layout()
            plt.show()


## ── generic bucket histogram (counts + percentage) ────────────
def _bucket_histograms(df, bin_col, bin_labels, metrics, title_prefix,
                       clip_lo=-10, clip_hi=10, bin_n=40):
    ## count histograms
    max_y = 0
    for m in metrics:
        for b in bin_labels:
            counts, _ = np.histogram(
                df.loc[df[bin_col] == b, m].clip(clip_lo, clip_hi).dropna(),
                bins=bin_n, range=(clip_lo, clip_hi),
            )
            max_y = max(max_y, counts.max())

    for m in metrics:
        for b in bin_labels:
            data = df.loc[df[bin_col] == b, m].dropna()
            data = data[(data >= clip_lo) & (data <= clip_hi)]
            if data.empty:
                continue
            plt.figure(figsize=(6, 4))
            sns.histplot(data, bins=bin_n, kde=False)
            plt.axvline(0, color="red", lw=1)
            plt.xlim(clip_lo, clip_hi)
            plt.ylim(0, max_y)
            plt.title(f"{title_prefix} {b}  –  Δ{m} (counts)")
            plt.xlabel(m)
            plt.ylabel("Count")
            plt.tight_layout()
            plt.show()

    ## percentage histograms
    max_pct_y = 0
    pct_hists = {}
    for m in metrics:
        for b in bin_labels:
            bucket_all = df.loc[df[bin_col] == b, m].dropna()
            bucket_clip = bucket_all[(bucket_all >= clip_lo) & (bucket_all <= clip_hi)]
            if bucket_all.empty:
                continue
            hist, edges = np.histogram(bucket_clip, bins=bin_n, range=(clip_lo, clip_hi))
            pct_hist = hist / len(bucket_all) * 100
            pct_hists[(m, b)] = (pct_hist, edges)
            max_pct_y = max(max_pct_y, pct_hist.max())

    for m, b in pct_hists:
        pct, edges = pct_hists[(m, b)]
        if pct.sum() == 0:
            continue
        plt.figure(figsize=(6, 4))
        plt.bar(
            (edges[:-1] + edges[1:]) / 2, pct,
            width=(edges[1] - edges[0]), align="center", color="#4c72b0",
        )
        plt.axvline(0, color="red", lw=1)
        plt.xlim(clip_lo, clip_hi)
        plt.ylim(0, max_pct_y)
        plt.title(f"{title_prefix} {b}  –  Δ{m} (% of bucket)")
        plt.xlabel(m)
        plt.ylabel("Percent of bucket")
        plt.tight_layout()
        plt.show()


## ── length-bucket histograms ──────────────────────────────────
def plot_length_bucket_histograms(sample_z):
    sample_z["len_bin"] = pd.cut(
        sample_z["length_before"], bins=LENGTH_BINS, labels=LENGTH_LABELS, right=False,
    )
    metrics = ["length_change", "width_change", "height_change", "ΔL+G"]

    desc = sample_z.groupby("len_bin")[metrics].describe(
        percentiles=[i / 100 for i in range(10, 100, 10)]
    ).round(2)
    print(desc)
    print("\nRow counts per length bucket:")
    print(sample_z["len_bin"].value_counts().sort_index())

    _bucket_histograms(sample_z, "len_bin", LENGTH_LABELS, metrics, "Len")


## ── volume-bucket histograms ──────────────────────────────────
def plot_volume_bucket_histograms(full):
    dims = ["length_before", "width_before", "height_before"]
    full["vol_before"] = full[dims].prod(axis=1)

    full["vol_bin"] = pd.cut(
        full["vol_before"], bins=VOL_BINS, labels=VOL_LABELS, right=False,
    )
    metrics = ["length_change", "width_change", "height_change", "ΔL+G"]

    desc = full.groupby("vol_bin")[metrics].describe(
        percentiles=[i / 100 for i in range(10, 100, 10)]
    ).round(2)
    print(desc)
    print("\nRow counts per volume bucket:")
    print(full["vol_bin"].value_counts().sort_index())

    _bucket_histograms(full, "vol_bin", VOL_LABELS, metrics, "Vol")


## ── distribution snapshots ────────────────────────────────────
def plot_distribution(series, title, xlabel):
    pct_grid = [0, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100]
    desc = series.describe(percentiles=[p / 100 for p in pct_grid]).round(2)
    print(f"\n=== {title} – distribution snapshot ===")
    print(desc)

    plt.figure(figsize=(8, 4))
    sns.histplot(series, bins=100, kde=True, color="#4c72b0")
    plt.xlabel(xlabel)
    plt.ylabel("Count")
    plt.title(f"Distribution of {title}")
    plt.tight_layout()
    plt.show()


## ── surcharge "before" dimension histograms ───────────────────
def plot_surcharge_histograms(full):
    limits_map = {
        "Crossed ADDITIONAL-HANDLING": (AH_LEN, AH_LG),
        "Crossed OVERSIZE":           (OS_LEN, OS_LG),
        "Crossed UNAUTHORIZED":       (UA_LEN, UA_LG),
    }
    for title, mask_col in [
        ("Crossed ADDITIONAL-HANDLING", "cross_additional"),
        ("Crossed OVERSIZE",           "cross_oversize"),
        ("Crossed UNAUTHORIZED",       "cross_unauth"),
    ]:
        sub = full.loc[
            full[mask_col],
            ["length_before", "width_before", "height_before", "girth_before", "LG_before"],
        ]
        print(f"\n Distribution of BEFORE dimensions — {title} (n = {len(sub)}) ")
        print(sub.describe().round(2))

        len_lim, lg_lim = limits_map[title]
        axes = sub.hist(figsize=(8, 6), bins=20)
        for ax in axes.ravel():
            ax.set_xlabel("Inches")
            ax.set_ylabel("Count")
            if ax.get_title() == "length_before":
                ax.axvline(len_lim, color="red", linestyle="--", linewidth=1)
            if ax.get_title() == "LG_before":
                ax.axvline(lg_lim, color="red", linestyle="--", linewidth=1)

        plt.suptitle(f"{title}: histograms of BEFORE dimensions")
        plt.tight_layout()
        plt.show()


## ── bucket_plot: % of parcels crossing a threshold by bucket ──
def bucket_plot(df, base_col, cross_mask, title, bin_size=3, max_val=None):
    temp = df[cross_mask]
    vals = df[base_col]
    if max_val is None:
        max_val = np.floor(temp[base_col].max())

    bins = np.arange(np.floor(temp[base_col].min()), max_val + bin_size, bin_size)
    labels = bins[:-1] + bin_size / 2

    df = df.copy()
    df["bin"] = pd.cut(vals, bins=bins, labels=labels, right=False)

    totals = df.groupby("bin").size()
    crossed = df[cross_mask].groupby("bin").size()
    tbl = (
        pd.concat([totals, crossed], axis=1, keys=["total", "crossed"])
          .fillna(0).astype(int)
    )
    tbl["pct"] = tbl["crossed"] / tbl["total"] * 100

    print(f"\n### {title}  –  bucket counts ###")
    print(tbl[["total", "crossed"]].astype(int))

    plt.figure(figsize=(7, 4))
    sns.lineplot(x=tbl.index.astype(float), y=tbl["pct"], marker="o")
    plt.xlabel(f"{base_col} bucket mid-point (in)")
    plt.ylabel("% crossing")
    plt.title(title)
    plt.ylim(0)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()
    return tbl


## ── surcharge bucket plots (length + L+G) ────────────────────
def plot_surcharge_buckets(full, hit_masks):
    bucket_plot(full, "length_before", hit_masks["ah_len"],
                "Additional-Handling – length", bin_size=3, max_val=AH_LEN)
    bucket_plot(full, "length_before", hit_masks["os_len"],
                "Oversize – length", bin_size=3, max_val=OS_LEN)
    bucket_plot(full, "length_before", hit_masks["ua_len"],
                "Unauthorized – length", bin_size=3, max_val=UA_LEN)

    bucket_plot(full, "LG_before", hit_masks["ah_gir"],
                "Additional-Handling – L+G", bin_size=3, max_val=AH_LG)
    bucket_plot(full, "LG_before", hit_masks["os_gir"],
                "Oversize – L+G", bin_size=3, max_val=OS_LG)
    bucket_plot(full, "LG_before", hit_masks["ua_gir"],
                "Unauthorized – L+G", bin_size=3, max_val=UA_LG)

    ## combined
    lg_mask = hit_masks["ah_gir"] | hit_masks["os_gir"] | hit_masks["ua_gir"]
    len_mask = hit_masks["ah_len"] | hit_masks["os_len"] | hit_masks["ua_len"]
    bucket_plot(full, "LG_before", lg_mask, "All rules – length + girth", bin_size=3)
    bucket_plot(full, "length_before", len_mask, "All rules – length", bin_size=3)


## ── weight surcharge histograms ───────────────────────────────
def plot_weight_surcharge_histograms(df_w):
    for mask_col, title, limit in [
        ("cross_w_add", "Crossed ADDITIONAL-HANDLING (Weight)", AH_WEIGHT),
        ("cross_w_os",  "Crossed OVERSIZE (Weight)",           OS_WEIGHT),
        ("cross_w_ua",  "Crossed UNAUTHORIZED (Weight)",       UA_WEIGHT),
    ]:
        sub = df_w.loc[df_w[mask_col], ["weight_before"]]
        print(f"\nDistribution of BEFORE weight — {title} (n = {len(sub)})")
        print(sub.describe().round(2))

        ax = sub.hist(bins=20, figsize=(6, 4)).ravel()[0]
        ax.axvline(limit, color="red", ls="--", lw=1)
        ax.set_xlabel("Weight (lb)")
        ax.set_ylabel("Count")
        plt.title(f"{title}: histogram of BEFORE weight")
        plt.tight_layout()
        plt.show()


## ── outlier box plots ─────────────────────────────────────────
def plot_outlier_boxplots(full, hi):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    axes = axes.ravel()
    for ax, m in zip(axes, ["length_change", "width_change", "height_change", "weight_change"]):
        sns.boxplot(x=full[m], ax=ax, showfliers=True, color="#1f1e33")
        ax.set_title(m)
        ax.set_xlabel("Change (inches or pounds)")
    plt.suptitle("Box-plots of dimension / weight change with IQR outliers")
    plt.tight_layout()
    plt.show()

    cols = ["ΔL+G", "length_change", "width_change", "height_change"]
    pcts = [i / 100 for i in range(10, 100, 10)]
    desc = hi[cols].describe(percentiles=pcts).T.round(2)
    order = ["mean"] + [f"{int(p * 100)}%" for p in pcts]
    print("\n=== Mean & 10–90 % percentiles (inches) ===")
    print(desc[order])

    plt.figure(figsize=(10, 4))
    sns.boxplot(data=hi[cols], orient="h", showfliers=True, color="#1f1e33")
    plt.title("ΔDimension distributions (box-plot with outliers)")
    plt.xlabel("Change (inches)")
    plt.tight_layout()
    plt.show()


## ── shape stats ───────────────────────────────────────────────
def plot_shape_stats(full):
    metrics = ["ΔL+G", "length_change"]
    print("\n=== Change statistics by shape class ===")
    for shp in ["long-thin", "flat / slab", "box-like"]:
        sub = full.loc[full["shape"] == shp, metrics]
        print(f"\n--- {shp}  (n = {len(sub)}) ---")
        print(sub.describe().round(2))
