import pandas as pd
import numpy as np
import re
from src.config import (
    NOV_FILE, DEC_FILE, MAPPING_FILE, SHEET,
    RENAME_MAP, KEEP_COLS, WEIGHT_BANDS,
)


## flatten multi-level column headers into a single string
def flatten(midx):
    parts = [str(p) for p in midx if p and not pd.isna(p)]
    return "_".join(parts)


## load a single monthly xlsx file
def load_one(path):
    raw = pd.read_excel(path, sheet_name=SHEET, header=[0, 1], engine="openpyxl")
    raw.columns = [flatten(c) for c in raw.columns]
    df = raw.rename(columns=RENAME_MAP)
    df = df[KEEP_COLS]
    return df


## sort each row's L/W/H so length >= width >= height
def normalise_dims(row):
    dims_b = sorted(
        [row["length_before"], row["width_before"], row["height_before"]],
        reverse=True,
    )
    row["length_before"], row["width_before"], row["height_before"] = dims_b

    dims_a = sorted(
        [row["length_after"], row["width_after"], row["height_after"]],
        reverse=True,
    )
    row["length_after"], row["width_after"], row["height_after"] = dims_a
    return row


## return the first 3 digits of a zipcode, return None if not found
def extract_zip3(addr):
    if pd.isna(addr):
        return None
    digits = re.sub(r"\D", "", str(addr))
    if len(digits) < 3:
        return None
    return digits.zfill(5)[:3]


## ── main loader: returns (full, no_drop) ──────────────────────
def load_and_engineer():
    ## load both months and combine
    df_nov = load_one(NOV_FILE)
    df_dec = load_one(DEC_FILE)
    full = pd.concat([df_nov, df_dec], ignore_index=True)

    ## normalise dimensions
    full = full.apply(normalise_dims, axis=1)

    ## calculating change in girth and length
    full["girth_before"] = 2 * (full["width_before"] + full["height_before"])
    full["girth_after_new"] = 2 * (full["width_after"] + full["height_after"])

    full["girth_after"] = full["girth_after_new"] - full["girth_before"]
    full["length_after_new"] = full["length_after"]
    full["length_after"] = full["length_after_new"] - full["length_before"]

    full["LG_before"] = full["length_before"] + full["girth_before"]
    full["LG_after_new"] = full["length_after_new"] + full["girth_after_new"]
    full["ΔL+G"] = full["LG_after_new"] - full["LG_before"]

    full["length_change"] = full["length_after"]
    full["width_change"] = full["width_after"] - full["width_before"]
    full["height_change"] = full["height_after"] - full["height_before"]
    full["girth_change"] = full["girth_after"]
    full["weight_change"] = full["weight_after"] - full["weight_before"]

    ## save a copy before dropping unchanged rows
    no_drop = full.copy()

    ## remove rows where dims didn't change (no new measurement)
    unchanged = (
        (np.floor(full["length_before"]) == np.floor(full["length_after_new"]))
        & (np.floor(full["width_before"]) == np.floor(full["width_after"]))
        & (np.floor(full["height_before"]) == np.floor(full["height_after"]))
    )
    full = full.loc[~unchanged].reset_index(drop=True)
    full = full.dropna()

    return full, no_drop


## ── attach origin / destination state via ZIP-3 mapping ───────
def attach_states(full):
    map_df = (
        pd.read_excel(MAPPING_FILE, sheet_name=0, engine="openpyxl")
          .loc[:, ["ZIP", "DESTINATION_STATE"]]
          .rename(columns={"ZIP": "zip3", "DESTINATION_STATE": "state"})
          .assign(zip3=lambda d: d["zip3"].astype(str).str.zfill(3))
          .drop_duplicates("zip3")
    )

    full["zip3_origin"] = full["fromAddress"].apply(extract_zip3)
    full["zip3_des"] = full["toAddress"].apply(extract_zip3)
    full = full.dropna()

    ## merge origin state
    full = full.drop(columns=["state"], errors="ignore")
    full = (
        full.merge(map_df, how="left", left_on="zip3_origin", right_on="zip3")
            .drop(columns=["zip3"])
    )

    ## merge destination state
    dest_map = map_df.rename(columns={"state": "dest_state"})
    full = (
        full.merge(dest_map, how="left", left_on="zip3_des", right_on="zip3")
            .drop(columns=["zip3"])
    )

    return full, map_df


## ── assign weight bands ──────────────────────────────────────
def assign_weight_bands(full):
    wcol = "weight_before"
    conditions = WEIGHT_BANDS["conditions_fn"](full[wcol])
    labels = WEIGHT_BANDS["labels"]
    full["weight_band"] = np.select(conditions, labels, default=np.nan)
    return full


## ── build df_w: rows where weight truly changed (not rounding) ──
def build_weight_changed(no_drop):
    dec_part = no_drop["weight_before"] - np.floor(no_drop["weight_before"])
    expected_rounded = np.where(
        dec_part < 0.1,
        np.floor(no_drop["weight_before"]) + 0.1,
        np.floor(no_drop["weight_before"]),
    )
    mask_changed = (
        (np.abs(no_drop["weight_after"] - expected_rounded) > 1e-6)
        & (np.abs(no_drop["weight_change"]) > 1e-6)
    )
    df_w = no_drop.loc[mask_changed].copy()
    return df_w
