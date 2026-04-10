import pandas as pd
import numpy as np
from pathlib import Path
from src.config import ZONE_DIR

## stores a specific rate chart to avoid reloading
chart_cache = {}


## load a specific UPS zone chart from the .xls files
def load_chart(origin_zip3):
    origin_zip3 = str(origin_zip3).zfill(3)
    if origin_zip3 in chart_cache:
        return chart_cache[origin_zip3]

    file_path = Path(ZONE_DIR) / f"{origin_zip3}.xls"
    if not file_path.exists():
        print(f"[WARN] zone file {file_path} not found")
        chart_cache[origin_zip3] = None
        return None

    ## read the whole sheet without header first
    tmp = pd.read_excel(file_path)

    ## find the header row (col 0 should contain 'Dest. ZIP' text)
    header_row = tmp.index[
        tmp.iloc[:, 0].astype(str).str.contains("Dest", na=False)
    ].tolist()
    if not header_row:
        print(f"[WARN] header not found in {file_path}")
        chart_cache[origin_zip3] = None
        return None
    header_row = header_row[0]

    df = tmp.iloc[header_row + 1 :, [0, 1]].copy()
    df.columns = ["dest", "ground"]
    df = (
        df.dropna(subset=["dest", "ground"])
          .assign(
              dest=lambda d: d["dest"].astype(str).str.zfill(3),
              ground_last_digit=lambda d:
                  d["ground"].astype(str).str.strip().str[-1].astype(int),
          )[["dest", "ground_last_digit"]]
          .set_index("dest")
    )

    chart_cache[origin_zip3] = df
    return df


## look up a single origin→destination zone digit
def lookup_zone(o3, d3):
    chart = load_chart(o3)
    if chart is None or d3 not in chart.index:
        return np.nan
    return chart.at[d3, "ground_last_digit"]


## attach zone_digit column to a dataframe that has zip3_origin + zip3_des
def attach_zones(df):
    df = df.copy()
    df["zone_digit"] = [
        lookup_zone(o, d)
        for o, d in zip(df["zip3_origin"], df["zip3_des"])
    ]
    return df
