import numpy as np

## file paths — point these to wherever you put the raw data
NOV_FILE = "data/2024.11.xlsx"
DEC_FILE = "data/2024.12.xlsx"
MAPPING_FILE = "data/mapping.xlsx"
ZONE_DIR = "data/ups_zones"
SHEET = 0

## column rename map (Chinese multi-level headers → English)
RENAME_MAP = {
    "系统尺寸_长": "length_before",
    "系统尺寸_宽": "width_before",
    "系统尺寸_高": "height_before",
    "账单尺寸_长": "length_after",
    "账单尺寸_宽": "width_after",
    "账单尺寸_高": "height_after",
    "物流商_Unnamed: 0_level_1": "shipping_methods",
    "发货邮编_Unnamed: 11_level_1": "fromAddress",
    "收货邮编_Unnamed: 12_level_1": "toAddress",
    "系统尺寸_实重": "weight_before",
    "账单尺寸_实重": "weight_after",
}

## columns to keep after rename
KEEP_COLS = [
    "length_before", "width_before", "height_before",
    "length_after",  "width_after",  "height_after",
    "shipping_methods", "fromAddress", "toAddress",
    "weight_before", "weight_after",
]

## surcharge dimension thresholds
## Additional Handling: length > 48, width > 30, L+G > 105
## Oversize:            length > 96, L+G > 130
## Unauthorized:        length > 108, L+G > 165
AH_LEN = 48
AH_WID = 30
AH_LG  = 105

OS_LEN = 96
OS_LG  = 130

UA_LEN = 108
UA_LG  = 165

## surcharge weight thresholds (lb)
AH_WEIGHT = 50
OS_WEIGHT = 90
UA_WEIGHT = 150

## weight band edges
WEIGHT_BANDS = {
    "conditions_fn": lambda w: [
        w < 10,
        (w >= 10) & (w < 30),
        (w >= 30) & (w < 70),
        w >= 70,
    ],
    "labels": ["0–10 lb", "10–30 lb", "30–70 lb", "70+ lb"],
}

## length bucket edges for distribution analysis
LENGTH_BINS   = [0, 30, 40, 57, 72, np.inf]
LENGTH_LABELS = ["0-30", "30-40", "40-57", "57-72", "72+"]

## volume bucket edges (in³)
VOL_BINS   = [0, 6000, 11000, 18000, np.inf]
VOL_LABELS = ["0-6 k", "6-11 k", "11-18 k", "18 k+"]

## states with enough data for ZIP-3 ANOVA
BIG_STATES = ["CA", "GA", "NJ", "TX"]
MIN_ROWS_PER_ZIP = 100
