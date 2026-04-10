# UPS Shipping Dimension Analysis

Analysis of how package dimensions change during shipping, and how those changes can trigger UPS surcharges (Additional Handling, Oversize, Unauthorized).

## What This Does

- **Loads** monthly shipping data (Nov & Dec 2024) with before/after package dimensions
- **Engineers features** like girth, L+G, and dimension changes
- **Correlations** between original dimensions and how much they change in transit
- **Chi-square tests** for whether shipping method affects dimension changes
- **Geographic analysis** of dimension changes by origin/destination state and ZIP-3
- **UPS zone analysis** using zone charts to check whether shipping distance correlates with dimension changes
- **Surcharge threshold analysis**: which packages crossed Additional Handling (48 in / L+G 105), Oversize (96 in / L+G 130), or Unauthorized (108 in / L+G 165) limits
- **Weight-based surcharge crossings** at 50 lb, 90 lb, 150 lb thresholds
- **Outlier detection** using IQR rule + percentage-change filters
- **Shape classification** (long-thin, flat/slab, box-like) and whether shape predicts surcharge crossing
- **OLS regression** of dimension changes on original dimensions

## Project Structure

```
ups-dimension-analysis/
├── main.py                 # runs the full analysis pipeline
├── requirements.txt
├── .gitignore
├── data/                   # place your data files here (not tracked)
│   ├── 2024.11.xlsx
│   ├── 2024.12.xlsx
│   ├── mapping.xlsx
│   └── ups_zones/          # folder of per-origin zone .xls files
└── src/
    ├── __init__.py
    ├── config.py            # file paths, thresholds, constants
    ├── load_data.py         # data loading, cleaning, feature engineering
    ├── zone_lookup.py       # UPS zone chart parsing + lookup
    ├── analysis.py          # all statistical analyses
    └── visualize.py         # all plotting functions
```

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Place your data files in the `data/` folder:
   - `2024.11.xlsx` and `2024.12.xlsx` (monthly shipping data with Chinese multi-level headers)
   - `mapping.xlsx` (ZIP-3 → state mapping)
   - `ups_zones/` folder containing per-origin zone chart `.xls` files (e.g. `992.xls`)

3. Run:
```bash
python main.py
```

## Data Format

The input xlsx files have two-level headers in Chinese. The loader flattens and renames them:

| Original (Chinese)         | Renamed               |
|----------------------------|-----------------------|
| 系统尺寸 → 长              | `length_before`       |
| 系统尺寸 → 宽              | `width_before`        |
| 系统尺寸 → 高              | `height_before`       |
| 账单尺寸 → 长              | `length_after`        |
| 账单尺寸 → 宽              | `width_after`         |
| 账单尺寸 → 高              | `height_after`        |
| 物流商                     | `shipping_methods`    |
| 发货邮编                   | `fromAddress`         |
| 收货邮编                   | `toAddress`           |
| 系统尺寸 → 实重            | `weight_before`       |
| 账单尺寸 → 实重            | `weight_after`        |

## Dependencies

- pandas, numpy, scipy, matplotlib, seaborn, statsmodels, openpyxl, xlrd
