"""
data_processing.py
==================
Builds the EU ETS aviation dataset for the project
"Aviation allowance exposure" (IDSI 51003 - Climate Risks).

Pipeline (run top to bottom by `run()`):
    1. Download the official EU Union Registry extracts (skipped if already on disk)
    2. Load operators, yearly compliance data and account names
    3. Keep aircraft operators only (activity type 10) and attach airline names
    4. Clean: missing values, years 2012-2025, drop operators that never reported
    5. Map operators -> airline groups (manual file: manual/airline_groups.csv)
    6. Impute 2025 emissions for active operators not yet recorded in the registry
    7. Aggregate by group and year, save outputs to processed/
    8. Climate TRACE: read aviation CO2 by country (extracted folder or zip, if present)

Usage:
    from data_processing import run
    aviation, by_group = run()
"""

from pathlib import Path
import urllib.request
import zipfile

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Paths are relative to this file, so the code runs on any laptop.
# Expected layout:
#   <project folder>/
#   ├── data_processing.py      <- this file
#   ├── main.py
#   └── Data_aviation_allowance/
#       ├── raw/                <- downloaded automatically
#       │   └── climate_trace/by_country/DATA/*.csv   <- Climate TRACE (manual download)
#       ├── manual/airline_groups.csv
#       └── processed/          <- outputs
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "Data_aviation_allowance"
RAW_DIR = DATA_DIR / "raw"
MANUAL_DIR = DATA_DIR / "manual"
PROCESSED_DIR = DATA_DIR / "processed"

# Official daily extracts published by the European Commission (Union Registry)
BASE_URL = (
    "https://dlsclimabi.blob.core.windows.net/public-data/eutlpublic/"
    "extracts/_all_extracts/"
)
RAW_FILES = {
    "operators": "operator/operators_daily.csv.gz",                           # who: operator list + activity type
    "yearly": "operators_yearly_activity/operators_yearly_activity_daily.csv.gz",  # what: emissions & allocation per year
    "accounts": "account/accounts_daily.csv.gz",                              # names: registry account names
}

AVIATION_ACTIVITY_CODE = 10          # EU ETS activity type for aircraft operators
FIRST_YEAR, LAST_YEAR = 2012, 2025   # aviation entered the EU ETS in 2012
KEYS = ["REGISTRY_CODE", "INSTALLATION_IDENTIFIER"]  # unique operator id

# Climate TRACE packages (downloaded manually from climatetrace.org/data into raw/climate_trace/)
CT_DIR = RAW_DIR / "climate_trace"
# EEA countries (EU-27 + Iceland, Liechtenstein, Norway), ISO3 codes.
# The EU ETS covers flights within the EEA plus departures from the EEA to Switzerland and the UK.
EEA = (
    "AUT BEL BGR HRV CYP CZE DNK EST FIN FRA DEU GRC HUN IRL ITA LVA LTU LUX MLT "
    "NLD POL PRT ROU SVK SVN ESP SWE ISL LIE NOR"
).split()


# ---------------------------------------------------------------------------
# 1. Download
# ---------------------------------------------------------------------------

def download_raw(force: bool = False) -> None:
    """Download the three registry extracts into raw/ (skip if already there)."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name, rel_url in RAW_FILES.items():
        out = RAW_DIR / f"eutl_{name}.csv.gz"
        if force or not out.exists():
            print(f"  downloading {out.name} ...")
            urllib.request.urlretrieve(BASE_URL + rel_url, out)
        print(f"  {out.name}: {out.stat().st_size / 1e6:.1f} MB")


# ---------------------------------------------------------------------------
# 2. Load
# ---------------------------------------------------------------------------

def load_raw() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read the raw gzipped CSVs (pandas decompresses them directly)."""
    ops = pd.read_csv(RAW_DIR / "eutl_operators.csv.gz", compression="gzip")
    yearly = pd.read_csv(RAW_DIR / "eutl_yearly.csv.gz", compression="gzip")
    accounts = pd.read_csv(RAW_DIR / "eutl_accounts.csv.gz", compression="gzip")
    return ops, yearly, accounts


# ---------------------------------------------------------------------------
# 3-4. Build and clean the aviation panel (one row per operator x year)
# ---------------------------------------------------------------------------

def build_aviation_panel(
    ops: pd.DataFrame, yearly: pd.DataFrame, accounts: pd.DataFrame
) -> pd.DataFrame:
    """Aircraft operators with names, emissions and free allocation, 2012-2025."""

    # Aircraft operators + the registry account they are linked to
    air_ops = ops.loc[
        ops["ACTIVITY_TYPE_CODE"] == AVIATION_ACTIVITY_CODE,
        KEYS + ["ACCOUNT_REGISTRY_CODE", "ACCOUNT_IDENTIFIER"],
    ]

    # Account names = readable airline names (INSTALLATION_NAME is only a code for airlines)
    acc_names = (
        accounts[["REGISTRY_CODE", "ACCOUNT_IDENTIFIER", "ACCOUNT_NAME"]]
        .rename(columns={"REGISTRY_CODE": "ACCOUNT_REGISTRY_CODE"})
        .drop_duplicates(["ACCOUNT_REGISTRY_CODE", "ACCOUNT_IDENTIFIER"])
    )
    air_ops = air_ops.merge(
        acc_names, on=["ACCOUNT_REGISTRY_CODE", "ACCOUNT_IDENTIFIER"], how="left"
    )

    # Join yearly compliance data
    aviation = yearly.merge(air_ops, on=KEYS, how="inner").rename(
        columns={"INSTALLATION_NAME": "OPERATOR_CODE"}
    )

    # -1 means "missing" in the registry. Use NaN (not pd.NA) to keep columns numeric.
    num_cols = ["VERIFIED_EMISSIONS", "ALLOCATION", "ALLOCATION_RES"]
    aviation[num_cols] = aviation[num_cols].replace(-1, np.nan)

    # Keep the aviation years (the file also contains empty rows up to 2030)
    aviation = aviation[aviation["PERIOD_YEAR"].between(FIRST_YEAR, LAST_YEAR)]

    # Drop operators that never reported any emissions
    ever_reported = aviation.groupby(KEYS)["VERIFIED_EMISSIONS"].transform(
        lambda s: s.notna().any()
    )
    aviation = aviation[ever_reported]

    keep = KEYS + ["REGISTRY_NAME", "OPERATOR_CODE", "ACCOUNT_NAME", "PERIOD_YEAR"] + num_cols
    return aviation[keep].reset_index(drop=True)


# ---------------------------------------------------------------------------
# 5. Map operators to airline groups
# ---------------------------------------------------------------------------

def add_groups(aviation: pd.DataFrame) -> pd.DataFrame:
    """Attach group + business model from the manual mapping; keep mapped operators only."""
    groups = pd.read_csv(MANUAL_DIR / "airline_groups.csv")
    return aviation.merge(groups, on=KEYS, how="inner")


# ---------------------------------------------------------------------------
# 6. Impute missing latest-year emissions
# ---------------------------------------------------------------------------

def impute_missing_last_year(sample: pd.DataFrame) -> pd.DataFrame:
    """
    Some operators have a LAST_YEAR allocation but no verified emissions yet
    (e.g. Air France and Transavia France in the Aug-2026 snapshot).
    Rule: if emissions exist for LAST_YEAR-1, allocation exists for LAST_YEAR
    (= still active) and emissions for LAST_YEAR are missing, use LAST_YEAR-1.
    Imputed rows are flagged in the IMPUTED column (report this in the paper).
    """
    sample = sample.copy()
    sample["IMPUTED"] = False

    prev = sample[sample["PERIOD_YEAR"] == LAST_YEAR - 1].set_index(KEYS)["VERIFIED_EMISSIONS"]
    is_last = sample["PERIOD_YEAR"] == LAST_YEAR
    prev_value = sample.loc[is_last].set_index(KEYS).index.map(prev)

    to_impute = (
        is_last
        & sample["VERIFIED_EMISSIONS"].isna()
        & sample["ALLOCATION"].notna()
    )
    fill = pd.Series(prev_value, index=sample.index[is_last]).reindex(sample.index)
    to_impute &= fill.notna()

    sample.loc[to_impute, "VERIFIED_EMISSIONS"] = fill[to_impute]
    sample.loc[to_impute, "IMPUTED"] = True

    for _, r in sample[to_impute].iterrows():
        print(f"  imputed {LAST_YEAR} = {LAST_YEAR - 1} for {r['operator']} ({r['group']})")
    return sample


# ---------------------------------------------------------------------------
# 7. Aggregate by group
# ---------------------------------------------------------------------------

def aggregate_by_group(sample: pd.DataFrame) -> pd.DataFrame:
    """Group x year totals + share of emissions covered by free allowances."""
    by_group = sample.groupby(
        ["group", "business_model", "PERIOD_YEAR"], as_index=False
    ).agg(
        VERIFIED_EMISSIONS=("VERIFIED_EMISSIONS", "sum"),
        ALLOCATION=("ALLOCATION", "sum"),
        IMPUTED=("IMPUTED", "any"),
    )
    by_group["FREE_SHARE"] = (by_group["ALLOCATION"] / by_group["VERIFIED_EMISSIONS"]).round(3)
    return by_group


# ---------------------------------------------------------------------------
# 8. Climate TRACE (context & validation, not airline-level)
# ---------------------------------------------------------------------------

def load_climate_trace() -> pd.DataFrame | None:
    """
    Read the Climate TRACE 'country / year / subsector' package.
    Works with either:
      - the extracted folder: raw/climate_trace/by_country/DATA/*.csv
      - or the original zip:  raw/climate_trace/*country_year_subsector*.zip
    Returns one row per country x year x subsector (domestic / international aviation),
    with an IN_EEA flag. Returns None if nothing is found.
    """
    extracted = sorted((CT_DIR / "by_country" / "DATA").glob("*.csv"))
    zips = sorted(CT_DIR.glob("*country_year_subsector*.zip"))

    if extracted:                                  # 1st choice: extracted CSV
        ct = pd.read_csv(extracted[-1])
    elif zips:                                     # 2nd choice: read inside the zip
        with zipfile.ZipFile(zips[-1]) as z:
            csv_name = next(n for n in z.namelist() if n.startswith("DATA/") and n.endswith(".csv"))
            with z.open(csv_name) as f:
                ct = pd.read_csv(f)
    else:
        print("  no Climate TRACE country data found in", CT_DIR)
        return None

    ct["PERIOD_YEAR"] = pd.to_datetime(ct["period_start"]).dt.year
    ct = ct[ct["PERIOD_YEAR"] <= LAST_YEAR]          # drop any partial year
    ct["IN_EEA"] = ct["country_id"].isin(EEA)
    return ct[["country_id", "IN_EEA", "subsector", "PERIOD_YEAR", "emissions_quantity"]]


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

def run(force_download: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run steps 1-7 and save outputs. Returns (operator-level sample, group totals)."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print("1. Download")
    download_raw(force=force_download)

    print("2. Load")
    ops, yearly, accounts = load_raw()

    print("3-4. Build aviation panel")
    aviation = build_aviation_panel(ops, yearly, accounts)
    aviation.to_csv(PROCESSED_DIR / "eutl_aviation_clean.csv", index=False)
    print(f"  {aviation[KEYS].drop_duplicates().shape[0]} aircraft operators, {len(aviation)} rows")

    print("5. Map to airline groups")
    sample = add_groups(aviation)
    print(f"  {sample[KEYS].drop_duplicates().shape[0]} operators in {sample['group'].nunique()} groups")

    print("6. Impute missing latest year")
    sample = impute_missing_last_year(sample)
    sample.to_csv(PROCESSED_DIR / "ets_sample_operators.csv", index=False)

    print("7. Aggregate by group")
    by_group = aggregate_by_group(sample)
    by_group.to_csv(PROCESSED_DIR / "ets_by_group.csv", index=False)

    print("8. Climate TRACE")
    ct = load_climate_trace()
    if ct is not None:
        ct.to_csv(PROCESSED_DIR / "climate_trace_aviation_country.csv", index=False)
        print(f"  {ct['country_id'].nunique()} countries, years {ct['PERIOD_YEAR'].min()}-{ct['PERIOD_YEAR'].max()}")

    print("Done. Outputs saved in", PROCESSED_DIR)
    return sample, by_group


if __name__ == "__main__":
    run()
