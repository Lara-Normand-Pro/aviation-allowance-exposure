"""
uk_ets.py
=========
UK ETS aviation emissions for the 11 airline groups.

Flights departing the UK (domestic, to the EEA and to Switzerland) are covered by the UK ETS,
not the EU ETS, so they are not in the EU Union Registry. This module reads the UK ETS Registry
public reports and adds up the aircraft operator accounts of each group.

Inputs (UK ETS Registry public reports, downloaded manually into raw/uk_ets/):
    UK_ETS_Compliance_Report_Emissions_Surrenders_2026.xlsx   recorded emissions per account
    uk_ets_AOHA_Allocations_2025.xlsx / _2026.xlsx            free allocation per account

Outputs (processed/):
    uk_ets_operator_mapping.csv   one row per account: group, emissions 2023-2025, free allocation
    uk_ets_by_group.csv           2025 tonnes and 2025 free allocation per group

Usage:
    from uk_ets import run
    uk_by_group = run()
"""

import warnings

import pandas as pd

from data_processing import PROCESSED_DIR, RAW_DIR

warnings.filterwarnings("ignore", module="openpyxl")  # "no default style" warning

UK_DIR = RAW_DIR / "uk_ets"
COMPLIANCE_FILE = UK_DIR / "UK_ETS_Compliance_Report_Emissions_Surrenders_2026.xlsx"
ALLOC_FILES = {2025: UK_DIR / "uk_ets_AOHA_Allocations_2025.xlsx",
               2026: UK_DIR / "uk_ets_AOHA_Allocations_2026.xlsx"}
YEARS = (2023, 2024, 2025)

# UK ETS operator ID -> group (matched on account holder names, same groups as the EU ETS mapping)
GROUPS = {
    "Ryanair": [1000845, 1001015, 1000855],                 # Ryanair DAC, Ryanair Sun (Buzz), Ryanair UK
    "easyJet": [1000703, 1000813, 1000812],                 # easyJet UK, Europe, Switzerland
    "Wizz Air": [1000864, 1001221, 1000705],                # Hungary, Malta, UK
    "Norwegian": [1000964, 1000972, 1000952, 1000704],      # excl. Wideroe (as in the EU ETS mapping)
    "IAG": [1000647, 1000678, 1001217, 1000839,             # BA, BA CityFlyer, BA Euroflyer, Vueling
            1000807, 1001185, 1000891, 1000842],            # Aer Lingus (+UK), Iberia, Iberia Express
    "Lufthansa Group": [1000876, 1001332, 1000792, 1000675, # LH, City Airlines, Cargo, Swiss
                        1000838, 1000898, 1001072, 1000928, # Edelweiss, Eurowings, Discover, Austrian
                        1000905, 1000826],                  # Brussels, Air Dolomiti
    "Air France-KLM": [1000950, 1000843, 1000872,           # Air France, KLM, KLM Cityhopper
                       1001027, 1000925],                   # Transavia NL, Transavia France
    "SAS": [1000873, 1000993],
    "Finnair": [1000788],
    "Aegean": [1000875, 1001232],
    "TAP": [1000865],
}
# Accounts whose 2025 value looks like a data gap (0 or 1 t) -> imputed with 2024
IMPUTE_2025_WITH_2024 = [1000843, 1000872]  # KLM, KLM Cityhopper


def run() -> pd.DataFrame:
    """Build UK ETS emissions per group. Returns one row per group."""
    # 1. Compliance report: aircraft operator holding accounts only
    c = pd.read_excel(COMPLIANCE_FILE, sheet_name="Data")
    aoha = c[c["Account type"] == "AIRCRAFT_OPERATOR_HOLDING_ACCOUNT"].copy()
    for y in YEARS:
        # "EXCLUDED" (below threshold or out of scope) and blanks -> 0
        aoha[f"e{y}"] = pd.to_numeric(aoha[f"Recorded emissions {y}"], errors="coerce").fillna(0)
    total_uk = aoha["e2025"].sum()

    # 2. Map accounts to groups
    id2group = {i: g for g, ids in GROUPS.items() for i in ids}
    aoha["group"] = aoha["Operator ID"].map(id2group)
    m = aoha[aoha["group"].notna()].copy()
    missing = set(id2group) - set(m["Operator ID"])
    if missing:
        print("  WARNING: UK ETS IDs not found:", missing)

    # 3. Free allocation 2025 and 2026
    for y, path in ALLOC_FILES.items():
        al = pd.read_excel(path).set_index("Aircraft Operator ID")[f"Allocation Entitlement_{y}"]
        m[f"free_alloc_{y}"] = m["Operator ID"].map(al).fillna(0)

    # 4. Imputation for data gaps
    m["e2025_adj"] = m["e2025"]
    imp = m["Operator ID"].isin(IMPUTE_2025_WITH_2024)
    m.loc[imp, "e2025_adj"] = m.loc[imp, "e2024"]
    m["note"] = ""
    m.loc[imp, "note"] = "2025 imputed with 2024"

    cols = ["group", "Operator ID", "Account Holder Name", "e2023", "e2024", "e2025", "e2025_adj",
            "Static surrender status 2025", "free_alloc_2025", "free_alloc_2026", "note"]
    m[cols].sort_values(["group", "e2025_adj"], ascending=[True, False]) \
        .to_csv(PROCESSED_DIR / "uk_ets_operator_mapping.csv", index=False)

    # 5. Group totals (tonnes); free allocation capped at emissions for the 2025 to 2026 change
    m["free_used_2025"] = m[["free_alloc_2025", "e2025_adj"]].min(axis=1)
    g = m.groupby("group", as_index=False)[["e2025", "e2025_adj", "free_alloc_2025", "free_used_2025"]].sum()
    g = g.rename(columns={"e2025_adj": "uk_t", "free_used_2025": "uk_free_2025_t"})
    g.to_csv(PROCESSED_DIR / "uk_ets_by_group.csv", index=False)

    print(f"  UK ETS: {len(m)} accounts, 11 groups = {g['uk_t'].sum() / 1e6:.2f} Mt of "
          f"{total_uk / 1e6:.2f} Mt total UK ETS aviation (2025)")
    return g


if __name__ == "__main__":
    print(run().to_string(index=False))
