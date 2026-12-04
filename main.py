"""
main.py - single entry point: reproduces the whole analysis.
Run from the project folder:  python main.py

    1. data_processing.py  EU ETS registry data -> emissions per airline group
       uk_ets.py           UK ETS registry data -> emissions per airline group
    2. model.py            EU ETS + UK ETS + CORSIA cost, exposure per group and scenario
    3. visualization.py    charts for the paper and slides
"""

import pandas as pd

from data_processing import run as build_data
from model import compute_exposure, hypothesis_check, rank_test, load_inputs, network_share_2029, scope_2029, sgf_sensitivity, summary_table, swiss_sensitivity, uk_comparison
from uk_ets import run as build_uk
from visualization import make_figures

pd.set_option("display.width", 160)

if __name__ == "__main__":
    print("=== 1. Data ===")
    sample, by_group = build_data()
    uk_by_group = build_uk()

    print("\n=== 2. Model ===")
    results = compute_exposure()
    print(summary_table(results).to_string())
    print("\nAverage by business model (simple and revenue weighted):")
    print(hypothesis_check(results).to_string())
    print("\nH1 rank test (Mann Whitney, one sided, low cost above network)")
    rt = rank_test(results)
    print(rt.to_string(index=False))

    central = results[results["scenario"] == "Central"]
    extra = central["extra_2026_eur_m"].sum()
    print(f"\n2025 to 2026 (central): end of free allocation adds EUR {extra / 1e3:.2f} bn, "
          f"{100 * extra / central['revenue_eur_m'].sum():.2f}% of revenue, "
          f"{100 * extra / central['total_cost_eur_m'].sum():.0f}% of the 2026 bill")
    print(f"Increase over 2025 incl. price change (central): EUR {central['incr_2026_eur_m'].sum() / 1e3:.2f} bn, "
          f"{100 * central['incr_2026_eur_m'].sum() / central['ebit_eur_m'].sum():.0f}% of combined EBIT")

    base = load_inputs()
    print("\nSensitivity: CORSIA growth factor (central prices)")
    print(sgf_sensitivity(base).to_string(index=False))
    print("\nUK ETS: cost in % of revenue with and without the UK ETS term (central)")
    print(uk_comparison(base).to_string())
    print("\nSwiss ETS (estimate from 2025 free allocation, central)")
    print(swiss_sensitivity(base).to_string())
    print("\n2029 scenario: half of the CORSIA tonnes move into the EU ETS (upper bound, central)")
    s29 = scope_2029(base)
    print(s29.to_string())
    avg = s29.groupby("business_model")["change_pts"].mean()
    print(avg.round(2).to_string())
    print(f"Total extra: EUR {s29['extra_eur_m'].sum() / 1e3:.2f} bn")
    # Low cost routes are short, so all their departures count. Network carriers fly long haul,
    # so only part of their departing tonnes is within 5,000 km. Share needed for network to rise more:
    print(f"Network carriers rise more than low cost if over "
          f"{100 * avg['low-cost'] / avg['network']:.0f}% of their departing CORSIA tonnes are within 5,000 km")
    x = network_share_2029(base)
    cal = scope_2029(base, x)
    cavg = cal.groupby("business_model")["change_pts"].mean()
    print(f"Calibrated with T&E coverage (44% to 59%): network share in scope {100 * x:.0f}%, "
          f"total extra EUR {cal['extra_eur_m'].sum() / 1e3:.2f} bn, "
          f"low cost +{cavg['low-cost']:.2f} pts, network +{cavg['network']:.2f} pts")

    print("\n=== 3. Figures ===")
    make_figures(results)
