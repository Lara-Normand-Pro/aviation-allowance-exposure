"""
model.py
========
Carbon cost and financial exposure per airline group, for the project
"Aviation allowance exposure" (IDSI 51003 - Climate Risks).

For group i and scenario s (base year 2025 emissions, 2026 rules):
    EU ETS cost      C_ETS = E_ETS x (1 - free share) x EUA price      free share = 0 in 2026
    UK ETS cost      C_UK  = E_UK x UKA price                          free allocation also ends in 2026
    CORSIA cost      C_COR = E_COR x SGF x EEU price                   E_COR = total CO2 - E_ETS - E_UK
    Exposure         X = (C_ETS + C_UK + C_COR) / revenue   (main metric, %)
                     Y = (C_ETS + C_UK + C_COR) / EBIT      (kept for reference, see below)

Profit metrics. Reported EBIT is already net of the carbon cost paid in 2025 (allowances are an
operating cost), so the full 2026 bill / EBIT counts that part twice. We therefore use:
    Cost increase    dC = C_2026 - C_2025                   C_2025 at 2025 average prices and free shares
    Profit impact    Z = dC / EBIT                          (main profit metric, %)
    Pre-carbon base  W = C_2026 / (EBIT + C_2025)           (share of EBIT before carbon costs, %)

Also computed:
    2025 to 2026 change  cost of the EU and UK allowances that were still free in 2025
    Sensitivities        CORSIA growth factor, without UK ETS, 50% pass-through to fares
    Swiss ETS            per-operator emissions are not published; sensitivity only, from the 2025
                         free allocation (manual/swiss_ets_alloc_2025.csv) spread like each group's
                         EU ETS free share, then scaled so the 11 groups stay within the 1.1 Mt
                         Swiss aviation cap

All unit and currency conversions are done in this file.

Usage:
    from model import compute_exposure
    results = compute_exposure()
"""

import pandas as pd

from data_processing import MANUAL_DIR, PROCESSED_DIR

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

BASE_YEAR = 2025          # emissions year used as the base
FREE_SHARE_2026 = 0.0     # Directive (EU) 2023/958: full auctioning from 2026

# Swiss ETS aviation cap 2024 (ICAP Swiss ETS factsheet): upper limit for the Swiss estimate
SWISS_CAP_T = 1.1e6

# CORSIA sector's growth factor, 2024 (ICAO, CORSIA Annual SGF, 4th ed. Rev. 1, 2025).
# Latest published value; the 2026 factor is not known yet, hence the sensitivity below.
SGF = 0.154
SGF_SENSITIVITY = [0.10, 0.154, 0.25]

# Currency conversion: ECB annual averages 2025 (1 EUR = 1.1300 USD = 0.85687 GBP)
USD_PER_EUR = 1.13
GBP_PER_EUR = 0.85687

# Price scenarios: EUA in EUR per tonne, UK allowances (UKA) in GBP per tonne,
# CORSIA eligible units (EEU) in USD per tonne
SCENARIOS = {
    "Low": {"eua_eur": 70, "uka_gbp": 50, "eeu_usd": 15},
    "Central": {"eua_eur": 90, "uka_gbp": 63, "eeu_usd": 30},
    "High": {"eua_eur": 130, "uka_gbp": 75, "eeu_usd": 60},
}

# Average 2025 prices, to rebuild the carbon cost already deducted from 2025 EBIT
# (LSEG, Q1 2026 EUA and UKA price update: front-Dec ICE averages in 2025)
EUA_2025_EUR = 74.40
UKA_2025_GBP = 50.16

# Share of carbon cost passed on to fares, tested as a sensitivity
PASS_THROUGH = 0.5

# 2029 policy scenario: share of the CORSIA tonnes (flights leaving the EEA, UK and Switzerland)
# that would move into the EU ETS. Half are departures; we assume all of them fall within
# 5,000 km, so this is an upper bound (it overstates long haul network carriers)
SCOPE_2029_SHARE = 0.5
# Transport & Environment (2026): the 5,000 km scope lifts coverage of departing European aviation CO2
# from 44% to about 59%, so about 15 of the 56 unpriced points (27%) come into scope. Sector wide figure,
# all airlines departing Europe, not only our 11 groups
TE_COVERAGE_NOW = 0.44
TE_COVERAGE_2029 = 0.59



# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def load_uk() -> pd.DataFrame:
    """UK ETS tonnes per group (built by uk_ets.py)."""
    path = PROCESSED_DIR / "uk_ets_by_group.csv"
    if not path.exists():
        from uk_ets import run
        run()
    return pd.read_csv(path)[["group", "uk_t", "uk_free_2025_t"]]


def load_inputs() -> pd.DataFrame:
    """One row per group: emissions (base year), free share, revenue, EBIT, total CO2 in EUR."""
    ets = pd.read_csv(PROCESSED_DIR / "ets_by_group.csv")
    ets = ets[ets["PERIOD_YEAR"] == BASE_YEAR][["group", "business_model", "VERIFIED_EMISSIONS", "FREE_SHARE", "IMPUTED"]]
    ets = ets.rename(columns={"VERIFIED_EMISSIONS": "ets_t", "FREE_SHARE": "free_share_2025"})

    fin = pd.read_csv(MANUAL_DIR / "airline_financials.csv")
    # Convert to EUR million with the annual average rate stored in the file
    fin["revenue_eur_m"] = fin["revenue_m"] / fin["fx_per_eur"]
    fin["ebit_eur_m"] = fin["ebit_m"] / fin["fx_per_eur"]
    fin = fin[["group", "revenue_eur_m", "ebit_eur_m", "scope1_co2_t", "status"]]
    fin = fin.rename(columns={"scope1_co2_t": "total_co2_t"})

    df = ets.merge(fin, on="group", how="left").merge(load_uk(), on="group", how="left")
    if df["revenue_eur_m"].isna().any():
        missing = df.loc[df["revenue_eur_m"].isna(), "group"].tolist()
        raise ValueError(f"No financial data for: {missing}")

    df[["uk_t", "uk_free_2025_t"]] = df[["uk_t", "uk_free_2025_t"]].fillna(0.0)

    # Emissions outside the EU and UK ETS, approximated as CORSIA covered (upper bound)
    df["corsia_t"] = (df["total_co2_t"] - df["ets_t"] - df["uk_t"]).clip(lower=0)
    df["ets_share_of_total"] = df["ets_t"] / df["total_co2_t"]
    df["eu_uk_share_of_total"] = (df["ets_t"] + df["uk_t"]) / df["total_co2_t"]

    # Carbon intensity, tonnes of EU ETS CO2 per EUR million of revenue
    df["ets_intensity_t_per_eur_m"] = df["ets_t"] / df["revenue_eur_m"]
    return df


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def costs(df: pd.DataFrame, eua_eur: float, uka_gbp: float, eeu_usd: float, sgf: float = SGF) -> pd.DataFrame:
    """Add cost and exposure columns for one price scenario."""
    df = df.copy()
    df["eua_eur"] = eua_eur
    df["uka_eur"] = uka_gbp / GBP_PER_EUR
    df["eeu_eur"] = eeu_usd / USD_PER_EUR

    # Costs in EUR million (tonnes x EUR per tonne / 1e6)
    df["ets_cost_eur_m"] = df["ets_t"] * (1 - FREE_SHARE_2026) * eua_eur / 1e6
    df["uk_cost_eur_m"] = df["uk_t"] * df["uka_eur"] / 1e6
    df["corsia_cost_eur_m"] = df["corsia_t"] * sgf * df["eeu_eur"] / 1e6
    df["total_cost_eur_m"] = df["ets_cost_eur_m"] + df["uk_cost_eur_m"] + df["corsia_cost_eur_m"].fillna(0)
    df["corsia_missing"] = df["corsia_t"].isna()

    # 2025 to 2026: cost of the EU and UK allowances that were still free in 2025
    df["extra_2026_eur_m"] = (df["ets_t"] * df["free_share_2025"] * eua_eur
                              + df["uk_free_2025_t"] * df["uka_eur"]) / 1e6
    df["extra_2026_pct_revenue"] = 100 * df["extra_2026_eur_m"] / df["revenue_eur_m"]

    # 2025 carbon cost, already deducted from reported 2025 EBIT: allowances not covered by free
    # allocation, at 2025 average prices. CORSIA held equal in both years (6% of the bill)
    df["cost_2025_eur_m"] = (df["ets_t"] * (1 - df["free_share_2025"]) * EUA_2025_EUR
                             + (df["uk_t"] - df["uk_free_2025_t"]) * UKA_2025_GBP / GBP_PER_EUR) / 1e6 \
                            + df["corsia_cost_eur_m"].fillna(0)
    # Increase 2025 to 2026 = end of free allocation + change in allowance prices
    df["incr_2026_eur_m"] = df["total_cost_eur_m"] - df["cost_2025_eur_m"]
    df["incr_2026_pct_revenue"] = 100 * df["incr_2026_eur_m"] / df["revenue_eur_m"]

    # Exposure metrics in percent
    df["cost_pct_revenue"] = 100 * df["total_cost_eur_m"] / df["revenue_eur_m"]
    df["cost_pct_ebit"] = 100 * df["total_cost_eur_m"] / df["ebit_eur_m"]          # overstated, reference only
    df["incr_pct_ebit"] = 100 * df["incr_2026_eur_m"] / df["ebit_eur_m"]            # main profit metric
    df["cost_pct_ebit_precarbon"] = 100 * df["total_cost_eur_m"] / (df["ebit_eur_m"] + df["cost_2025_eur_m"])
    df["ets_pct_revenue"] = 100 * df["ets_cost_eur_m"] / df["revenue_eur_m"]
    df["uk_pct_revenue"] = 100 * df["uk_cost_eur_m"] / df["revenue_eur_m"]
    df["corsia_pct_revenue"] = 100 * df["corsia_cost_eur_m"] / df["revenue_eur_m"]

    # Sensitivity: part of the cost passed on to fares
    # If the same share is passed on in 2025 and 2026, EBIT falls by (1 - share) x the increase
    df["cost_pct_ebit_passthrough"] = df["cost_pct_ebit"] * (1 - PASS_THROUGH)
    df["incr_pct_ebit_passthrough"] = df["incr_pct_ebit"] * (1 - PASS_THROUGH)
    return df


def compute_exposure(save: bool = True) -> pd.DataFrame:
    """Costs and exposure for every group and scenario (long table)."""
    base = load_inputs()
    rows = []
    for name, p in SCENARIOS.items():
        df = costs(base, p["eua_eur"], p["uka_gbp"], p["eeu_usd"])
        df["scenario"] = name
        rows.append(df)
    results = pd.concat(rows, ignore_index=True)

    if save:
        results.to_csv(PROCESSED_DIR / "results_exposure.csv", index=False)
        table = summary_table(results)
        table.to_csv(PROCESSED_DIR / "exposure_table.csv")
        save_latex_table(table)
        sgf_sensitivity(base).to_csv(PROCESSED_DIR / "sensitivity_sgf.csv", index=False)
        uk_comparison(base).to_csv(PROCESSED_DIR / "sensitivity_uk_ets.csv")
        swiss_sensitivity(base).to_csv(PROCESSED_DIR / "sensitivity_swiss_ets.csv")
        scope_2029(base).to_csv(PROCESSED_DIR / "scenario_2029.csv")
        scope_2029(base, network_share_2029(base)).to_csv(PROCESSED_DIR / "scenario_2029_calibrated.csv")
        rank_test(results).to_csv(PROCESSED_DIR / "rank_test_h1.csv", index=False)
        hypothesis_check(results).to_csv(PROCESSED_DIR / "averages_by_model.csv")
    return results


def summary_table(results: pd.DataFrame) -> pd.DataFrame:
    """Wide table: cost in % of revenue and % of EBIT per scenario, plus the 2025 to 2026 change."""
    order = list(SCENARIOS)
    rev = results.pivot(index="group", columns="scenario", values="cost_pct_revenue")[order]
    ebit = results.pivot(index="group", columns="scenario", values="incr_pct_ebit")[order]
    rev.columns = [f"rev_{s}_%" for s in order]
    ebit.columns = [f"incr_ebit_{s}_%" for s in order]
    central = results[results["scenario"] == "Central"].set_index("group")
    info = central[["business_model", "corsia_missing"]]
    extra = central[["incr_2026_pct_revenue", "cost_pct_ebit_precarbon"]].rename(
        columns={"incr_2026_pct_revenue": "incr_2026_Central_%rev", "cost_pct_ebit_precarbon": "precarbon_ebit_Central_%"})
    table = info.join(rev.round(1)).join(ebit.round(0)).join(extra.round({"incr_2026_Central_%rev": 1,
                                                                         "precarbon_ebit_Central_%": 0}))
    return table.sort_values("rev_Central_%", ascending=False)


def save_latex_table(table: pd.DataFrame) -> None:
    """Exposure table as a LaTeX tabular, ready to \\input in the Overleaf paper."""
    t = table.copy()
    t.index = [g + (r"$^{*}$" if m else "") for g, m in zip(t.index, t["corsia_missing"])]
    t = t.drop(columns="corsia_missing")
    t = t.drop(columns="precarbon_ebit_Central_%")   # in the CSV only, to keep the paper table compact
    for c in ["incr_ebit_Low_%", "incr_ebit_Central_%", "incr_ebit_High_%"]:
        t[c] = t[c].round(0).astype(int)
    t.columns = ["Model", "Low", "Central", "High", "Low", "Central", "High", "Central"]
    body = t.to_latex(float_format="%.1f", escape=False)
    head = (r" & & \multicolumn{3}{c}{Cost, \% of revenue} & \multicolumn{3}{c}{Increase, \% of EBIT} & Increase (\% rev.) \\"
            "\n" + r"\cmidrule(lr){3-5} \cmidrule(lr){6-8} \cmidrule(lr){9-9}")
    body = body.replace(r"\toprule", r"\toprule" + "\n" + head)
    (PROCESSED_DIR / "exposure_table.tex").write_text(body)


def hypothesis_check(results: pd.DataFrame) -> pd.DataFrame:
    """Simple and revenue weighted averages by business model and scenario (H1 and H2)."""
    ok = results[~results["corsia_missing"]]
    simple = ok.groupby(["scenario", "business_model"])[
        ["ets_share_of_total", "eu_uk_share_of_total", "ets_pct_revenue", "uk_pct_revenue", "corsia_pct_revenue",
         "cost_pct_revenue", "cost_pct_ebit", "incr_pct_ebit", "cost_pct_ebit_precarbon"]
    ].mean()
    sums = ok.groupby(["scenario", "business_model"])[["total_cost_eur_m", "incr_2026_eur_m", "revenue_eur_m",
                                                       "ebit_eur_m"]].sum()
    simple["weighted_cost_pct_revenue"] = 100 * sums["total_cost_eur_m"] / sums["revenue_eur_m"]
    simple["weighted_cost_pct_ebit"] = 100 * sums["total_cost_eur_m"] / sums["ebit_eur_m"]
    simple["weighted_incr_pct_ebit"] = 100 * sums["incr_2026_eur_m"] / sums["ebit_eur_m"]
    return simple.round(2)


def rank_test(results: pd.DataFrame) -> pd.DataFrame:
    """H1 test: one sided Mann Whitney (low cost above network), exact p value, per scenario.
    With 4 and 7 groups this is a small sample, so read it as support, not proof."""
    from scipy.stats import mannwhitneyu
    rows = []
    ok = results[~results["corsia_missing"]]
    for scen, g in ok.groupby("scenario"):
        for col in ["cost_pct_revenue", "incr_pct_ebit", "cost_pct_ebit_precarbon"]:
            lc = g.loc[g["business_model"] == "low-cost", col]
            nw = g.loc[g["business_model"] == "network", col]
            t = mannwhitneyu(lc, nw, alternative="greater", method="exact")
            rows.append({"scenario": scen, "metric": col, "U": t.statistic,
                         "max_U": len(lc) * len(nw), "p_one_sided": round(t.pvalue, 3)})
    return pd.DataFrame(rows)


def sgf_sensitivity(base: pd.DataFrame) -> pd.DataFrame:
    """Central prices, CORSIA growth factor varied: total CORSIA cost and its share of the bill."""
    p = SCENARIOS["Central"]
    rows = []
    for sgf in SGF_SENSITIVITY:
        df = costs(base, p["eua_eur"], p["uka_gbp"], p["eeu_usd"], sgf=sgf)
        by_model = df.groupby("business_model")["corsia_pct_revenue"].mean()
        rows.append({
            "sgf": sgf,
            "corsia_cost_eur_bn": round(df["corsia_cost_eur_m"].sum() / 1e3, 2),
            "corsia_share_of_bill_%": round(100 * df["corsia_cost_eur_m"].sum() / df["total_cost_eur_m"].sum(), 1),
            "corsia_pct_rev_lowcost": round(by_model.get("low-cost", float("nan")), 2),
            "corsia_pct_rev_network": round(by_model.get("network", float("nan")), 2),
        })
    return pd.DataFrame(rows)


def uk_comparison(base: pd.DataFrame) -> pd.DataFrame:
    """Central prices: cost in % of revenue and rank with and without the UK ETS term
    (without it, UK ETS emissions fall back into the CORSIA remainder)."""
    p = SCENARIOS["Central"]
    with_uk = costs(base, p["eua_eur"], p["uka_gbp"], p["eeu_usd"]).set_index("group")
    no = base.copy()
    no["corsia_t"] = no["corsia_t"] + no["uk_t"]
    no["uk_t"] = 0.0
    no["uk_free_2025_t"] = 0.0
    without = costs(no, p["eua_eur"], p["uka_gbp"], p["eeu_usd"]).set_index("group")
    out = pd.DataFrame({
        "without_uk_%rev": without["cost_pct_revenue"].round(1),
        "rank_without": without["cost_pct_revenue"].rank(ascending=False).astype(int),
        "with_uk_%rev": with_uk["cost_pct_revenue"].round(1),
        "rank_with": with_uk["cost_pct_revenue"].rank(ascending=False).astype(int),
        "uk_cost_eur_m": with_uk["uk_cost_eur_m"].round(0),
    })
    return out.sort_values("with_uk_%rev", ascending=False)


def swiss_sensitivity(base: pd.DataFrame) -> pd.DataFrame:
    """Central prices: add an estimated Swiss ETS term. Swiss ETS emissions per operator are not
    published. Tonnes are first estimated as 2025 Swiss free allocation / the group's EU ETS 2025
    free share; because Swiss free shares were higher than EU ones, this overstates emissions, so the
    total is scaled down to the 1.1 Mt Swiss aviation cap. Priced at the EUA (linked systems)."""
    alloc = pd.read_csv(MANUAL_DIR / "swiss_ets_alloc_2025.csv").groupby("group")["ch_free_alloc_2025"].sum()
    p = SCENARIOS["Central"]
    ref = costs(base, p["eua_eur"], p["uka_gbp"], p["eeu_usd"]).set_index("group")
    df = base.set_index("group")
    ch_alloc = alloc.reindex(df.index).fillna(0)
    ch_t = ch_alloc / df["free_share_2025"]
    ch_t = ch_t * min(1.0, SWISS_CAP_T / ch_t.sum())
    ch_t = ch_t.clip(upper=df["corsia_t"])
    adj = df.copy()
    adj["corsia_t"] = adj["corsia_t"] - ch_t
    adj = costs(adj.reset_index(), p["eua_eur"], p["uka_gbp"], p["eeu_usd"]).set_index("group")
    ch_cost = ch_t * p["eua_eur"] / 1e6
    adj["total_cost_eur_m"] = adj["total_cost_eur_m"] + ch_cost
    adj["cost_pct_revenue"] = 100 * adj["total_cost_eur_m"] / adj["revenue_eur_m"]
    out = pd.DataFrame({
        "ch_free_alloc_2025_t": ch_alloc,
        "ch_est_t": ch_t.round(0),
        "ch_cost_eur_m": ch_cost.round(1),
        "ch_extra_2026_eur_m": (ch_alloc * p["eua_eur"] / 1e6).round(1),
        "base_%rev": ref["cost_pct_revenue"].round(2),
        "with_ch_%rev": adj["cost_pct_revenue"].round(2),
        "rank_base": ref["cost_pct_revenue"].rank(ascending=False).astype(int),
        "rank_with_ch": adj["cost_pct_revenue"].rank(ascending=False).astype(int),
    })
    return out.sort_values("with_ch_%rev", ascending=False)


def scope_2029(base: pd.DataFrame, network_in_scope: float = 1.0) -> pd.DataFrame:
    """Central prices: rough 2029 scenario. Departing CORSIA tonnes (SCOPE_2029_SHARE) pay the full EUA
    instead of the CORSIA cost. Low cost departures are all within 5,000 km; network_in_scope is the share
    of network departures within 5,000 km (1.0 = upper bound). 2025 emissions held constant."""
    p = SCENARIOS["Central"]
    ref = costs(base, p["eua_eur"], p["uka_gbp"], p["eeu_usd"]).set_index("group")
    in_scope = base["business_model"].map({"low-cost": 1.0, "network": network_in_scope})
    moved = base["corsia_t"].fillna(0) * SCOPE_2029_SHARE * in_scope
    adj = base.copy()
    adj["ets_t"] = adj["ets_t"] + moved
    adj["corsia_t"] = adj["corsia_t"] - moved
    adj = costs(adj, p["eua_eur"], p["uka_gbp"], p["eeu_usd"]).set_index("group")
    out = pd.DataFrame({
        "business_model": ref["business_model"],
        "moved_t": moved.values,
        "base_%rev": ref["cost_pct_revenue"].round(2),
        "with_2029_%rev": adj["cost_pct_revenue"].round(2),
        "change_pts": (adj["cost_pct_revenue"] - ref["cost_pct_revenue"]).round(2),
        "extra_eur_m": (adj["total_cost_eur_m"] - ref["total_cost_eur_m"]).round(0),
        "rank_base": ref["cost_pct_revenue"].rank(ascending=False).astype(int),
        "rank_2029": adj["cost_pct_revenue"].rank(ascending=False).astype(int),
    })
    return out.sort_values("with_2029_%rev", ascending=False)


def network_share_2029(base: pd.DataFrame) -> float:
    """Share of network departing CORSIA tonnes within 5,000 km implied by T&E's sector figure,
    if all low cost departures are in scope and the 11 groups match the sector share overall."""
    sector = (TE_COVERAGE_2029 - TE_COVERAGE_NOW) / (1 - TE_COVERAGE_NOW)
    dep = base["corsia_t"].fillna(0) * SCOPE_2029_SHARE
    lc = dep[base["business_model"] == "low-cost"].sum()
    nw = dep[base["business_model"] == "network"].sum()
    return max(0.0, (sector * (lc + nw) - lc) / nw)


if __name__ == "__main__":
    res = compute_exposure()
    print(summary_table(res).to_string())
    print()
    print(hypothesis_check(res).to_string())
