"""
visualization.py
================
Figures for the paper and slides of the project "Aviation allowance exposure".

    1. Heatmap: carbon cost in % of revenue, group x scenario (main exposure table)
    2. Heatmap: 2025 to 2026 cost increase in % of EBIT, group x scenario
       (reported EBIT is already net of the 2025 carbon cost, so the full bill / EBIT is not used)
    3. Bar chart: EU ETS, UK ETS and CORSIA cost in % of revenue, central scenario
    4. Scatter: share of CO2 inside the EU or UK ETS vs cost in % of revenue (main driver)
    5. Bar chart: ETS emissions by group, base year

Usage:
    from visualization import make_figures
    make_figures(results)
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data_processing import DATA_DIR
from model import SCENARIOS

FIG_DIR = DATA_DIR / "figures"
COLORS = {"low-cost": "tab:orange", "network": "tab:blue"}


def _label(row) -> str:
    """Group name, with a star when the CORSIA part is missing (no total CO2 yet)."""
    return row["group"] + (" *" if row["corsia_missing"] else "")


def heatmap(results: pd.DataFrame, column: str, title: str, fname: str, cmap: str = "Reds",
            fmt: str = "{:.1f}") -> None:
    order = list(SCENARIOS)
    table = results.pivot(index="group", columns="scenario", values=column)[order]
    table = table.sort_values("Central", ascending=False)
    stars = results.drop_duplicates("group").set_index("group").loc[table.index]
    labels = [g + (" *" if m else "") for g, m in zip(table.index, stars["corsia_missing"])]

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(table.values, cmap=cmap, aspect="auto")
    ax.set_xticks(range(len(order)), [f"{s}\nEUA {SCENARIOS[s]['eua_eur']} EUR\nEEU {SCENARIOS[s]['eeu_usd']} USD" for s in order], fontsize=8)
    ax.set_yticks(range(len(labels)), labels)
    vmax = np.nanmax(table.values)
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            v = table.values[i, j]
            ax.text(j, i, fmt.format(v), ha="center", va="center",
                    color="white" if v > 0.6 * vmax else "black", fontsize=9)
    fig.colorbar(im, ax=ax, label="%")
    ax.set_title(title)
    if results["corsia_missing"].any():
        fig.text(0.01, 0.01, "* CORSIA cost not included yet (total CO2 missing)", fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG_DIR / fname, dpi=200, bbox_inches="tight")
    plt.close(fig)


def bar_central(results: pd.DataFrame) -> None:
    df = results[results["scenario"] == "Central"].copy()
    df = df.sort_values("cost_pct_revenue")
    labels = [_label(r) for _, r in df.iterrows()]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(labels, df["ets_pct_revenue"], color=[COLORS[b] for b in df["business_model"]], label="EU ETS")
    ax.barh(labels, df["uk_pct_revenue"], left=df["ets_pct_revenue"], color="tab:purple", alpha=0.7, label="UK ETS")
    ax.barh(labels, df["corsia_pct_revenue"].fillna(0), left=df["ets_pct_revenue"] + df["uk_pct_revenue"],
            color="lightgrey", hatch="//", edgecolor="grey", label="CORSIA")
    ax.set_xlabel("Carbon cost, % of revenue (central scenario)")
    ax.set_title("2026 carbon cost by airline group")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in COLORS.values()]
    handles.append(plt.Rectangle((0, 0), 1, 1, color="tab:purple", alpha=0.7))
    handles.append(plt.Rectangle((0, 0), 1, 1, facecolor="lightgrey", hatch="//", edgecolor="grey"))
    ax.legend(handles, ["EU ETS, low-cost", "EU ETS, network", "UK ETS", "CORSIA"], loc="lower right")
    if results["corsia_missing"].any():
        fig.text(0.01, 0.01, "* CORSIA cost not included yet (total CO2 missing)", fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "bar_cost_central.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def scatter_scope(results: pd.DataFrame) -> None:
    """Share of each group's CO2 inside the EU or UK ETS vs carbon cost in % of revenue (central)."""
    df = results[results["scenario"] == "Central"]
    fig, ax = plt.subplots(figsize=(6, 5))
    for model, color in COLORS.items():
        d = df[df["business_model"] == model]
        ax.scatter(100 * d["eu_uk_share_of_total"], d["cost_pct_revenue"], s=(d["ets_t"] + d["uk_t"]) / 1e5,
                   color=color, alpha=0.8, edgecolor="black", linewidth=0.5, label=model)
    offsets = {"IAG": (-4, -13), "Air France-KLM": (6, 2)}  # avoid overlapping labels
    for _, r in df.iterrows():
        ax.annotate(r["group"], (100 * r["eu_uk_share_of_total"], r["cost_pct_revenue"]),
                    xytext=offsets.get(r["group"], (5, 4)), textcoords="offset points", fontsize=8)
    r = np.corrcoef(df["eu_uk_share_of_total"], df["cost_pct_revenue"])[0, 1]
    ax.set_ylim(bottom=1.2)
    ax.set_xlabel("Share of total CO2 covered by the EU or UK ETS, %")
    ax.set_ylabel("Carbon cost, % of revenue (central scenario)")
    ax.set_title(f"Exposure rises with the share of flying inside the EU or UK ETS (r = {r:.2f})")
    ax.title.set_fontsize(10)
    ax.legend(title="Business model (size = EU + UK ETS emissions)", fontsize=8, title_fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "scatter_scope_exposure.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def bar_emissions(results: pd.DataFrame) -> None:
    df = results.drop_duplicates("group").sort_values("ets_t")
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(df["group"], df["ets_t"] / 1e6, color=[COLORS[b] for b in df["business_model"]])
    ax.set_xlabel("Verified EU ETS emissions 2025, MtCO2")
    ax.set_title("EU ETS emissions by airline group")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in COLORS.values()]
    ax.legend(handles, COLORS.keys(), loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "bar_ets_emissions.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def make_figures(results: pd.DataFrame) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    heatmap(results, "cost_pct_revenue", "Carbon cost 2026, % of revenue", "heatmap_pct_revenue.png")
    heatmap(results, "incr_pct_ebit", "Carbon cost increase 2025 to 2026, % of EBIT", "heatmap_pct_ebit.png",
            cmap="Purples", fmt="{:.0f}")
    bar_central(results)
    scatter_scope(results)
    bar_emissions(results)
    print("  figures saved in", FIG_DIR)


if __name__ == "__main__":
    from model import compute_exposure
    make_figures(compute_exposure())
