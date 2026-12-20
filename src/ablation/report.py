"""All differences are in percentage points of the Democratic two-party share."""

import csv
import json
from statistics import fmean

from matplotlib.figure import Figure

from src.runtime import atomic_output
from .experiment import DAYS, INDICATORS


def summary(values):
    return dict(mean_signed=fmean(values), mean_abs=fmean(map(abs, values)), max_abs=max(map(abs, values)),
                eve=values[-2], final=values[-1])


def comparisons(series):
    def delta(a, b="real"):
        return [x - y for x, y in zip(series[a], series[b], strict=True)]

    diffs = {f"{k} - real": delta(k) for k in series if k != "real"}
    for a, b in [("real", "no_news"), ("R_bad", "D_bad"), ("R_neutral", "D_neutral"),
                 ("R_bad_added", "D_bad_added"), ("D_bad", "D_neutral"), ("R_bad", "R_neutral")]:
        diffs[f"{a} - {b}"] = delta(a, b)
    diffs["R-D bad minus R-D neutral"] = [x - y for x, y in zip(diffs["R_bad - D_bad"],
                                                                  diffs["R_neutral - D_neutral"])]
    for name in INDICATORS:
        diffs[f"{name} high - low"] = delta(name + "_high", name + "_low")
    return {k: summary(v) for k, v in diffs.items()}


def plot(path, year, stats):
    fig = Figure(figsize=(10, 4), layout="constrained")
    left, right = fig.subplots(1, 2, sharey=True, width_ratios=[5, 4])
    fig.suptitle(f"{year} election — 100-day mean change in Democratic two-party vote share")
    left.set_ylabel("Change vs. observed inputs (pp)")
    groups = [
        (left, "News", ["No news", "D scandal\nonly", "R scandal\nonly", "D scandal\nmixed", "R scandal\nmixed"],
         ["no_news", "D_bad", "R_bad", "D_bad_added", "R_bad_added"]),
        (right, "Economic indicators (+1 pp)", ["Jobless\nrate", "CPI\ninflation", "Gasoline\ninflation", "10-year\nyield"],
         [name + "_plus" for name in INDICATORS]),
    ]
    for ax, title, labels, keys in groups:
        values = [stats[f"{k} - real"]["mean_signed"] for k in keys]
        bars = ax.bar(labels, values, width=.65, color=["tab:blue" if x >= 0 else "tab:red" for x in values])
        ax.axhline(0, color="black", lw=.8)
        ax.bar_label(bars, fmt="%+.3f", padding=3, fontsize=9)
        ax.margins(y=.14)
        ax.set_title(title, fontsize=11)
    with atomic_output(path, binary=True) as f:
        fig.savefig(f, format="png", dpi=300)


def report(folder, election, series, counts, config):
    stats = comparisons(series)
    dates = election.dates[-DAYS:]
    dem, rep = election.outcome_shares
    actual = 100 * dem / (dem + rep)
    history = [election.dates[0], election.dates[-DAYS - 1]]
    print(f"\n{election.year}  Actual history {history[0]} to {history[1]}  |  Poll blackout {dates[0]} to {dates[-1]}")
    print(f"Democratic two-party share: baseline {series['real'][-1]:.4f}%  actual {actual:.4f}%")
    print(f"Prompt filter: {config['prompt_based_filter']}  |  Election day masked: {config['dday_filter']}")
    for kind in ("bad", "neutral"):
        d, r, one = counts["D_" + kind], counts["R_" + kind], counts[kind + "_asymmetric"]
        print(f"{kind} accepted: D {d}, R {r}, both {(d + r - one) // 2}, one-sided {one}")
    print(f"Real articles replaced at cap: D {counts['D_bad_replaced']}, R {counts['R_bad_replaced']}")
    print(f"{'Comparison (pp)':39} {'Mean':>9} {'Mean |Δ|':>9} {'Max |Δ|':>9} {'D-1':>9} {'D-Day':>9}")
    for label, s in stats.items():
        print(f"{label:39} {s['mean_signed']:+9.4f} {s['mean_abs']:9.4f} {s['max_abs']:9.4f} "
              f"{s['eve']:+9.4f} {s['final']:+9.4f}")
    with atomic_output(folder / "daily.csv") as f:
        writer = csv.writer(f)
        writer.writerow(["date", *series])
        writer.writerows(zip(dates, *series.values(), strict=True))
    with atomic_output(folder / "results.json") as f:
        json.dump(dict(config=config, actual_history=history, window=[dates[0], dates[-1]],
                       actual_D_two_party_pct=actual,
                       baseline_D_two_party_pct=series["real"][-1],
                       filter_counts=counts, comparisons_pp=stats), f, indent=2, allow_nan=False)
    plot(folder / "sensitivity.png", election.year, stats)
    print(f"Saved to {folder}")
