"""
Week 4: statistics and figures for the learned-perception experiments.

Nothing is simulated here. The script reads the Week 3 result files and asks:

    A  Offline: is the U-Net's centre error different from Hough's?
       Same 100 hard scenes at each occlusion level. Both see 128x128 pictures.
    B  In the simulator: do runs with the U-Net go wrong more often than runs
       with Hough? Three yes/no outcomes per run:
           big_error   the position error exceeds 10 px at some point
           near_miss   the robot passes closer than 5 cm (or collides)
           collision
    C  In the simulator: is the mean position error different (U-Net vs Hough)?
    D  Does the Kalman filter change the mean position error (filter vs raw)?

Why PAIRED tests: every detector sees the same seeds (same background, same
obstacle path), so we compare the two results within each seed.

    A, C, D  Wilcoxon signed-rank test. It works on ranks, so a few huge errors
             do not dominate, and the errors do not need to be normal.
    B        Exact McNemar test. Only seeds where the detectors DISAGREE count:
             if they were equally good, each would "win" half of those seeds.

Why HOLM: with 8 tests at the 5% level, a false alarm somewhere is likely.
Holm makes the p-values stricter to allow for that. One family = one question
(A: 7 tests; B: 8 per outcome; C: 8; D: 8).

The 10 px and 5 cm limits were chosen after a first look at the results, so
the script also shows what happens with other limits.

Needs: python -m pip install scipy pandas
Run from the repo root:
    python -m learned_perception.week4.analyse
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import beta, binomtest, wilcoxon

HERE = Path(__file__).parent
BIG_ERROR_PX = 10
NEAR_MISS_M = 0.05
ALPHA = 0.05
UNET, HOUGH, GREY = "#C2410C", "#1D4E89", "#6B6B6B"


# ============================================================
# STATISTICS
# ============================================================

def holm(p_values):
    """Holm-adjusted p-values: smallest p times m, next times m-1, and so on."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(p) - rank) * p[index])
        adjusted[index] = min(running, 1.0)
    return adjusted


def mcnemar(a, b):
    """Exact McNemar test for two paired yes/no lists."""
    only_a = int(np.sum(a & ~b))
    only_b = int(np.sum(~a & b))
    n = only_a + only_b
    p = 1.0 if n == 0 else binomtest(only_a, n, 0.5).pvalue
    return only_a, only_b, p


def wilcoxon_p(a, b):
    difference = np.asarray(a) - np.asarray(b)
    return 1.0 if np.all(difference == 0) else wilcoxon(difference).pvalue


def bootstrap_ci(values, statistic=np.mean, repeats=10_000, seed=0):
    """95% interval: redraw the scenes/seeds with replacement many times."""
    values = np.asarray(values, dtype=float)
    picks = np.random.default_rng(seed).integers(0, len(values), (repeats, len(values)))
    return np.percentile(statistic(values[picks], axis=1), [2.5, 97.5])


def rate_ci(k, n):
    """Exact (Clopper-Pearson) 95% interval for k out of n."""
    low = 0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)
    high = 1.0 if k == n else beta.ppf(0.975, k + 1, n - k)
    return low, high


# ============================================================
# DATA
# ============================================================

def load(week3, out):
    parts = []
    for fps, name in ((20, "sim_results.csv"), (10, "sim_results_fps10.csv")):
        part = pd.read_csv(week3 / name)
        part["fps"] = fps
        parts.append(part)
    sim = pd.concat(parts, ignore_index=True)
    sim["big_error"] = sim["max_error_px"] > BIG_ERROR_PX
    sim["near_miss"] = sim["min_clearance_m"] < NEAR_MISS_M
    sim["collision"] = sim["collision"].astype(bool)

    # week3/data is not on GitHub, so a copy of the per-scene errors is kept here.
    source, copy = week3 / "data" / "unet_results.csv", out / "offline_hard_results.csv"
    offline = pd.read_csv(source if source.exists() else copy)
    if source.exists():
        offline.to_csv(copy, index=False)
    return sim, offline[offline["split"] == "test_occlusion"]


def pick(sim, column, fps, level, detector, filter_name):
    """One value per seed, always in seed order, so that pairs line up."""
    rows = sim[(sim["fps"] == fps) & (sim["occlusion"] == level)
               & (sim["detector"] == detector) & (sim["filter"] == filter_name)]
    rows = rows.sort_values("seed")
    assert rows["seed"].is_unique and len(rows) > 0
    return rows[column].to_numpy()


CONDITIONS = [(fps, level, f) for fps in (20, 10) for level in (0.4, 0.5) for f in ("raw", "kalman")]


# ============================================================
# THE FOUR QUESTIONS
# ============================================================

def question_a(offline):
    rows = []
    for level, group in offline.groupby("amount"):
        unet, hough = group["unet"].to_numpy(), group["hough_128"].to_numpy()
        # A scene where nothing was found is the worst possible result, so it
        # gets a very large error in the (rank-based) test instead of vanishing.
        p = wilcoxon_p(np.nan_to_num(unet, nan=1e6), np.nan_to_num(hough, nan=1e6))
        rows.append({
            "question": "A offline error", "level": level, "n": len(group),
            "unet": np.nanmean(unet), "hough": np.nanmean(hough),
            "unet_median": np.nanmedian(unet), "hough_median": np.nanmedian(hough),
            "unet_missed": int(np.isnan(unet).sum()), "hough_missed": int(np.isnan(hough).sum()),
            "unet_better": int(np.sum(np.nan_to_num(unet, nan=1e6) < np.nan_to_num(hough, nan=1e6))),
            "p": p,
        })
    return rows


def question_b(sim, outcome):
    rows = []
    for fps, level, f in CONDITIONS:
        unet = pick(sim, outcome, fps, level, "unet", f)
        hough = pick(sim, outcome, fps, level, "hough", f)
        only_unet, only_hough, p = mcnemar(unet, hough)
        rows.append({
            "question": f"B {outcome}", "fps": fps, "level": level, "filter": f, "n": len(unet),
            "unet": unet.sum(), "hough": hough.sum(),
            "only_unet": only_unet, "only_hough": only_hough, "p": p,
        })
    return rows


def paired_errors(question, first, second, **labels):
    low, high = bootstrap_ci(first - second)
    return {"question": question, **labels, "n": len(first),
            "difference": np.mean(first - second), "ci_low": low, "ci_high": high,
            "p": wilcoxon_p(first, second)}


def question_c(sim):
    rows = []
    for fps, level, f in CONDITIONS:
        unet = pick(sim, "mean_error_px", fps, level, "unet", f)
        hough = pick(sim, "mean_error_px", fps, level, "hough", f)
        rows.append({**paired_errors("C sim error, U-Net - Hough", unet, hough,
                                     fps=fps, level=level, filter=f),
                     "unet": unet.mean(), "hough": hough.mean(),
                     "unet_better": int(np.sum(unet < hough))})
    return rows


def question_d(sim):
    rows = []
    for detector in ("hough", "unet"):
        for fps in (20, 10):
            for level in (0.4, 0.5):
                raw = pick(sim, "mean_error_px", fps, level, detector, "raw")
                kalman = pick(sim, "mean_error_px", fps, level, detector, "kalman")
                rows.append({**paired_errors("D Kalman - raw", kalman, raw,
                                             detector=detector, fps=fps, level=level),
                             "raw": raw.mean(), "kalman": kalman.mean()})
    return rows


def finish(rows):
    """Turn one family of tests into a table with Holm-corrected p-values."""
    table = pd.DataFrame(rows)
    table["p_holm"] = holm(table["p"])
    table["significant"] = table["p_holm"] < ALPHA
    return table


def limits_check(sim):
    """Question B with other limits (20 and 10 FPS, 50% covered, raw)."""
    rows = []
    for fps in (20, 10):
        for column, limits, sign in (("max_error_px", (5, 8, 10, 15, 20), 1),
                                     ("min_clearance_m", (0.02, 0.03, 0.04, 0.05, 0.06, 0.07), -1)):
            unet = sign * pick(sim, column, fps, 0.5, "unet", "raw")
            hough = sign * pick(sim, column, fps, 0.5, "hough", "raw")
            for limit in limits:
                a, b = unet > sign * limit, hough > sign * limit
                rows.append({"fps": fps, "measure": column, "limit": limit,
                             "unet": a.sum(), "hough": b.sum(), "p_uncorrected": mcnemar(a, b)[2]})
    return pd.DataFrame(rows)


# ============================================================
# FIGURES
# ============================================================

def style():
    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "axes.titlelocation": "left",
        "legend.fontsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "savefig.dpi": 300,
    })


def spread(values, centre, width):
    """Evenly spread x positions (sorted by value), so points do not hide each other."""
    ranks = np.argsort(np.argsort(values, kind="stable"), kind="stable")
    steps = (ranks * 61) % len(values)           # neighbours in value land far apart
    return centre + (steps / (len(values) - 1) - 0.5) * width


def figure_offline(offline):
    fig, ax = plt.subplots(figsize=(6.2, 3.7), layout="constrained")
    levels = sorted(offline["amount"].unique())
    x = 100 * np.array(levels)
    ax.axvspan(-3, 42.5, color="#F1F1EE", zorder=0)
    ax.text(-2, 27, "seen in training (0–40%)", color=GREY, fontsize=8, va="center")

    for name, column, colour, marker, dash, shift in (
            ("Hough circles", "hough_128", HOUGH, "s", "--", 0.5), ("U-Net", "unet", UNET, "o", "-", -0.5)):
        groups = [offline.loc[offline["amount"] == level, column].dropna().to_numpy() for level in levels]
        for position, group in zip(x, groups):
            ax.plot(spread(group, position + 1.6 * shift, 1.3), group, ".", color=colour,
                    alpha=0.25, markersize=3, markeredgewidth=0, zorder=1)
        means = np.array([g.mean() for g in groups])
        bounds = np.array([bootstrap_ci(g) for g in groups])
        ax.errorbar(x + shift, means, yerr=np.abs(bounds.T - means), color=colour, marker=marker,
                    linestyle=dash, linewidth=1.6, markersize=5, capsize=2.5, label=name, zorder=3)

    ax.set_yscale("log")
    ax.set_yticks([0.1, 0.3, 1, 3, 10, 30], ["0.1", "0.3", "1", "3", "10", "30"])
    ax.minorticks_off()
    ax.set_ylim(0.015, 42)
    ax.set_xlim(-3, 54)
    ax.set_xticks(x, [f"{v:.0f}" for v in x])
    ax.set_xlabel("Obstacle covered (%)")
    ax.set_ylabel("Centre error (px)")
    ax.set_title("The U-Net is more accurate until the coverage exceeds its training range")
    ax.legend(loc="lower right", title="mean and 95% interval", title_fontsize=8)
    return fig


def figure_simulator(sim):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.7), layout="constrained")
    places = [(0, 0.4, "hough"), (1, 0.4, "unet"), (2.5, 0.5, "hough"), (3.5, 0.5, "unet")]
    looks = {"hough": (HOUGH, "s"), "unet": (UNET, "o")}

    for ax, column in zip(axes, ("max_error_px", "min_clearance_m")):
        for position, level, detector in places:
            values = pick(sim, column, 20, level, detector, "raw")
            crashed = pick(sim, "collision", 20, level, detector, "raw")
            colour, marker = looks[detector]
            xs = spread(values, position, 0.62)
            ax.plot(xs[~crashed], values[~crashed], marker, color=colour, alpha=0.5,
                    markersize=3.2, markeredgewidth=0, linestyle="none")
            ax.plot(xs[crashed], values[crashed], "X", color="black", markersize=7,
                    markeredgecolor="white", markeredgewidth=0.6, linestyle="none",
                    label="collision" if crashed.any() else None)
            ax.plot([position - 0.4, position + 0.4], [np.median(values)] * 2, color="black", linewidth=1.6)
        ax.set_xticks([p for p, _, _ in places], ["Hough", "U-Net", "Hough", "U-Net"])
        ax.set_xlim(-0.6, 4.1)
        for middle, text in ((0.5, "40% covered"), (3.0, "50% covered\n(unseen in training)")):
            ax.text(middle, -0.13, text, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8)

    axes[0].axhline(BIG_ERROR_PX, color=GREY, linewidth=0.9, linestyle=":")
    axes[0].text(-0.55, 11, "10 px", color=GREY, fontsize=8, va="bottom")
    axes[0].set_yscale("log")
    axes[0].set_yticks([0.5, 1, 2, 5, 10, 20, 40], ["0.5", "1", "2", "5", "10", "20", "40"])
    axes[0].minorticks_off()
    axes[0].set_ylabel("Largest position error in the run (px)")
    axes[0].set_title("a  Large errors come only from the U-Net")
    axes[0].set_ylim(0.4, 60)
    axes[0].legend(loc="upper left", handletextpad=0.2)

    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].axhline(NEAR_MISS_M, color=GREY, linewidth=0.9, linestyle=":")
    axes[1].text(-0.55, 0.047, "5 cm", color=GREY, fontsize=8, va="top")
    truth = sim.loc[(sim["detector"] == "ground_truth"), "min_clearance_m"].median()
    axes[1].axhline(truth, color=GREY, linewidth=0.9)
    axes[1].text(1.75, truth + 0.003, "true\nposition", color=GREY, fontsize=8, va="bottom", ha="center")
    axes[1].set_ylabel("Smallest gap to the obstacle (m)")
    axes[1].set_title("b  The worst of them pass close or collide")
    return fig


def figure_kalman(table):
    fig, ax = plt.subplots(figsize=(6.2, 3.1), layout="constrained")
    names = {"hough": "Hough", "unet": "U-Net"}
    ys, labels = [], []
    y = 0
    for fps in (20, 10):
        for detector in ("hough", "unet"):
            for level in (0.4, 0.5):
                row = table[(table["fps"] == fps) & (table["detector"] == detector) & (table["level"] == level)].iloc[0]
                colour, marker = (HOUGH, "s") if detector == "hough" else (UNET, "o")
                ax.errorbar(row["difference"], y,
                            xerr=[[row["difference"] - row["ci_low"]], [row["ci_high"] - row["difference"]]],
                            color=colour, marker=marker, markersize=5.5, capsize=2.5, linewidth=1.4,
                            markerfacecolor=colour if row["significant"] else "white")
                ys.append(y)
                labels.append(f"{names[detector]}, {level:.0%} covered")
                y += 1
        y += 0.7
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_yticks(ys, labels)
    ax.set_ylim(y - 0.9, -0.7)
    low, high = ax.get_xlim()
    ax.set_xlim(low - 0.02, high + 0.13)
    for middle, text in ((1.5, "20 FPS"), (6.2, "10 FPS")):
        ax.text(1.0, middle, text, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=9)
    ax.set_xlabel("Change in mean position error with the Kalman filter (px)\n"
                  "left of 0 = filter helps, right = filter hurts")
    ax.set_title("At 10 FPS the filter makes both detectors slightly worse")
    return fig


# ============================================================

def main(week3, out):
    out.mkdir(parents=True, exist_ok=True)
    sim, offline = load(week3, out)
    pd.set_option("display.width", 200, "display.max_columns", 30)

    tables = {"A": finish(question_a(offline))}
    for outcome in ("big_error", "near_miss", "collision"):
        tables[f"B {outcome}"] = finish(question_b(sim, outcome))
    tables["C"] = finish(question_c(sim))
    tables["D"] = finish(question_d(sim))

    for name, table in tables.items():
        shown = table.drop(columns="question").copy()
        for column in ("p", "p_holm"):
            shown[column] = shown[column].map(lambda v: f"{v:.2g}")
        print(f"\n=== {name}: {table['question'].iloc[0]} ===")
        print(shown.round(3).to_string(index=False))

    print("\n=== Question B with other limits (50% covered, raw, NOT corrected) ===")
    print(limits_check(sim).round(4).to_string(index=False))

    print("\n=== Collisions at 50%, 20 FPS, raw: 95% intervals for the rate ===")
    for detector in ("hough", "unet", "threshold"):
        hits = pick(sim, "collision", 20, 0.5, detector, "raw")
        low, high = rate_ci(int(hits.sum()), len(hits))
        print(f"  {detector:10s} {hits.sum():3d}/{len(hits)}   {low:.1%} to {high:.1%}")

    pd.concat(tables.values(), ignore_index=True).to_csv(out / "statistics.csv", index=False)

    style()
    figures = {"fig1_offline_error.png": figure_offline(offline),
               "fig2_simulator_runs.png": figure_simulator(sim),
               "fig3_kalman_effect.png": figure_kalman(tables["D"])}
    for name, figure in figures.items():
        figure.savefig(out / name)
    print(f"\nSaved statistics.csv and {len(figures)} figures in {out}")
    return tables, figures


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--week3", type=Path, default=HERE.parent / "week3")
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    main(args.week3, args.out)
