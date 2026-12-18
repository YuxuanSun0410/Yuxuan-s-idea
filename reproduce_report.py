"""Regenerate the statistical tables and figures in Sections 5 and 6 of the Lesion-and-Restore
Preliminary Technical Report v0.1 from the raw result files.

Usage (from the project folder that contains results/):
    python reproduce_report.py              # prints all tables
    python reproduce_report.py --figures    # also saves the figures as PNG
    (sideways-walking results are read from results_sideways/ when it exists)

Inputs, per run, under results/<GROUP>_seed<N>/:
    finetune/evaluations.npz       (Stable-Baselines3 EvalCallback output)
    train_monitor/0.monitor.csv    (pretraining episodes; used for Section 6)
    leg_importance.json            (T only; required for Section 6)

All comparisons are paired by seed. Unlike the older analyze.py, which used
unpaired Welch tests, this script uses paired t-tests and Wilcoxon tests.
"""
import argparse
import csv
import json

from pathlib import Path

import numpy as np
from scipy import stats

RESULTS = "results"
SEEDS = {"A": range(16), "B": range(16), "C": range(4), "D": range(10),
         "S": range(10), "T": range(6, 16)}
LEG_NAMES = ["front_left", "front_right", "back_left", "back_right"]


# ---------- loading ----------

def load_eval(group, seed):
    z = np.load(f"{RESULTS}/{group}_seed{seed}/finetune/evaluations.npz")
    t, r = z["timesteps"], z["results"]
    assert np.array_equal(t, np.arange(15_000, 300_001, 15_000)), (group, seed)
    assert r.shape == (20, 5), (group, seed)
    assert np.isfinite(r).all(), (group, seed)
    return t, r.mean(axis=1)  # mean of the 5 evaluation episodes at each point


def load_all():
    runs = {}
    for g, seeds in SEEDS.items():
        for s in seeds:
            t, curve = load_eval(g, s)
            runs[(g, s)] = {"t": t, "curve": curve,
                            "auc": curve.mean(),          # mean of the 20 evaluation means
                            "final": curve[-3:].mean()}   # mean of the last 3 points
    return runs


def load_monitor(group, seed):
    """Pretraining episodes as (end step, return), from the SB3 Monitor log."""
    path = f"{RESULTS}/{group}_seed{seed}/train_monitor/0.monitor.csv"
    with open(path) as f:
        next(f)  # JSON header line
        rows = list(csv.DictReader(f))
    lengths = np.array([int(r["l"]) for r in rows])
    returns = np.array([float(r["r"]) for r in rows])
    return np.cumsum(lengths), returns


def window_mean(ends, returns, start_k, end_k):
    """Mean return of episodes that ended in (start_k, end_k] thousand steps.

    Steps are reconstructed by summing logged episode lengths. Episodes cut short
    at a phase switch are not logged, so windows can be offset by a few steps.
    """
    m = (ends > start_k * 1000) & (ends <= end_k * 1000)
    return returns[m].mean()


# ---------- statistics ----------

def paired(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    d = x - y
    n = len(d)
    ci = stats.t.interval(0.95, n - 1, loc=d.mean(), scale=stats.sem(d))
    return {"n": n, "wins": int((d > 0).sum()), "mean": d.mean(),
            "pct": 100 * d.mean() / y.mean(), "ci": ci,
            "dz": d.mean() / d.std(ddof=1),
            "t_p": stats.ttest_rel(x, y).pvalue,
            "w_p": stats.wilcoxon(x, y).pvalue}


def fmt_dz(v):
    return f"{v:.2f}".replace("-", "−")


def fmt_signed(v):
    return f"{v:+.0f}".replace("-", "−")


# ---------- Section 5 ----------

TABLE1 = [  # (first, second, seeds, role)
    ("B", "A", range(0, 10), "Primary"),
    ("B", "A", range(10, 16), "Additional data"),
    ("B", "A", range(0, 16), "Supplementary (pooled post hoc)"),
    ("T", "A", range(6, 16), "Secondary"),
    ("T", "B", range(6, 16), "Secondary"),
    ("B", "D", range(0, 10), "Secondary"),
    ("A", "S", range(0, 10), "Secondary"),
    ("B", "S", range(0, 10), "Secondary"),
]


def table1(runs):
    print("\nTable 1. Paired comparisons (difference = first minus second, per seed;"
          " % relative to the second group's mean)")
    print(f"{'Comparison':<20}{'Role':<33}{'Metric':<7}{'Pairs':>6}{'Wins':>6}"
          f"{'Mean diff':>18}{'95% CI':>18}{'d_z':>7}{'t p':>8}{'Wilc p':>8}")
    for g1, g2, seeds, role in TABLE1:
        for metric in ("auc", "final"):
            x = [runs[(g1, s)][metric] for s in seeds]
            y = [runs[(g2, s)][metric] for s in seeds]
            r = paired(x, y)
            label = f"{g1} vs {g2}, seeds {seeds[0]}–{seeds[-1]}"
            diff = f"{fmt_signed(r['mean'])} ({r['pct']:+.1f}%)".replace("-", "−")
            ci = f"[{fmt_signed(r['ci'][0])}, {fmt_signed(r['ci'][1])}]"
            shown = "Primary pairs, secondary metric" if role == "Primary" and metric == "final" else role
            print(f"{label:<20}{shown:<33}{'AUC' if metric == 'auc' else 'Final':<7}"
                  f"{r['n']:>6}{r['wins']:>6}{diff:>18}{ci:>18}{fmt_dz(r['dz']):>7}"
                  f"{r['t_p']:>8.3f}{r['w_p']:>8.3f}")


def robustness(runs):
    seeds = range(16)
    b = np.array([runs[("B", s)]["auc"] for s in seeds])
    a = np.array([runs[("A", s)]["auc"] for s in seeds])
    loo = [stats.ttest_rel(np.delete(b, i), np.delete(a, i)).pvalue for i in range(16)]
    wins = int((b > a).sum())
    print("\nB vs A, all 16 pairs (AUC), supplementary checks:")
    print(f"  leave-one-out paired t-test p: {min(loo):.4f} to {max(loo):.4f}")
    print(f"  sign test on wins ({wins}/16): p = {stats.binomtest(wins, 16).pvalue:.3f}")
    w10 = int((b[:10] > a[:10]).sum())
    print(f"  sign test, primary 10 pairs ({w10}/10): p = {stats.binomtest(w10, 10).pvalue:.3f}")


def table2(runs):
    print("\nTable 2. Per-seed results (AUC / final; — = not run)")
    groups = list(SEEDS)
    print("seed  " + "".join(f"{g:>14}" for g in groups))
    for s in range(16):
        cells = []
        for g in groups:
            r = runs.get((g, s))
            cells.append(f"{r['auc']:.0f} / {r['final']:.0f}" if r else "—")
        print(f"{s:<6}" + "".join(f"{c:>14}" for c in cells))


# ---------- Section 6 ----------

def section6(runs):
    print("\nSection 7. Exploratory analysis of T (seeds 6–15)")
    rows = []
    for s in SEEDS["T"]:
        ends, ret = load_monitor("T", s)
        before = window_mean(ends, ret, 350, 400)            # just before the lesion
        recovery = window_mean(ends, ret, 650, 700) / before  # end of 300k targeted phase
        crash = window_mean(ends, ret, 400, 410) / before     # first 10k steps of the lesion
        gain = runs[("T", s)]["auc"] - runs[("A", s)]["auc"]
        f = f"{RESULTS}/T_seed{s}/leg_importance.json"
        sc = sorted(json.load(open(f))["with_leg_disabled"].values())
        gap = sc[1] - sc[0]  # gap between the two most relied-on legs
        rows.append((s, gain, recovery, crash, gap))
    rows.sort(key=lambda r: -r[1])
    print(f"{'seed':<6}{'T − A (AUC)':>13}{'recovery':>10}{'crash':>8}{'gap':>8}")
    for s, gain, rec, crash, gap in rows:
        print(f"{s:<6}{fmt_signed(gain):>13}{100 * rec:>9.0f}%{100 * crash:>7.0f}%"
              f"{gap:>8.0f}")
    gain, rec, crash, gap = (np.array([r[i] for r in rows]) for i in range(1, 5))
    pr, pp = stats.pearsonr(rec, gain)
    sr, sp = stats.spearmanr(rec, gain)
    print(f"recovery vs gain: Pearson r = {pr:.2f} (p = {pp:.4f}), "
          f"Spearman rho = {sr:.2f} (p = {sp:.3f})")
    cr, cp = stats.pearsonr(crash, gain)
    print(f"crash depth vs gain: Pearson r = {cr:.2f} (p = {cp:.3f})")
    gr, gp = stats.pearsonr(gap, gain)
    print(f"leg gap vs gain: Pearson r = {gr:.2f} (p = {gp:.3f})")
    return rows


# ---------- Section 6: second new task, walking sideways (v0.2) ----------

SIDE_SEEDS = {"A": range(16), "B": range(16), "S": range(10)}


def load_sideways(root):
    side = {}
    for g, seeds in SIDE_SEEDS.items():
        for s in seeds:
            z = np.load(f"{root}/{g}_seed{s}/finetune/evaluations.npz")
            t, r = z["timesteps"], z["results"]
            assert np.array_equal(t, np.arange(15_000, 300_001, 15_000)), (g, s)
            assert r.shape == (20, 5) and np.isfinite(r).all(), (g, s)
            c = r.mean(axis=1)
            side[(g, s)] = {"t": t, "curve": c, "auc": c.mean(), "final": c[-3:].mean()}
    return side


def steps_to(curve, threshold=1500):
    """First evaluation step (thousands) at which the return reaches threshold; None if never."""
    hit = np.nonzero(curve >= threshold)[0]
    return None if len(hit) == 0 else 15 * (hit[0] + 1)


def section_sideways(runs, side):
    print("\nSection 6. Walking sideways (+y), preregistered primary test: B vs A, seeds 0–15, AUC")
    print(f"{'Comparison':<20}{'Metric':<18}{'Pairs':>6}{'Wins':>6}{'Mean diff':>18}"
          f"{'95% CI':>18}{'d_z':>7}{'t p':>8}{'Wilc p':>8}")
    windows = [("AUC", lambda c: c.mean()), ("Final", lambda c: c[-3:].mean()),
               ("Early (15–105k)", lambda c: c[:7].mean()), ("Late (210–300k)", lambda c: c[-7:].mean())]
    for g1, g2, seeds in [("B", "A", range(16)), ("B", "S", range(10)), ("A", "S", range(10))]:
        for name, f in windows:
            x = [f(side[(g1, s)]["curve"]) for s in seeds]
            y = [f(side[(g2, s)]["curve"]) for s in seeds]
            r = paired(x, y)
            diff = f"{fmt_signed(r['mean'])} ({r['pct']:+.1f}%)".replace("-", "−")
            ci = f"[{fmt_signed(r['ci'][0])}, {fmt_signed(r['ci'][1])}]"
            print(f"{g1 + ' vs ' + g2 + ', seeds ' + str(seeds[0]) + '–' + str(seeds[-1]):<20}{name:<18}"
                  f"{r['n']:>6}{r['wins']:>6}{diff:>18}{ci:>18}{fmt_dz(r['dz']):>7}"
                  f"{r['t_p']:>8.3f}{r['w_p']:>8.3f}")
    b = np.array([side[("B", s)]["auc"] for s in range(16)])
    a = np.array([side[("A", s)]["auc"] for s in range(16)])
    w = int((b > a).sum())
    print(f"sign test on wins ({w}/16): p = {stats.binomtest(w, 16).pvalue:.4f}")
    for task, data, seeds in [("backward", runs, SIDE_SEEDS), ("sideways", side, SIDE_SEEDS)]:
        parts = []
        for g, ss in seeds.items():
            st = [steps_to(data[(g, s)]["curve"]) for s in ss]
            reached = [v for v in st if v is not None]
            filled = [v if v is not None else 315 for v in st]  # not reached = beyond 300k
            parts.append(f"{g}: median {np.median(filled):.0f}k, reached {len(reached)}/{len(st)}")
        print(f"steps to a return of 1500 ({task}): " + "; ".join(parts))
    gb = np.array([runs[("B", s)]["auc"] - runs[("A", s)]["auc"] for s in range(16)])
    gs = b - a
    pr, pp = stats.pearsonr(gb, gs)
    ar, ap = stats.pearsonr([runs[("A", s)]["auc"] for s in range(16)], a)
    print(f"per-seed B−A gain, backward vs sideways: Pearson r = {pr:.2f} (p = {pp:.2f}); "
          f"seeds gaining in both tasks: {int(((gb > 0) & (gs > 0)).sum())}/16")
    print(f"A's AUC, backward vs sideways: Pearson r = {ar:.2f} (p = {ap:.3f})")
    first = {g: np.mean([side[(g, s)]["curve"][0] for s in range(10)]) for g in "ABS"}
    print("first evaluation point (15k), mean over seeds 0–9: "
          + ", ".join(f"{g} {v:.0f}" for g, v in first.items()))
    print("\nTable 4. Per-seed results, walking sideways (AUC / final; — = not run)")
    print("seed  " + "".join(f"{g:>14}" for g in "ABS"))
    for s in range(16):
        cells = [f"{side[(g, s)]['auc']:.0f} / {side[(g, s)]['final']:.0f}" if (g, s) in side else "—"
                 for g in "ABS"]
        print(f"{s:<6}" + "".join(f"{c:>14}" for c in cells))


# ---------- figures ----------

def figures(runs, t_rows, side=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False})
    colors = {"A": "#4C72B0", "B": "#DD8452", "D": "#8C8C8C", "S": "#55A868"}
    names = {"A": "A  full body", "B": "B  lesion-and-restore",
             "D": "D  random lesion", "S": "S  from scratch"}

    # Figure 1: mean fine-tuning curves, primary seeds 0-9
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    seeds = range(10)
    for g in ["S", "D", "A", "B"]:
        t = runs[(g, 0)]["t"] / 1000
        ys = np.array([runs[(g, s)]["curve"] for s in seeds])
        m, se = ys.mean(0), ys.std(0, ddof=1) / np.sqrt(len(ys))
        lw = 2.2 if g in "AB" else 1.3
        ls = "--" if g == "S" else "-"
        ax.plot(t, m, color=colors[g], lw=lw, ls=ls, label=names[g])
        if g in "AB":
            ax.fill_between(t, m - se, m + se, color=colors[g], alpha=0.15, lw=0)
    ax.set_xlabel("Fine-tuning steps on the new task (thousands)")
    ax.set_ylabel("Evaluation return (backward walking)")
    ax.set_title("Mean over seeds 0–9; shaded band = ±1 standard error (A, B)",
                 fontsize=8, loc="left", color="#555555")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig("fig1_finetune_curves.png", dpi=200)
    plt.close(fig)

    # Figure 2: per-seed paired difference B - A in AUC, all 16 seeds
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    s16 = np.arange(16)
    d = np.array([runs[("B", s)]["auc"] - runs[("A", s)]["auc"] for s in s16])
    bar_colors = ["#DD8452" if s < 10 else "#F2B48C" for s in s16]
    ax.bar(s16, d, color=bar_colors, width=0.7)
    ax.axhline(0, color="#333333", lw=0.8)
    ax.plot([-0.4, 9.4], [d[:10].mean()] * 2, color="#A0522D", lw=1.2, ls=":")
    ax.set_xticks(s16)
    ax.set_xlabel("Seed (0–9 primary; 10–15 run later, lighter)")
    ax.set_ylabel("AUC difference, B − A")
    ax.set_title(f"B beat A in {int((d[:10] > 0).sum())} of 10 primary pairs "
                 f"(dotted line: mean +{d[:10].mean():.0f}) and "
                 f"{int((d[10:] > 0).sum())} of 6 later pairs",
                 fontsize=8, loc="left", color="#555555")
    fig.tight_layout()
    fig.savefig("fig2_paired_differences.png", dpi=200)
    plt.close(fig)

    # Figure 4: T recovery at end of lesion phase vs gain over A
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    rec = np.array([r[2] for r in t_rows]) * 100
    gain = np.array([r[1] for r in t_rows])
    ax.scatter(rec, gain, color="#C44E52", s=28, zorder=3)
    for (s, g, r, _, _) in t_rows:
        ax.annotate(str(s), (100 * r, g), xytext=(4, 3), textcoords="offset points",
                    fontsize=7.5, color="#555555")
    k, c = np.polyfit(rec, gain, 1)
    xs = np.linspace(rec.min() - 3, rec.max() + 3, 10)
    ax.plot(xs, k * xs + c, color="#C44E52", lw=1, alpha=0.5)
    ax.axhline(0, color="#333333", lw=0.8)
    ax.axvline(100, color="#999999", lw=0.8, ls=":")
    pr, pp = stats.pearsonr(rec, gain)
    ax.set_xlabel("Recovery at end of targeted lesion (% of pre-lesion return)")
    ax.set_ylabel("AUC difference, T − A")
    ax.set_title(f"Seeds 6–15; r = {pr:.2f}, p = {pp:.3f} (exploratory)".replace("-", "−"),
                 fontsize=8, loc="left", color="#555555")
    fig.tight_layout()
    fig.savefig("fig4_t_recovery_vs_gain.png", dpi=200)
    plt.close(fig)
    saved = ["fig1_finetune_curves.png", "fig2_paired_differences.png",
             "fig4_t_recovery_vs_gain.png"]

    if side is not None:
        # Figure 3: walking sideways, mean curves (seeds 0-9) and per-seed differences (0-15)
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1.15, 1]})
        for g in ["S", "A", "B"]:
            t = side[(g, 0)]["t"] / 1000
            ys = np.array([side[(g, s)]["curve"] for s in range(10)])
            m, se = ys.mean(0), ys.std(0, ddof=1) / np.sqrt(len(ys))
            ax.plot(t, m, color=colors[g], lw=2.2 if g in "AB" else 1.3,
                    ls="--" if g == "S" else "-", label=names[g])
            if g in "AB":
                ax.fill_between(t, m - se, m + se, color=colors[g], alpha=0.15, lw=0)
        ax.set_xlabel("Fine-tuning steps on walking sideways (thousands)")
        ax.set_ylabel("Evaluation return (sideways walking)")
        ax.set_title("Mean over seeds 0–9; band = ±1 s.e. (A, B)", fontsize=8, loc="left", color="#555555")
        ax.legend(frameon=False, fontsize=8, loc="upper left")
        d = np.array([side[("B", s)]["auc"] - side[("A", s)]["auc"] for s in range(16)])
        bx.bar(np.arange(16), d, color="#DD8452", width=0.7)
        bx.axhline(0, color="#333333", lw=0.8)
        bx.axhline(d.mean(), color="#A0522D", lw=1.2, ls=":")
        bx.set_xticks(np.arange(16))
        bx.set_xlabel("Seed")
        bx.set_ylabel("AUC difference, B − A")
        bx.set_title(f"B beat A in {int((d > 0).sum())} of 16 pairs (dotted line: mean +{d.mean():.0f})",
                     fontsize=8, loc="left", color="#555555")
        fig.tight_layout()
        fig.savefig("fig3_sideways.png", dpi=200)
        plt.close(fig)
        saved.append("fig3_sideways.png")
    print("\nSaved " + ", ".join(sorted(saved)))


def main():
    global RESULTS
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    p.add_argument("--sideways", default="results_sideways",
                   help="folder with the sideways-walking runs (skipped if missing)")
    p.add_argument("--figures", action="store_true")
    args = p.parse_args()
    RESULTS = args.results

    runs = load_all()
    print(f"Loaded {len(runs)} runs; every run has 20 evaluation points "
          "to 300k steps, 5 episodes each.")
    table1(runs)
    robustness(runs)
    table2(runs)
    side = None
    if Path(args.sideways).is_dir():
        side = load_sideways(args.sideways)
        section_sideways(runs, side)
    else:
        print(f"\n(no {args.sideways}/ folder: skipping the sideways-walking analysis)")
    t_rows = section6(runs)
    if args.figures:
        figures(runs, t_rows, side)


if __name__ == "__main__":
    main()
