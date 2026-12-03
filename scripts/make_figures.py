"""Turn results/runs/**/*.json into the paper's figures and tables.

    python -m scripts.make_figures

Writes:
  benchmarks/results.json      every (experiment, setting, algorithm) summarised over seeds
  benchmarks/RESULTS.md        the same as Markdown tables
  benchmarks/figures/*.png     the figures

Error bars are 95% Wilson intervals over all evaluation episodes pooled
across seeds (each episode is one Bernoulli trial). Seed-to-seed spread is
reported in the tables as a standard deviation.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.evaluate.stats import wilson_interval  # noqa: E402

RUNS = Path("results/runs")
OUT = Path("benchmarks")
FIG = OUT / "figures"

# Okabe-Ito: distinguishable with every common form of colour blindness.
C = {"fedavg": "#0072B2", "fedprox": "#009E73", "centralised": "#000000", "local": "#D55E00",
     "alt": "#CC79A7", "alt2": "#E69F00", "grey": "#999999"}
LABEL = {"fedavg": "FedAvg", "fedprox": "FedProx (mu=0.01)", "centralised": "Centralised (ceiling)",
         "local": "Local only (floor)"}

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "font.size": 9, "axes.titlesize": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.alpha": 0.25, "legend.frameon": False, "legend.fontsize": 8,
})


def load_runs():
    groups = defaultdict(list)
    for f in sorted(RUNS.glob("*/*.json")):
        r = json.loads(f.read_text())
        e = r["experiment"]
        groups[(e["name"], e["key"], json.dumps(e["value"]), r["config"]["algorithm"])].append(r)
    return groups


def summarise_group(runs):
    rates = [r["eval"]["success_rate"] for r in runs]
    succ = sum(r["eval"]["successes"] for r in runs)
    n = sum(r["eval"]["n_episodes"] for r in runs)
    lo, hi = wilson_interval(succ, n)
    # The seed mean equals the pooled rate when every seed has the same number of
    # episodes; guard against float rounding putting it a hair outside.
    m = float(np.mean(rates))
    lo, hi = min(lo, m), max(hi, m)
    out = {
        "n_seeds": len(runs),
        "success_mean": float(np.mean(rates)),
        "success_std": float(np.std(rates)),
        "successes": succ, "episodes": n, "ci_low": lo, "ci_high": hi,
        "val_loss": float(np.mean([r["final_val_loss"] for r in runs])),
        "heterogeneity_index": float(np.mean([r["fleet"]["heterogeneity_index"] for r in runs])),
        "train_flops": float(np.mean([r["totals"]["train_flops"] for r in runs])),
    }
    ups = [r["uplink_bytes_per_update"] for r in runs if r.get("uplink_bytes_per_update")]
    if ups:
        out["uplink_bytes_per_update"] = float(np.mean(ups))
        out["uplink_bytes_total"] = float(np.mean([r["totals"]["uplink_bytes"] for r in runs]))
    ev = runs[0]["eval"]
    if "forward_passes_per_episode" in ev:
        out["forward_passes_per_episode"] = float(np.mean([r["eval"]["forward_passes_per_episode"] for r in runs]))
        out["inference_flops_per_episode"] = float(np.mean([r["eval"]["inference_flops_per_episode"] for r in runs]))
    if "per_embodiment" in ev:
        embs = ev["per_embodiment"].keys()
        out["per_embodiment"] = {e: float(np.mean([r["eval"]["per_embodiment"][e] for r in runs])) for e in embs}
    if "per_zone" in ev:
        out["per_zone"] = {z: float(np.mean([r["eval"]["per_zone"][z] for r in runs])) for z in ev["per_zone"]}
    if ev.get("per_robot"):
        out["per_robot_success"] = [float(np.mean([r["eval"]["per_robot"][k]["success_rate"] for r in runs]))
                                    for k in range(len(ev["per_robot"]))]
    curves = [r["curve"] for r in runs if r.get("curve")]
    if curves:
        out["curve"] = {"round": [c["round"] for c in curves[0]],
                        "success": [float(np.mean([c[i]["success_rate"] for c in curves]))
                                    for i in range(len(curves[0]))]}
    out["val_curve"] = [float(np.mean([r["history"][i]["val_loss"] for r in runs]))
                        for i in range(min(len(r["history"]) for r in runs))]
    return out


def table(S, exp, alg="fedavg"):
    rows = [(json.loads(v), s) for (e, k, v, a), s in S.items() if e == exp and a == alg]
    key = next((k for (e, k, v, a) in S if e == exp), None)
    order = lambda x: (x[0] is None, x[0] if not isinstance(x[0], str) else 0)  # noqa: E731
    return key, sorted(rows, key=order)


def err(s):
    m = s["success_mean"]
    return [[m - s["ci_low"]], [s["ci_high"] - m]]


def ref_lines(ax, S):
    """Centralised ceiling and local floor at the base setting (alpha = 0.3)."""
    for alg, ls in (("centralised", "--"), ("local", ":")):
        s = S.get(("noniid", "alpha", "0.3", alg))
        if s:
            ax.axhline(s["success_mean"], color=C[alg], ls=ls, lw=1, label=LABEL[alg])


def fig_noniid(S):
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    for alg in ("centralised", "fedavg", "fedprox", "local"):
        key, rows = table(S, "noniid", alg)
        if not rows:
            continue
        xs = [(v if v is not None else 100.0) for v, _ in rows]
        ys = [s["success_mean"] for _, s in rows]
        e = np.array([[s["success_mean"] - s["ci_low"], s["ci_high"] - s["success_mean"]] for _, s in rows]).T
        ax.errorbar(xs, ys, yerr=e, marker="o", ms=4, capsize=2, color=C[alg], label=LABEL[alg])
    ax.set_xscale("log")
    ticks = [0.05, 0.1, 0.3, 1, 10, 100]
    ax.set_xticks(ticks)
    ax.set_xticklabels(["0.05", "0.1", "0.3", "1", "10", "IID"])
    ax.set_xlabel("Dirichlet alpha (lower = more non-IID)")
    ax.set_ylabel("Success rate")
    ax.set_ylim(-0.03, 1.05)
    ax.set_title("Spatial non-IID: what collaboration buys")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "fig1_noniid.png")
    plt.close(fig)


def fig_iot(S):
    fig, axes = plt.subplots(2, 2, figsize=(8.0, 5.8))

    # (a) bandwidth
    ax = axes[0, 0]
    for exp, col, lab in (("bandwidth", C["fedavg"], "top-k + error feedback"),
                          ("bandwidth_no_ef", C["alt"], "top-k, no error feedback")):
        _, rows = table(S, exp)
        if rows:
            xs = [s["uplink_bytes_per_update"] / 1e3 for _, s in rows]
            ys = [s["success_mean"] for _, s in rows]
            e = np.array([[s["success_mean"] - s["ci_low"], s["ci_high"] - s["success_mean"]] for _, s in rows]).T
            ax.errorbar(xs, ys, yerr=e, marker="o", ms=4, capsize=2, color=col, label=lab)
            dy = 5 if exp == "bandwidth" else -11  # keep the two series' labels apart
            for (v, s), x, y in zip(rows, xs, ys):
                ax.annotate(f"{v:g}", (x, y), textcoords="offset points", xytext=(3, dy), fontsize=6,
                            color="#333333")
    _, rows = table(S, "quantise")
    for v, s in rows:
        if v != 32:
            ax.errorbar([s["uplink_bytes_per_update"] / 1e3], [s["success_mean"]], yerr=err(s), marker="s",
                        ms=5, color=C["alt2"], capsize=2, label="dense, quantised" if v == 16 else None)
            ax.annotate(f"{v}-bit", (s["uplink_bytes_per_update"] / 1e3, s["success_mean"]),
                        textcoords="offset points", xytext=(-6, -14), fontsize=6, color="#333333")
    ax.set_xscale("log")
    ax.set_xlabel("Uplink per client update (kB, log)")
    ax.set_title("(a) Bandwidth cap")
    ref_lines(ax, S)
    ax.legend(loc="lower right", fontsize=6.5)

    # (b) staleness
    ax = axes[0, 1]
    for exp, col, lab in (("staleness", C["fedavg"], "naive (beta=0)"),
                          ("staleness_discounted", C["alt"], "discounted (beta=0.5)")):
        _, rows = table(S, exp)
        if exp == "staleness_discounted":
            base = dict(table(S, "staleness")[1]).get(0)
            rows = ([(0, base)] if base else []) + rows
        if rows:
            ax.errorbar([v for v, _ in rows], [s["success_mean"] for _, s in rows],
                        yerr=np.array([[s["success_mean"] - s["ci_low"], s["ci_high"] - s["success_mean"]]
                                       for _, s in rows]).T,
                        marker="o", ms=4, capsize=2, color=col, label=lab)
    ax.set_xlabel("Max staleness (rounds), tau ~ U{0..max}")
    ax.set_title("(b) Stale updates")
    ref_lines(ax, S)
    ax.legend(loc="lower left", fontsize=6.5)

    # (c) dropout
    ax = axes[1, 0]
    _, rows = table(S, "dropout")
    if rows:
        ax.errorbar([v for v, _ in rows], [s["success_mean"] for _, s in rows],
                    yerr=np.array([[s["success_mean"] - s["ci_low"], s["ci_high"] - s["success_mean"]]
                                   for _, s in rows]).T,
                    marker="o", ms=4, capsize=2, color=C["fedavg"], label="uniform dropout")
    _, rows = table(S, "dropout_biased")
    if rows:
        ax.errorbar([v for v, _ in rows], [s["success_mean"] for _, s in rows],
                    yerr=np.array([[s["success_mean"] - s["ci_low"], s["ci_high"] - s["success_mean"]]
                                   for _, s in rows]).T,
                    marker="D", ms=4, capsize=2, ls="none", color=C["alt"], label="far-side robots drop more")
    ax.set_xlabel("Dropout probability p")
    ax.set_ylabel("Success rate")
    ax.set_title("(c) Node dropout")
    ref_lines(ax, S)
    ax.legend(loc="lower left", fontsize=6.5)

    # (d) energy
    ax = axes[1, 1]
    _, rows = table(S, "energy")
    if rows:
        ax.errorbar([v for v, _ in rows], [s["success_mean"] for _, s in rows],
                    yerr=np.array([[s["success_mean"] - s["ci_low"], s["ci_high"] - s["success_mean"]]
                                   for _, s in rows]).T,
                    marker="o", ms=4, capsize=2, color=C["fedavg"], label="training budget per round")
        ax.set_xscale("log")
        ax.set_xticks([v for v, _ in rows])
        ax.set_xticklabels([f"{v:g}" for v, _ in rows])
    ax.set_xlabel("Compute budget (fraction of a full local round, log)")
    ax.set_title("(d) Finite energy per round")
    ref_lines(ax, S)
    ax.legend(loc="lower right", fontsize=6.5)

    for ax in axes.flat:
        ax.set_ylim(-0.03, 1.05)
    axes[0, 0].set_ylabel("Success rate")
    fig.suptitle("Four IoT stressors on one fleet (8 robots, alpha = 0.3, 3 seeds, 95% CI)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_iot_stressors.png")
    plt.close(fig)


def fig_chunking(S):
    _, rows = table(S, "chunking")
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(4.2, 2.9))
    xs = [v for v, _ in rows]
    ax.errorbar(xs, [s["success_mean"] for _, s in rows],
                yerr=np.array([[s["success_mean"] - s["ci_low"], s["ci_high"] - s["success_mean"]] for _, s in rows]).T,
                marker="o", capsize=2, color=C["fedavg"])
    ax.set_xscale("log", base=2)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{v}\n{s['forward_passes_per_episode']:.0f} passes\n{s['inference_flops_per_episode'] / 1e6:.1f} MFLOP"
                        for v, s in rows], fontsize=6.5)
    ax.set_xlabel("Actions executed per forward pass (n_action_steps)")
    ax.set_ylabel("Success rate")
    ax.set_ylim(-0.03, 1.05)
    ax.set_title("Action chunking: inference compute vs success")
    fig.tight_layout()
    fig.savefig(FIG / "fig3_chunking.png")
    plt.close(fig)


def fig_embodiment(S):
    fed = S.get(("embodiment", "embodiment_mode", json.dumps("mixed"), "fedavg"))
    if not fed:
        return
    embs = list(fed["per_embodiment"])
    loc = S.get(("embodiment", "embodiment_mode", json.dumps("mixed"), "local"))
    cen = S.get(("embodiment", "embodiment_mode", json.dumps("mixed"), "centralised"))
    # Episodes behind each bar: every body gets 1/7 of the fleet evaluation per seed;
    # a local robot is evaluated alone on its own body.
    n_fleet = fed["episodes"] // len(embs)
    n_local = loc["episodes"] // len(embs) if loc else 0
    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    w = 0.26
    x = np.arange(len(embs))
    bars = [(cen and [cen["per_embodiment"][e] for e in embs], n_fleet, -w, "centralised", LABEL["centralised"]),
            ([fed["per_embodiment"][e] for e in embs], n_fleet, 0.0, "fedavg", "FedAvg"),
            (loc and loc.get("per_robot_success", [])[: len(embs)], n_local, w, "local", "Local only")]
    for vals, n, dx, key, lab in bars:
        if not vals:
            continue
        ci = np.array([wilson_interval(int(round(v * n)), n) for v in vals])
        yerr = np.array([np.maximum(0, np.array(vals) - ci[:, 0]), np.maximum(0, ci[:, 1] - np.array(vals))])
        ax.bar(x + dx, vals, w * 0.92, color=C[key], label=f"{lab} (n={n}/body)", yerr=yerr,
               error_kw={"elinewidth": 0.8, "capsize": 1.5, "ecolor": "#555555"})
    ax.set_xticks(x)
    ax.set_xticklabels([e.replace("+", "\n") for e in embs], fontsize=7)
    ax.set_ylabel("Success rate")
    ax.set_ylim(0, 1.12)
    ax.grid(axis="x", visible=False)
    ax.set_title("Embodiment heterogeneity: 7 robots, 7 bodies, one shared policy (per body, 95% CI)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    fig.tight_layout()
    fig.savefig(FIG / "fig4_embodiment.png")
    plt.close(fig)


def fig_fleet_size(S):
    fig, ax = plt.subplots(figsize=(3.8, 2.8))
    for alg in ("centralised", "fedavg"):
        _, rows = table(S, "fleet_size", alg)
        if rows:
            ax.errorbar([v for v, _ in rows], [s["success_mean"] for _, s in rows],
                        yerr=np.array([[s["success_mean"] - s["ci_low"], s["ci_high"] - s["success_mean"]]
                                       for _, s in rows]).T,
                        marker="o", capsize=2, color=C[alg], label=LABEL[alg])
    ax.set_xticks([4, 8, 16])
    ax.set_xlabel("Robots in the fleet (25 demos each)")
    ax.set_ylabel("Success rate")
    ax.set_ylim(-0.03, 1.05)
    ax.set_title("Fleet size")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "fig5_fleet_size.png")
    plt.close(fig)


def fig_curves(S):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for alg in ("centralised", "fedavg"):
        s = S.get(("curves", "alpha", "0.3", alg))
        if not s:
            continue
        axes[0].plot(range(1, len(s["val_curve"]) + 1), s["val_curve"], color=C[alg], label=LABEL[alg])
        if "curve" in s:
            axes[1].plot(s["curve"]["round"], s["curve"]["success"], marker="o", ms=3, color=C[alg], label=LABEL[alg])
    for exp, col, lab in (("staleness", C["alt"], "FedAvg, max staleness 8"),):
        s = S.get((exp, "max_delay", "8", "fedavg"))
        if s:
            axes[0].plot(range(1, len(s["val_curve"]) + 1), s["val_curve"], color=col, label=lab, lw=1)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Round")
    axes[0].set_ylabel("Validation BC loss (log)")
    axes[0].set_title("Convergence (held-out demos)")
    axes[1].set_xlabel("Round")
    axes[1].set_ylabel("Success rate")
    axes[1].set_ylim(-0.03, 1.05)
    axes[1].set_title("Closed-loop success during training")
    for ax in axes:
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "fig6_convergence.png")
    plt.close(fig)


def fmt_pct(s):
    return f"{100 * s['success_mean']:.0f}% [{100 * s['ci_low']:.0f}, {100 * s['ci_high']:.0f}]"


def markdown(S) -> str:
    out = ["# Results", "",
           "Generated by `python -m scripts.make_figures` from `results/runs/`. Success rate is the mean over "
           "seeds; brackets are the 95% Wilson interval over all evaluation episodes pooled across seeds; "
           "+- is the seed-to-seed standard deviation.", ""]
    exps = list(dict.fromkeys(e for (e, k, v, a) in S))
    for exp in exps:
        key = next(k for (e, k, v, a) in S if e == exp)
        algs = list(dict.fromkeys(a for (e, k, v, a) in S if e == exp))
        out += [f"## {exp}", "", f"| {key} | " + " | ".join(algs) + " | uplink / update | val loss (fedavg) |",
                "|---|" + "---|" * (len(algs) + 2)]
        vals = sorted({v for (e, k, v, a) in S if e == exp},
                      key=lambda v: (json.loads(v) is None, json.loads(v) if not isinstance(json.loads(v), str) else 0))
        for v in vals:
            cells = []
            for a in algs:
                s = S.get((exp, key, v, a))
                cells.append(f"{fmt_pct(s)} +-{100 * s['success_std']:.0f}" if s else "")
            ref = S.get((exp, key, v, "fedavg")) or S.get((exp, key, v, algs[0]))
            up = f"{ref['uplink_bytes_per_update'] / 1e3:.1f} kB" if ref and "uplink_bytes_per_update" in ref else "-"
            out.append(f"| {'IID' if v == 'null' else json.loads(v)} | " + " | ".join(cells)
                       + f" | {up} | {ref['val_loss']:.4f} |")
        out.append("")
    out += per_zone_tables(S)
    return "\n".join(out)


def per_zone_tables(S) -> list:
    """Success by table zone: does a stressor hurt some zones more than others?"""
    from src.fleet.heterogeneity import ZONES
    out = ["## Per-zone success (FedAvg)", "",
           "Mean over seeds of the success rate in each table zone (12 evaluation episodes per zone "
           "per seed). Biased dropout silences robots whose dominant zone is a far zone.", "",
           "| experiment | setting | " + " | ".join(ZONES) + " |", "|---|---|" + "---|" * len(ZONES)]
    for exp in ("noniid", "dropout", "dropout_biased"):
        _, rows = table(S, exp)
        for v, s in rows:
            if "per_zone" in s:
                out.append(f"| {exp} | {'IID' if v is None else v} | "
                           + " | ".join(f"{100 * s['per_zone'].get(z, float('nan')):.0f}%" for z in ZONES) + " |")
    return out + [""]


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    groups = load_runs()
    if not groups:
        raise SystemExit("no results in results/runs - run scripts.run_experiments first")
    S = {k: summarise_group(v) for k, v in groups.items()}
    flat = [{"experiment": e, "key": k, "value": json.loads(v), "algorithm": a, **s}
            for (e, k, v, a), s in S.items()]
    (OUT / "results.json").write_text(json.dumps(flat, indent=1) + "\n")
    (OUT / "RESULTS.md").write_text(markdown(S) + "\n")
    for f in (fig_noniid, fig_iot, fig_chunking, fig_embodiment, fig_fleet_size, fig_curves):
        f(S)
    print(f"{len(groups)} groups from {sum(len(v) for v in groups.values())} runs -> {OUT}")


if __name__ == "__main__":
    main()
