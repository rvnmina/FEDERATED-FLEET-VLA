# Evidence

Every number in `benchmarks/RESULTS.md`, the figures and the README, with the command that
produced it. Nothing here was edited by hand: this file is generated from
`benchmarks/results.json` and `configs/sweeps.yaml`.

## Provenance

* **Code:** commit `468226a` on branch `study/days-08-30` (the sweep ran on this tree).
  Later commits change figure formatting, documentation, the Wilson endpoints at 0/n and n/n
  (exactly 0 and 1 instead of a hair inside), and add local-only training FLOPs to
  `totals.train_flops`, which the local runs in this sweep report as 0. No success rate changes.
* **Data:** `python -m scripts.collect_demos` (train seed 101, val seed 202):
  1,800 train episodes (87,561 steps), 228 val episodes, 7 bodies x 4 zones.
* **Runs:** `python -m scripts.run_experiments --workers 4` -> `results/runs/<experiment>/`,
  one JSON per run holding its full config, fleet statistics, per-round history and evaluation.
* **Tables and figures:** `python -m scripts.make_figures` -> `benchmarks/`.
* **Seeds:** 0, 1, 2 for every setting. Evaluation scenes use seed 5000 + run seed.
* **Environment:** Linux container, Python 3.13, torch CPU, MuJoCo 3.9.0, robosuite 1.5.2, 4 cores.

Reproduce a single experiment: `python -m scripts.run_experiments --only <experiment>` then
`python -m scripts.make_figures`. Reproduce a single run:
`python -m scripts.run_fedavg --config configs/fleet_8.yaml --seed <k> --set <key>=<value>`

Brackets are 95% Wilson intervals over all evaluation episodes pooled across seeds.

## `noniid`

* Varies `alpha`; fixed overrides: `{"prox_mu": 0.01}`; algorithms: fedavg, fedprox, centralised, local.
* Command: `python -m scripts.run_experiments --only noniid`
* Files: `results/runs/noniid/alpha=<value>__<algorithm>__seed<k>.json`
* Figure: `benchmarks/figures/fig1_noniid.png`

| value | algorithm | success | successes / episodes | seeds |
|---|---|---|---|---|
| 0.05 | centralised | 93.1% [87.7, 96.2] | 134 / 144 | 3 |
| 0.05 | fedavg | 89.6% [83.5, 93.6] | 129 / 144 | 3 |
| 0.05 | fedprox | 86.1% [79.5, 90.8] | 124 / 144 | 3 |
| 0.05 | local | 60.4% [55.4, 65.2] | 232 / 384 | 3 |
| 0.1 | centralised | 100.0% [97.4, 100.0] | 144 / 144 | 3 |
| 0.1 | fedavg | 92.4% [86.8, 95.7] | 133 / 144 | 3 |
| 0.1 | fedprox | 84.7% [78.0, 89.7] | 122 / 144 | 3 |
| 0.1 | local | 70.1% [65.3, 74.4] | 269 / 384 | 3 |
| 0.3 | centralised | 87.5% [81.1, 91.9] | 126 / 144 | 3 |
| 0.3 | fedavg | 91.0% [85.2, 94.6] | 131 / 144 | 3 |
| 0.3 | fedprox | 90.3% [84.3, 94.1] | 130 / 144 | 3 |
| 0.3 | local | 74.2% [69.6, 78.3] | 285 / 384 | 3 |
| 1.0 | centralised | 98.6% [95.1, 99.6] | 142 / 144 | 3 |
| 1.0 | fedavg | 94.4% [89.4, 97.2] | 136 / 144 | 3 |
| 1.0 | fedprox | 81.2% [74.1, 86.8] | 117 / 144 | 3 |
| 1.0 | local | 85.2% [81.3, 88.4] | 327 / 384 | 3 |
| 10.0 | centralised | 95.1% [90.3, 97.6] | 137 / 144 | 3 |
| 10.0 | fedavg | 96.5% [92.1, 98.5] | 139 / 144 | 3 |
| 10.0 | fedprox | 90.3% [84.3, 94.1] | 130 / 144 | 3 |
| 10.0 | local | 83.9% [79.8, 87.2] | 322 / 384 | 3 |
| IID | centralised | 82.6% [75.6, 88.0] | 119 / 144 | 3 |
| IID | fedavg | 90.3% [84.3, 94.1] | 130 / 144 | 3 |
| IID | fedprox | 86.1% [79.5, 90.8] | 124 / 144 | 3 |
| IID | local | 81.0% [76.8, 84.6] | 311 / 384 | 3 |

## `bandwidth`

* Varies `topk_density`; fixed overrides: `none`; algorithms: fedavg.
* Command: `python -m scripts.run_experiments --only bandwidth`
* Files: `results/runs/bandwidth/topk_density=<value>__<algorithm>__seed<k>.json`
* Figure: `benchmarks/figures/fig2_iot_stressors.png (a)`

| value | algorithm | success | successes / episodes | seeds |
|---|---|---|---|---|
| 0.001 | fedavg | 67.4% [59.3, 74.5] | 97 / 144 | 3 |
| 0.003 | fedavg | 79.9% [72.6, 85.6] | 115 / 144 | 3 |
| 0.01 | fedavg | 83.3% [76.4, 88.5] | 120 / 144 | 3 |
| 0.03 | fedavg | 93.1% [87.7, 96.2] | 134 / 144 | 3 |
| 0.1 | fedavg | 96.5% [92.1, 98.5] | 139 / 144 | 3 |
| 0.3 | fedavg | 95.1% [90.3, 97.6] | 137 / 144 | 3 |
| 1.0 | fedavg | 91.0% [85.2, 94.6] | 131 / 144 | 3 |

## `bandwidth_no_ef`

* Varies `topk_density`; fixed overrides: `{"error_feedback": false}`; algorithms: fedavg.
* Command: `python -m scripts.run_experiments --only bandwidth_no_ef`
* Files: `results/runs/bandwidth_no_ef/topk_density=<value>__<algorithm>__seed<k>.json`
* Figure: `benchmarks/figures/fig2_iot_stressors.png (a)`

| value | algorithm | success | successes / episodes | seeds |
|---|---|---|---|---|
| 0.003 | fedavg | 0.0% [0.0, 2.6] | 0 / 144 | 3 |
| 0.01 | fedavg | 13.9% [9.2, 20.5] | 20 / 144 | 3 |
| 0.03 | fedavg | 79.2% [71.8, 85.0] | 114 / 144 | 3 |
| 0.1 | fedavg | 91.0% [85.2, 94.6] | 131 / 144 | 3 |

## `quantise`

* Varies `value_bits`; fixed overrides: `none`; algorithms: fedavg.
* Command: `python -m scripts.run_experiments --only quantise`
* Files: `results/runs/quantise/value_bits=<value>__<algorithm>__seed<k>.json`
* Figure: `benchmarks/figures/fig2_iot_stressors.png (a)`

| value | algorithm | success | successes / episodes | seeds |
|---|---|---|---|---|
| 8 | fedavg | 91.0% [85.2, 94.6] | 131 / 144 | 3 |
| 16 | fedavg | 91.0% [85.2, 94.6] | 131 / 144 | 3 |
| 32 | fedavg | 91.0% [85.2, 94.6] | 131 / 144 | 3 |

## `staleness`

* Varies `max_delay`; fixed overrides: `none`; algorithms: fedavg.
* Command: `python -m scripts.run_experiments --only staleness`
* Files: `results/runs/staleness/max_delay=<value>__<algorithm>__seed<k>.json`
* Figure: `benchmarks/figures/fig2_iot_stressors.png (b), fig6_convergence.png`

| value | algorithm | success | successes / episodes | seeds |
|---|---|---|---|---|
| 0 | fedavg | 91.0% [85.2, 94.6] | 131 / 144 | 3 |
| 1 | fedavg | 93.1% [87.7, 96.2] | 134 / 144 | 3 |
| 2 | fedavg | 88.2% [81.9, 92.5] | 127 / 144 | 3 |
| 4 | fedavg | 59.0% [50.9, 66.7] | 85 / 144 | 3 |
| 8 | fedavg | 13.9% [9.2, 20.5] | 20 / 144 | 3 |

## `staleness_discounted`

* Varies `max_delay`; fixed overrides: `{"staleness_beta": 0.5}`; algorithms: fedavg.
* Command: `python -m scripts.run_experiments --only staleness_discounted`
* Files: `results/runs/staleness_discounted/max_delay=<value>__<algorithm>__seed<k>.json`
* Figure: `benchmarks/figures/fig2_iot_stressors.png (b)`

| value | algorithm | success | successes / episodes | seeds |
|---|---|---|---|---|
| 1 | fedavg | 88.9% [82.7, 93.0] | 128 / 144 | 3 |
| 2 | fedavg | 85.4% [78.7, 90.3] | 123 / 144 | 3 |
| 4 | fedavg | 90.3% [84.3, 94.1] | 130 / 144 | 3 |
| 8 | fedavg | 100.0% [97.4, 100.0] | 144 / 144 | 3 |

## `dropout`

* Varies `dropout_p`; fixed overrides: `none`; algorithms: fedavg.
* Command: `python -m scripts.run_experiments --only dropout`
* Files: `results/runs/dropout/dropout_p=<value>__<algorithm>__seed<k>.json`
* Figure: `benchmarks/figures/fig2_iot_stressors.png (c)`

| value | algorithm | success | successes / episodes | seeds |
|---|---|---|---|---|
| 0.0 | fedavg | 91.0% [85.2, 94.6] | 131 / 144 | 3 |
| 0.25 | fedavg | 95.8% [91.2, 98.1] | 138 / 144 | 3 |
| 0.5 | fedavg | 90.3% [84.3, 94.1] | 130 / 144 | 3 |
| 0.75 | fedavg | 93.8% [88.5, 96.7] | 135 / 144 | 3 |
| 0.9 | fedavg | 88.9% [82.7, 93.0] | 128 / 144 | 3 |

## `dropout_biased`

* Varies `dropout_p`; fixed overrides: `{"dropout_mode": "biased"}`; algorithms: fedavg.
* Command: `python -m scripts.run_experiments --only dropout_biased`
* Files: `results/runs/dropout_biased/dropout_p=<value>__<algorithm>__seed<k>.json`
* Figure: `benchmarks/figures/fig2_iot_stressors.png (c)`

| value | algorithm | success | successes / episodes | seeds |
|---|---|---|---|---|
| 0.25 | fedavg | 97.2% [93.1, 98.9] | 140 / 144 | 3 |
| 0.5 | fedavg | 98.6% [95.1, 99.6] | 142 / 144 | 3 |

## `energy`

* Varies `compute_fraction`; fixed overrides: `{"compute_spread": 0.5}`; algorithms: fedavg.
* Command: `python -m scripts.run_experiments --only energy`
* Files: `results/runs/energy/compute_fraction=<value>__<algorithm>__seed<k>.json`
* Figure: `benchmarks/figures/fig2_iot_stressors.png (d)`

| value | algorithm | success | successes / episodes | seeds |
|---|---|---|---|---|
| 0.05 | fedavg | 91.7% [86.0, 95.2] | 132 / 144 | 3 |
| 0.1 | fedavg | 100.0% [97.4, 100.0] | 144 / 144 | 3 |
| 0.25 | fedavg | 91.7% [86.0, 95.2] | 132 / 144 | 3 |
| 0.5 | fedavg | 92.4% [86.8, 95.7] | 133 / 144 | 3 |
| 1.0 | fedavg | 97.2% [93.1, 98.9] | 140 / 144 | 3 |

## `chunking`

* Varies `n_action_steps`; fixed overrides: `none`; algorithms: fedavg.
* Command: `python -m scripts.run_experiments --only chunking`
* Files: `results/runs/chunking/n_action_steps=<value>__<algorithm>__seed<k>.json`
* Figure: `benchmarks/figures/fig3_chunking.png`

| value | algorithm | success | successes / episodes | seeds |
|---|---|---|---|---|
| 1 | fedavg | 91.0% [85.2, 94.6] | 131 / 144 | 3 |
| 2 | fedavg | 96.5% [92.1, 98.5] | 139 / 144 | 3 |
| 4 | fedavg | 100.0% [97.4, 100.0] | 144 / 144 | 3 |
| 8 | fedavg | 100.0% [97.4, 100.0] | 144 / 144 | 3 |

## `embodiment`

* Varies `embodiment_mode`; fixed overrides: `{"n_robots": 7, "alpha": null, "eval_episodes": 56}`; algorithms: fedavg, centralised, local.
* Command: `python -m scripts.run_experiments --only embodiment`
* Files: `results/runs/embodiment/embodiment_mode=<value>__<algorithm>__seed<k>.json`
* Figure: `benchmarks/figures/fig4_embodiment.png`

| value | algorithm | success | successes / episodes | seeds |
|---|---|---|---|---|
| mixed | centralised | 78.6% [71.8, 84.1] | 132 / 168 | 3 |
| same | centralised | 92.3% [87.2, 95.4] | 155 / 168 | 3 |
| mixed | fedavg | 86.9% [81.0, 91.2] | 146 / 168 | 3 |
| same | fedavg | 90.5% [85.1, 94.1] | 152 / 168 | 3 |
| mixed | local | 83.6% [79.3, 87.2] | 281 / 336 | 3 |
| same | local | 81.2% [76.7, 85.1] | 273 / 336 | 3 |

## `fleet_size`

* Varies `n_robots`; fixed overrides: `none`; algorithms: fedavg, centralised.
* Command: `python -m scripts.run_experiments --only fleet_size`
* Files: `results/runs/fleet_size/n_robots=<value>__<algorithm>__seed<k>.json`
* Figure: `benchmarks/figures/fig5_fleet_size.png`

| value | algorithm | success | successes / episodes | seeds |
|---|---|---|---|---|
| 4 | centralised | 88.9% [82.7, 93.0] | 128 / 144 | 3 |
| 4 | fedavg | 90.3% [84.3, 94.1] | 130 / 144 | 3 |
| 8 | centralised | 87.5% [81.1, 91.9] | 126 / 144 | 3 |
| 8 | fedavg | 91.0% [85.2, 94.6] | 131 / 144 | 3 |
| 16 | centralised | 88.2% [81.9, 92.5] | 127 / 144 | 3 |
| 16 | fedavg | 93.1% [87.7, 96.2] | 134 / 144 | 3 |

## `curves`

* Varies `alpha`; fixed overrides: `{"eval_every": 5}`; algorithms: fedavg, centralised.
* Command: `python -m scripts.run_experiments --only curves`
* Files: `results/runs/curves/alpha=<value>__<algorithm>__seed<k>.json`
* Figure: `benchmarks/figures/fig6_convergence.png`

| value | algorithm | success | successes / episodes | seeds |
|---|---|---|---|---|
| 0.3 | centralised | 87.5% [81.1, 91.9] | 126 / 144 | 3 |
| 0.3 | fedavg | 91.0% [85.2, 94.6] | 131 / 144 | 3 |

