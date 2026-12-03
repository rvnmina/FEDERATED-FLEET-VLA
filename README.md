# Federated Fleet Learning for Embodied Agents under IoT Constraints

Federated learning across a simulated fleet of heterogeneous robots, with a controlled study of four IoT stress axes — **bandwidth caps, stale updates, node dropout, and finite per-round energy** — that the literature names as open but has not measured together on one fleet.

> **Status:** M1–M3 complete (Days 1–30): 231 experiments, every figure reproducible from one command. M4 (split inference on the VLA action head) is next.
> **Runs on:** a laptop CPU. The whole study takes about an hour on 4 cores; no GPU needed.

---

## Results

231 runs: 77 settings × 3 seeds, 8 robots, α = 0.3 unless stated, 40 rounds. Success = closed-loop lift on 48 unseen scenes per run, cycling over every table zone (and body). Brackets: 95 % Wilson interval over the 144 pooled episodes. Full tables: [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md); provenance of every number: [`docs/evidence.md`](docs/evidence.md).

![Four IoT stressors](benchmarks/figures/fig2_iot_stressors.png)

**What the study found**

1. **Collaboration pays most when data is most skewed, and FedAvg collects it.** Robots training alone fall from 81–85 % (α ≥ 1) to 60 % [55, 65] at α = 0.05; FedAvg stays at 90–97 % at every α, within the run-to-run spread of the pooled-data ceiling itself (83–100 %). FedProx (μ = 0.01) never beat FedAvg. ([fig1](benchmarks/figures/fig1_noniid.png))
2. **Two constraints break learning; both have a one-line fix.**
   * *Staleness*: naive asynchronous FedAvg holds to a delay of 2 rounds (88 %) and then collapses: 59 % [51, 67] at 4, 14 % [9, 20] at 8. Discounting stale updates by (1+τ)^−0.5 *with the step normalised by Σ n_k* restores 90 % and 100 % [97, 100]. The usual normalisation by the discounted weights cancels the discount and fixes nothing.
   * *Sparsification without error feedback*: 14 % at 1 % density and 0 % at 0.3 %. With error feedback the same payloads give 83 % and 80 %.
3. **Bandwidth is cheap to cut.** Top-k with error feedback at 3 % density sends 20.5 kB instead of 341 kB per update (17× less) at 93 % [88, 96]; int8 quantisation (4× less) changes nothing measurable. Below 1 % density success degrades gradually (67 % at 0.1 %, 500× less).
4. **Dropout and small compute budgets cost nothing detectable here.** Up to 90 % of robots silent per round (up to 50 % when the silent ones are mostly far-zone robots) and down to 5 % of a local round (20× less training compute) all stay within noise of the ideal network, although validation loss rises (0.017 → 0.022 and 0.039).
5. **Action chunking is free accuracy and inference compute.** Executing 4 or 8 actions per forward pass gives 100 % [97, 100] with 4–8× fewer forward passes.
6. **Seven different bodies share one policy.** Mixed-embodiment FedAvg: 87 % [81, 91] (same-body fleet: 90 %); every body ≥ 83 %. ([fig4](benchmarks/figures/fig4_embodiment.png))

**Read with care.** Individual runs are bimodal (most reach 95–100 %, an occasional run of any algorithm lands at 50–75 %), so seed-to-seed spread is up to ±16 points and differences under ~10 points are not detectable. The low-dimensional Lift task is easy enough that several stressed settings score at the ceiling; a harder task would separate them further. The sweeps use the small student policy; SmolVLA's payload and step time come from `scripts/run_smolvla_fleet.py` on a Mac.

| Stressor | Setting that is still safe | Setting where it breaks | Fix |
|---|---|---|---|
| Bandwidth (top-k + EF) | 3 % density, 20 kB/update: 93 % | 0.1 %: 67 % | error feedback is essential |
| Quantisation | int8, 85 kB: 91 % | none seen | — |
| Staleness (naive) | max delay 2: 88 % | delay 4: 59 %, delay 8: 14 % | discount + Σn normaliser: 90 %, 100 % |
| Dropout | p = 0.9: 89 % | none seen | — |
| Energy (training) | 5 % of a round: 92 % | none seen | — |
| Chunking (inference) | 8 actions / pass: 100 % | none seen | — |

---

## What this project builds

* **A simulated fleet** of 4 / 8 / 16 robots in MuJoCo + robosuite doing the Lift task, each with its own private demonstrations. Two kinds of heterogeneity: *spatial* (each robot's cube positions come from its own Dirichlet(α) mix of four table zones) and *embodiment* (seven verified arm + gripper pairs).
* **A hand-written FedAvg** (`src/federated/fedavg.py`, no framework) with FedProx, a centralised ceiling and a local-only floor, all at matched compute. A parity test proves one-client FedAvg equals local training.
* **Four IoT stressors inside the aggregation loop**: top-k sparsification with error feedback and fp16/int8 quantisation (bytes counted exactly, indices included); asynchronous staleness with an optional discount; uniform and connectivity-biased dropout; a per-round compute budget, plus action chunking for inference energy.
* **Honest evaluation**: closed-loop success in the simulator on unseen scenes, stratified over every zone and every body, 3 seeds per setting, 95 % Wilson intervals.
* **SmolVLA (450M)** through LeRobot for the numbers that depend on the real model's size (trainable fraction, payload, step time), with the *same* FedAvg and compression code (`scripts/run_smolvla_fleet.py`, run on the Mac).

The sweeps train a small chunked-MLP student (85k parameters) because 231 SmolVLA fine-tunings do not fit on a CPU; the federated questions concern the optimisation loop, which the small model answers. See [`docs/method.md`](docs/method.md) for the full method and its limitations.

---

## Method in one table

| Stage | What happens | Code |
|---|---|---|
| Collect | Scripted 4-phase expert, DART noise, successful episodes only: 1,800 train / 228 val episodes over 7 bodies × 4 zones | `scripts/collect_demos.py`, `src/fleet/expert.py`, `src/fleet/demos.py` |
| Partition | Each robot: zone mix ~ Dirichlet(α), 25 episodes, dealt without reuse | `src/fleet/heterogeneity.py` |
| Train | centralised · local · FedAvg · FedProx, 40 rounds × 2 local epochs | `src/federated/runner.py`, `client.py`, `fedavg.py` |
| Stress | bandwidth · staleness · dropout · energy, one at a time | `compress.py`, `stale.py`, `dropout.py`, `energy.py` |
| Evaluate | 48 closed-loop episodes on new scenes, every zone and body | `src/evaluate/rollout.py`, `stats.py` |
| Summarise | figures + tables over 3 seeds | `scripts/make_figures.py` → `benchmarks/` |

---

## Quick start

```bash
# 1. Environment (Python 3.12; on Apple Silicon use an arm64 Python)
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps -r requirements-sim.txt   # robosuite; see note in requirements.txt
pytest -q

# 2. Demonstrations (~5-10 min on 4 cores) -> data/demos/
python -m scripts.collect_demos

# 3. One run: 8 robots, alpha = 0.3, ideal network
python -m scripts.run_fedavg --config configs/fleet_8.yaml --verbose
python -m scripts.run_fedavg --config configs/fleet_8.yaml --algorithm centralised
python -m scripts.run_fedavg --config configs/fleet_8.yaml --set topk_density=0.01

# 4. One stressor, several levels
python -m scripts.run_iot_stress --config configs/fleet_8.yaml --stressor stale --seeds 0 1 2

# 5. The whole study (231 runs, resumable) and every figure
python -m scripts.run_experiments
python -m scripts.make_figures          # -> benchmarks/RESULTS.md, benchmarks/figures/

# 6. SmolVLA payload and step time (needs the Hugging Face download; Mac)
python -m scripts.run_smolvla_fleet --device mps
```

Every number in `benchmarks/` reproduces from step 5 with fixed seeds; [`docs/evidence.md`](docs/evidence.md) maps each one to its command and result file.

---

## Repository layout

```
federated-fleet-vla/
├── src/
│   ├── fleet/          simulator wrapper, non-IID splits + embodiments, scripted expert, demo pools
│   ├── policy/         low-dim student (MLP, action chunking); SmolVLA adapter, wrapper, federated client
│   ├── federated/      FedAvg, FedProx, the four stressors, config, experiment runner
│   ├── evaluate/       stratified closed-loop evaluation, Wilson / bootstrap intervals
│   └── utils/          seeding, headless rendering, instrumentation
├── configs/            fleet_4/8/7_mixed.yaml, sweeps.yaml (every experiment)
├── scripts/            collect_demos, run_fedavg, run_experiments, make_figures, run_iot_stress, run_smolvla_fleet
├── benchmarks/         RESULTS.md, results.json, figures/   (committed)
├── docs/               method.md, evidence.md, references.md
└── tests/              97 tests incl. FedAvg parity, error feedback, end-to-end simulator runs
```

`data/` and `results/` are not in git; regenerate them with steps 2 and 5.

---

## Stack

| Component | Choice | Why |
|---|---|---|
| Physics + sim | MuJoCo 3.9 + robosuite 1.5.2 | Seeded, fast, many arms and grippers; macOS support |
| Policy (sweeps) | Chunked MLP student, 85k params | 231 runs on a CPU |
| Policy (systems numbers) | SmolVLA 450M via LeRobot 0.6.1 | VLA that runs on CPU / Apple Silicon |
| Federated layer | Hand-rolled FedAvg | Every stressor is an intervention inside the loop |

**Not on the stack:** PyBullet (unmaintained since 2022); Habitat-sim (no longer actively maintained); Isaac Sim/Lab (NVIDIA-only); π₀, GR00T-N1, OpenVLA (CUDA-only or multi-GPU).

---

## Papers this builds on

1. **CRML survey** — Wang, Li, Xie et al. (Jul 2025). *Federated Learning for Large-Scale Cloud Robotic Manipulation: Opportunities and Challenges.* [arXiv:2507.17903](https://arxiv.org/abs/2507.17903) — the problem statement.
2. **SmolVLA** — Shukor et al. (2025). *A vision-language-action model for affordable and efficient robotics.* [arXiv:2506.01844](https://arxiv.org/abs/2506.01844) — the policy.
3. **COHORT** — Atreya et al. (Mar 2026). [arXiv:2603.10436](https://arxiv.org/abs/2603.10436) — closest existing work; M4 extends its split inference to the VLA action head.
4. **CHORUS** — Doshi, Gao, Chen, Finn, Bohg (Jun 2026). [arXiv:2606.12352](https://arxiv.org/abs/2606.12352) — comparison arm for M4.
5. **FedAvg** — McMahan et al. (2017). [arXiv:1602.05629](https://arxiv.org/abs/1602.05629); **FedProx** — Li et al. (2020). [arXiv:1812.06127](https://arxiv.org/abs/1812.06127).

Full list, with the file each reference supports: [`docs/references.md`](docs/references.md).

---

## Roadmap

30-day plan in [`ROADMAP.md`](ROADMAP.md) (Days 1–30 done). Next: M4 split inference, and the SmolVLA systems table from the Mac.

---

## Citation

```bibtex
@misc{mina2026fedvla,
  author       = {Ravindra Mina},
  title        = {Federated Fleet Learning for Embodied Agents under IoT Constraints},
  year         = {2026},
  howpublished = {\url{https://github.com/rvnmina/federated-fleet-vla}},
  note         = {Work in progress}
}
```

## License

MIT — see [LICENSE](LICENSE).

---

*Maintained by [Ravindra Mina](https://github.com/rvnmina) · M.Tech (Artificial Intelligence), IIT Kharagpur*
