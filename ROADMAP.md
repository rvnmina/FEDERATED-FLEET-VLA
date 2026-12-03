# Roadmap — Federated Fleet VLA · 30-day daily plan

Every checkbox is one commit's worth of work. Push at the end of each day.

## Week 1 — Environment & baseline setup (M1 kickoff)

- [x] Day 01 — Repo bootstrap: LICENSE, .gitignore, requirements.txt, empty test hits
- [ ] Day 02 — Install MuJoCo 3.9 + robosuite 1.5.2 on Mac; verify with viewer smoke test *(installed; viewer check optional)*
- [x] Day 03 — Add `src/fleet/simulator.py` — wrap robosuite `SingleArmEnv` with seedable reset
- [x] Day 04 — Add `src/utils/seed.py` and `src/utils/instrument.py` — fixed seeds; JSONL metrics (wall-clock, memory, payload bytes)
- [x] Day 05 — Add `configs/single_robot.yaml` + `scripts/run_baseline.py` — CLI that loads one task
- [x] Day 06 — Install LeRobot + SmolVLA; `src/policy/smolvla_wrapper.py` — load, forward, save
- [x] Day 07 — First end-to-end rollout on one manipulation task, log success rate
- [x] Day 07a — observation adapter

## Week 2 — Heterogeneous fleet, centralised (M2)

- [x] Day 08 — `src/fleet/heterogeneity.py` — non-IID distribution per robot *(spatial: Dirichlet over 4 table zones; Lift has one object class — see docs/method.md §3)*
- [x] Day 09 — `configs/fleet_4.yaml`, `configs/fleet_8.yaml` — N-robot fleet configs (+ `fleet_7_mixed.yaml`)
- [x] Day 10 — `scripts/run_baseline.py --centralised` — pool all robots' data, train
- [x] Day 11 — First 4-robot centralised run; log per-robot and pooled success rates *(`fleet_size` sweep)*
- [x] Day 12 — Add embodiment variation: different gripper types in `heterogeneity.py` *(7 verified arm+gripper pairs)*
- [x] Day 13 — First 8-robot centralised run; compare against 4-robot ceiling
- [x] Day 14 — Write `docs/method.md` M2 section; commit weekly summary

## Week 3 — Federated layer + first IoT stressor (M3 part 1)

- [x] Day 15 — `src/federated/fedavg.py` — hand-rolled FedAvg, ~200 lines, tested
- [x] Day 16 — `tests/test_fedavg.py` — parity test: FedAvg over 1 client = centralised
- [x] Day 17 — `scripts/run_fedavg.py` — CLI wrapper, log per-round convergence
- [x] Day 18 — First FedAvg run; measure gap to centralised ceiling *(N = 8 base, N = 4/8/16 in `fleet_size`)*
- [x] Day 19 — `src/federated/compress.py` — top-k gradient sparsification (bandwidth cap)
- [x] Day 20 — `scripts/run_iot_stress.py --stressor bandwidth` — first bandwidth-cap sweep
- [x] Day 21 — Plot bandwidth-vs-accuracy curve; commit to `benchmarks/` *(N = 8)*

## Week 4 — Remaining stressors & writeup

- [x] Day 22 — `src/federated/stale.py` — async delayed updates with configurable delay
- [x] Day 23 — Staleness sweep, naive and discounted; add to `benchmarks/` *(N = 8)*
- [x] Day 24 — `src/federated/dropout.py` — random node dropout mid-round
- [x] Day 25 — Dropout sweep, uniform and connectivity-biased *(N = 8)*
- [x] Day 26 — `src/federated/energy.py` — finite compute budget per round
- [x] Day 27 — Energy sweep (training budget) + action-chunking sweep (inference) *(N = 8)*
- [x] Day 28 — Combined 4-panel plot: all four stressors on one figure
- [x] Day 29 — Write `docs/evidence.md` — cite every result and its data-generating command
- [x] Day 30 — README overhaul with results section *(tag v0.1.0 once this lands on `main`)*

## Beyond Day 30 (M4 — the workshop paper)

- Split-inference across the VLA action head; scaled runs to N=16; comparison to CHORUS baseline; paper draft.
- Run `python -m scripts.run_smolvla_fleet --device mps` on the Mac and record SmolVLA's trainable fraction, payload and step time (the systems table).

---

**Commit cadence:** aim for 1–3 commits/day. Small, focused commits are better than end-of-week bundles — the graph reads as sustained engineering, not a burst.

**Commit message convention:**
```
[area] short imperative — one line
```
e.g., `[federated] FedAvg parity test — trivial case matches centralised`
