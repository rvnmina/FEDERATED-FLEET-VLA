# Method

This document says exactly what the experiments do, in the order the code does
it. Every number in [`benchmarks/RESULTS.md`](../benchmarks/RESULTS.md) comes
from the pipeline described here; [`evidence.md`](evidence.md) maps each
number to the command that produced it.

---

## 1. Task and simulator

| Item | Value | Where |
|---|---|---|
| Physics | MuJoCo 3.9 through robosuite 1.5.2 | `src/fleet/simulator.py` |
| Task | robosuite `Lift`: pick the cube up off the table (cube above table + 4 cm) | `RobotSim.is_success` |
| Controller | robosuite default `OSC_POSE`, delta mode, 20 Hz | `SimConfig.control_freq` |
| Action | 7-D in [-1, 1]: Δx, Δy, Δz (±5 cm per unit), Δrotation (3, held at 0), gripper (-1 open, +1 close) | `src/fleet/expert.py` |
| Cube spawn | uniform in a 30 × 30 cm square (half-width 0.15 m) around the table centre | `SimConfig.placement_half_width`, `heterogeneity.zone_region` |
| Episode seed | `seed × 1,000,000 + episode`, injected into robosuite's own RNG in place | `RobotSim.reset` |

robosuite's default spawn square is ±3 cm. That is too small for spatial
heterogeneity to mean anything, so the square is widened to ±15 cm and split
into four quadrants (**zones**): `near_right`, `near_left`, `far_right`,
`far_left` (near = towards the robot base, left = robot's left).

## 2. Demonstrations

A four-phase scripted expert (`LiftExpert`: approach 10 cm above the cube,
descend, close the gripper for 15 steps, lift to z = 1.05 m) produces the
demonstrations a teleoperator would on a real fleet. Its command is
Cartesian, so the same expert drives every arm.

**Embodiments.** Seven (arm, gripper) pairs, each checked at 100 % expert
success: Panda, IIWA+PandaGripper, UR5e+PandaGripper, Kinova3+PandaGripper,
Panda+Robotiq140, Panda+RethinkGripper, IIWA (default Robotiq 140).

**DART noise.** While collecting, the *executed* action is the expert action
plus Gaussian noise on x, y, z with σ ~ U(0, 0.3) per episode; the *label* is
always the clean expert action. The student therefore sees states slightly off
the expert's path, labelled with the way back (Laskey et al., 2017).

**Pools.** One pool per (embodiment, zone, split), collected once by
`python -m scripts.collect_demos` and stored as `.npz` under `data/demos/`:

| | Panda | each other body | total |
|---|---|---|---|
| train episodes per zone | 150 | 50 | 1,800 episodes, 87,561 steps |
| val episodes per zone | 15 | 7 | 228 episodes, 11,229 steps |

Only successful episodes are kept, plus 5 steps after success. Train seed 101,
val seed 202, evaluation seeds 5000+: the three never overlap.

## 3. The fleet: non-IID partitions

Each robot *k* gets 25 episodes. Its zone mix is a probability vector
p_k ~ Dirichlet(α, α, α, α); `alpha: null` means IID (p_k = ¼ everywhere).
Episodes are dealt from the pools without reuse (two robots never share an
experience); if a zone runs dry at tiny α the deal falls back to sampling with
replacement and the count is reported as `demos_reused`.

Because one α gives different skews on different seeds, every run also
reports the **heterogeneity index**: the mean total-variation distance
between each robot's zone mix and the fleet average,
H = (1/K) Σ_k ½‖p_k − p̄‖₁. H = 0 for IID; H → ¾ when every robot sees one zone.

**Embodiment heterogeneity** is a separate axis: `embodiment_mode: mixed` gives
robot *k* body *k mod 7*.

## 4. Student policy

The policy every experiment trains is deliberately small, so the 231-run
study fits on a laptop CPU:

* **Input** (19-D, `src/policy/lowdim.py`): end-effector position, canonical
  end-effector quaternion (sign fixed so q and −q map to the same input),
  gripper joint positions zero-padded to 6 (Panda reports 2, Robotiq 140
  reports 6), cube position, gripper-to-cube vector. Positions are in the
  world frame relative to the table centre and divided by 0.15 m. All
  normalisation constants are fixed, never estimated per client.
* **Network**: MLP 19 → 256 → 256 → 8 × 7 with GELU, `tanh` on the output.
  85,304 parameters, 341 kB in fp32 — the size of one dense update.
* **Action chunking**: one forward pass predicts the next 8 actions; at run
  time the first `n_action_steps` are executed before querying again
  (`ChunkRunner`, the same queue SmolVLA uses).
* **Loss**: mean-squared error to the expert's action chunk
  (behaviour cloning). Past the end of an episode the last action is repeated.

The observation includes the cube's position (robomimic's standard
"low_dim" setting). On a real robot that comes from a pose estimator; the
pixel-based SmolVLA path (`src/policy/smolvla_client.py`) does not use it.

## 5. Algorithms

All four share the same data, the same model and the **same total compute**
(40 rounds × 2 local epochs of optimiser steps per robot, batch 64, Adam
lr 1e-3, fresh optimiser every round):

| Algorithm | What it does | Role |
|---|---|---|
| `centralised` | Pool all robots' data, train one model | Ceiling: no privacy, no network |
| `local` | Each robot trains alone, is evaluated alone (own body, whole table) | Floor: no collaboration |
| `fedavg` | Each round: every robot trains from the global model, the server averages the deltas weighted by sample count | The method under study |
| `fedprox` | FedAvg + (μ/2)‖w − w_global‖² in each local loss, μ = 0.01 | Standard fix for client drift |

FedAvg is hand-written (`src/federated/fedavg.py`). A parity test
(`tests/test_fedavg.py`) checks that one-client FedAvg through the full
compress/aggregate path reproduces plain local training to 1e-5.

## 6. IoT stressors

Each sweep changes exactly one stressor from the ideal network.

| Stressor | Knob | Mechanism | Code |
|---|---|---|---|
| Bandwidth | `topk_density` ∈ {1 … 0.001} | Send only the largest-magnitude fraction of update entries. Error feedback keeps the unsent remainder on the robot and adds it to the next update. Wire size = values + min(4-byte index per value, 1-bit mask). | `compress.py` |
| Quantisation | `value_bits` ∈ {32, 16, 8} | fp32, fp16, or symmetric int8 with one fp32 scale | `compress.py` |
| Staleness | `max_delay` ∈ {0 … 8} | Each robot trains from the global model of τ ~ U{0..max_delay} rounds ago; its update lands now. Optional discount s(τ) = (1+τ)^−β, normalised by Σ n_k so it really shrinks the step. | `stale.py` |
| Dropout | `dropout_p` ∈ {0 … 0.9} | Each robot is silent with probability p per round. `biased`: far-zone robots drop at p(1+0.8), near-zone at p(1−0.8). | `dropout.py` |
| Energy | `compute_fraction` ∈ {1 … 0.05} | Each round a robot runs only that fraction of a full local round, jittered ±50 % per robot | `energy.py` |
| Inference compute | `n_action_steps` ∈ {1, 2, 4, 8} | Forward passes per episode drop by that factor | `mlp_policy.ChunkRunner` |

FLOPs are counted analytically: 2 × in × out per linear layer per sample,
×3 for a training step (forward + backward).

## 7. Evaluation

Closed-loop success in the simulator — the robot must actually lift the cube
within 100 steps — on scenes no demonstration used (seed base 5000).
Evaluation is **stratified**: episodes cycle through every body in the fleet
and every zone, so the score is for the whole table regardless of how
training data was distributed. 48 episodes per run (56 for the 7-body
fleet); `local` evaluates each robot for 16 episodes on its own body.

**Error bars.** Three seeds per setting. Seeds change the split, the
initialisation, the minibatch order and the evaluation scenes. Plots show the
mean over seeds with a 95 % Wilson interval on the pooled episodes
(3 × 48 = 144 Bernoulli trials); the tables also give the across-seed
standard deviation and a bootstrap interval.

## 8. SmolVLA (payload and latency only)

SmolVLA (450M parameters, LeRobot 0.6.1) cannot be fine-tuned 231 times on a
CPU, and cannot be downloaded inside the CI container. Its role is to supply
the numbers that depend on its real size: trainable fraction, dense and
sparsified update payload, and seconds per local training step.
`python -m scripts.run_smolvla_fleet` measures these on the Mac with the same
FedAvg, top-k and error-feedback code, using camera images and the language
prompt (no privileged cube position).

## 9. Known limitations

* The student policy observes the cube position directly; perception error is
  not modelled in the sweeps.
* One task (Lift). Stack, Door and NutAssembly are wired into `RobotSim` but
  not used in the study.
* Simulated network: bytes are counted exactly, but latency and packet loss
  are modelled as staleness and dropout, not simulated at the packet level.
* Three seeds per setting: enough to separate large effects, not small ones.
  Read overlapping intervals as "no detectable difference".
