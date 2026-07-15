# MuJoCo Deep RL — Training & Hardware/Algorithm Benchmarks

Training continuous-control policies in [MuJoCo](https://mujoco.org/) with
[Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3), and a rigorous
look at **which algorithm and which hardware actually pay off** — with the
counterintuitive results measured, not assumed.

Run on a single laptop (Windows 11, RTX 4070 Laptop GPU 8 GB, i9, 32 GB RAM).

---

## Part A — PPO vs SAC on `Hopper-v5`

Trained on-policy **PPO** and off-policy **SAC** from scratch on the same task and
budget (200k environment steps), then evaluated each policy deterministically over
10 episodes.

| Algorithm | Eval reward (10 ep) | Wall-clock | Notes |
|---|---|---|---|
| PPO (on-policy)  | 643 ± 21   | 132 s   | Fast, stable, plateaus lower |
| SAC (off-policy) | 2538 ± 645 | 3188 s  | ~4× reward, ~24× slower, higher variance |

![PPO vs SAC](part_a_ppo_vs_sac/results/hopper_ppo_vs_sac.png)

**Takeaway.** On continuous control, off-policy SAC reuses stored experience via a
replay buffer with a gradient update every step, so on an equal step budget it
reaches a far stronger policy than on-policy PPO — at a large wall-clock cost,
because those per-step updates are expensive. *SAC wins on sample efficiency and
final reward; PPO wins on throughput.* This extends the classic tabular
SARSA/Q-learning/DQN comparison into deep continuous control.

The trained SAC policy (reward ~2538), hopping under deterministic control:

![Hopper SAC](assets/hopper_sac.mp4)

### Scripts
- `hold_pose.py` — hand-tuned PD controller (motivates *why* we want a learned policy)
- `train_hopper.py` — single PPO training run with TensorBoard logging
- `benchmark.py` — the PPO-vs-SAC comparison
- `plot_comparison.py` — learning curves + final-reward figure
- `watch_hopper.py` / `record_hopper.py` — view / record a trained policy

---

## Part B — When does the GPU actually help in deep RL?

Same algorithm (PPO), varying **policy architecture** and measuring training
throughput (fps) on CPU vs the RTX 4070.

| Task | Policy | Obs | CPU fps | GPU fps | Winner |
|---|---|---|---|---|---|
| `Hopper-v5`   | MLP | 11  | **863** | 244 | CPU |
| `Humanoid-v5` | MLP | 348 | **604** | 259 | CPU |
| `Breakout`    | CNN | images | 130 | **140** | GPU |

![CPU vs GPU](part_b_hardware/results/hardware_comparison_combined.png)

**Takeaway.** For **MLP** control tasks the CPU wins decisively — the bottleneck is
physics stepping (CPU-side) plus many tiny network passes, so shuttling small
batches to the GPU costs more than it saves. Raising the observation dimension
(Hopper 11 → Humanoid 348) narrows the gap but doesn't flip it: the matmuls are
still trivial for the GPU. Only with a **CNN** policy over image observations does
the GPU pull ahead, because convolutions over stacked 84×84 frames finally provide
enough arithmetic to outweigh transfer overhead. The Breakout margin is modest
because PPO still steps the emulator on CPU — the GPU only accelerates the CNN
portion of the loop.

*Right hardware in deep RL is driven by policy architecture and where the simulator
runs — not raw task difficulty.* GPUs pay off for CNN policies and GPU-resident
simulators (Isaac Gym / MJX), not classic MLP control.

> Note: the Breakout bars are shorter than the MLP bars because CNN-on-images is a
> heavier per-step workload (fewer steps/sec absolutely). Each task compares CPU vs
> GPU *within itself*, not across tasks.

### Scripts
- `gpu_benchmark.py` — CPU vs GPU on MLP tasks (Hopper, Humanoid)
- `cnn_benchmark.py` — CPU vs GPU on a CNN task (Breakout), with warmup
- `plot_gpu_benchmark.py` / `plot_combined_hardware.py` — figures

---

## Setup

```bash
conda create -n mujoco python=3.11 -y
conda activate mujoco
pip install -r requirements.txt
```

For the Part B GPU results, replace the default CPU PyTorch with the CUDA build:

```bash
pip uninstall -y torch
pip install torch --index-url https://download.pytorch.org/whl/cu128
python -c "import torch; print(torch.cuda.is_available())"   # -> True
```

## Reproduce

```bash
# Part A
python part_a_ppo_vs_sac/benchmark.py
python part_a_ppo_vs_sac/plot_comparison.py

# Part B
python part_b_hardware/gpu_benchmark.py
python part_b_hardware/cnn_benchmark.py
python part_b_hardware/plot_combined_hardware.py
```

*Models train in minutes on CPU; the SAC run is the long one (~50 min).*
