import glob, os
import numpy as np
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

# Find the PPO and SAC run folders TensorBoard wrote under ./bench_tb/
def load_curve(run_glob, tag="rollout/ep_rew_mean"):
    folders = sorted(glob.glob(run_glob))
    if not folders:
        raise FileNotFoundError(f"No run folder matched {run_glob}")
    acc = EventAccumulator(folders[-1])   # newest matching run
    acc.Reload()
    events = acc.Scalars(tag)
    steps = np.array([e.step for e in events])
    vals  = np.array([e.value for e in events])
    return steps, vals

ppo_x, ppo_y = load_curve("./bench_tb/PPO*")
sac_x, sac_y = load_curve("./bench_tb/SAC*")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), gridspec_kw={"width_ratios": [2, 1]})

# --- Left: overlaid learning curves ---
ax1.plot(ppo_x, ppo_y, label="PPO (on-policy)", linewidth=2)
ax1.plot(sac_x, sac_y, label="SAC (off-policy)", linewidth=2)
ax1.set_xlabel("Environment steps")
ax1.set_ylabel("Mean episode reward")
ax1.set_title("Hopper-v5: PPO vs SAC learning curves\n(200k steps — PPO 132s vs SAC 3188s wall-clock)", fontsize=10)
ax1.legend()
ax1.grid(alpha=0.3)

# --- Right: final eval reward as bars (matches your benchmark table) ---
algos = ["PPO", "SAC"]
eval_means = [643, 2538]      # from your benchmark run
eval_stds  = [21, 645]
bars = ax2.bar(algos, eval_means, color=["#4C72B0", "#DD8452"])
ax2.set_ylabel("Eval reward (10 episodes, deterministic)")
ax2.set_title("Final policy performance")
ax2.grid(alpha=0.3, axis="y")
for bar, m in zip(bars, eval_means):
    ax2.text(bar.get_x() + bar.get_width()/2, m + 40, f"{m}",
             ha="center", va="bottom", fontweight="bold")
ax2.set_ylim(0, max(eval_means) * 1.15)

fig.tight_layout()
fig.subplots_adjust(top=0.85)
fig.savefig("hopper_ppo_vs_sac.png", dpi=150, bbox_inches="tight")
print("saved -> hopper_ppo_vs_sac.png")
plt.show()