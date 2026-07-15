import numpy as np
import matplotlib.pyplot as plt

tasks = ["Hopper-v5\n(obs 11)", "Humanoid-v5\n(obs 348)"]
cpu_fps = [863, 604]
gpu_fps = [244, 259]

x = np.arange(len(tasks))
w = 0.35

fig, ax = plt.subplots(figsize=(7, 5))
b1 = ax.bar(x - w/2, cpu_fps, w, label="CPU", color="#4C72B0")
b2 = ax.bar(x + w/2, gpu_fps, w, label="GPU (RTX 4070)", color="#DD8452")

ax.set_ylabel("Training throughput (fps)")
ax.set_title("PPO (MLP policy): CPU vs GPU throughput\nCPU wins — RL with small MLPs is CPU-bound, not GPU-bound",
             fontsize=10)
ax.set_xticks(x)
ax.set_xticklabels(tasks)
ax.legend()
ax.grid(alpha=0.3, axis="y")

for bars in (b1, b2):
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 10, f"{int(h)}",
                ha="center", va="bottom", fontweight="bold")

ax.set_ylim(0, max(cpu_fps) * 1.15)
fig.tight_layout()
fig.savefig("cpu_vs_gpu_fps.png", dpi=150, bbox_inches="tight")
print("saved -> cpu_vs_gpu_fps.png")
plt.show()