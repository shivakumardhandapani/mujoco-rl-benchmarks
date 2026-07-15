import numpy as np
import matplotlib.pyplot as plt

tasks   = ["Hopper\n(MLP, obs 11)", "Humanoid\n(MLP, obs 348)", "Breakout\n(CNN, images)"]
cpu_fps = [863, 604, 130]
gpu_fps = [244, 259, 140]

x = np.arange(len(tasks))
w = 0.35

fig, ax = plt.subplots(figsize=(9, 5))
b1 = ax.bar(x - w/2, cpu_fps, w, label="CPU", color="#4C72B0")
b2 = ax.bar(x + w/2, gpu_fps, w, label="GPU (RTX 4070)", color="#DD8452")

ax.set_ylabel("Training throughput (fps)")
ax.set_title("When does the GPU help in deep RL?\nCPU wins on MLP control tasks — GPU wins on CNN image tasks",
             fontsize=11)
ax.set_xticks(x)
ax.set_xticklabels(tasks)
ax.legend()
ax.grid(alpha=0.3, axis="y")

for bars in (b1, b2):
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 10, f"{int(h)}",
                ha="center", va="bottom", fontweight="bold")

# shade the CNN group to highlight where the GPU flips ahead
ax.axvspan(1.5, 2.5, color="green", alpha=0.06)
ax.text(2, max(cpu_fps)*0.9, "GPU wins here", ha="center", color="green", fontsize=9)

ax.set_ylim(0, max(cpu_fps) * 1.15)
fig.tight_layout()
fig.savefig("hardware_comparison_combined.png", dpi=150, bbox_inches="tight")
print("saved -> hardware_comparison_combined.png")
plt.show()