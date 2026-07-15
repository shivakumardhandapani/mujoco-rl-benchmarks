import imageio
import gymnasium as gym
from stable_baselines3 import SAC

# rgb_array mode renders frames we can save (no window needed)
env = gym.make("Hopper-v5", render_mode="rgb_array")
model = SAC.load("bench_sac")     # your trained SAC policy from part (a)

frames = []
for ep in range(3):
    obs, _ = env.reset()
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, r, term, trunc, _ = env.step(action)
        frames.append(env.render())
        done = term or trunc
env.close()

imageio.mimsave("hopper_sac.mp4", frames, fps=30)
print(f"saved -> hopper_sac.mp4 ({len(frames)} frames)")