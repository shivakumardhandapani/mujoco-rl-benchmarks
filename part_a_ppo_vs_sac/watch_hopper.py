import time
import gymnasium as gym
from stable_baselines3 import PPO

# render_mode="human" opens the MuJoCo viewer window
env = gym.make("Hopper-v5", render_mode="human")
model = PPO.load("ppo_hopper")

obs, _ = env.reset()
total = 0.0
for _ in range(3):                       # watch 3 episodes
    obs, _ = env.reset()
    done = False
    ep_r = 0.0
    while not done:
        action, _ = model.predict(obs, deterministic=True)   # use the learned policy
        obs, r, terminated, truncated, _ = env.step(action)
        ep_r += r
        done = terminated or truncated
        time.sleep(0.01)                 # slow it to watchable speed
    print(f"episode reward: {ep_r:.0f}")
env.close()