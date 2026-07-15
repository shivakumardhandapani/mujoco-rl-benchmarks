import time
import torch
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

STEPS = 50_000          # short — we're measuring throughput (fps), not final reward
N_ENVS = 4

# Bigger network so the GPU has real work to do; a tiny net barely uses the GPU.
policy_kwargs = dict(net_arch=[256, 256])

def bench(env_id, device):
    env = make_vec_env(env_id, n_envs=N_ENVS)
    model = PPO("MlpPolicy", env, device=device, policy_kwargs=policy_kwargs, verbose=0)
    t0 = time.time()
    model.learn(total_timesteps=STEPS)
    dt = time.time() - t0
    env.close()
    return STEPS / dt, dt

print(f"\nGPU: {torch.cuda.get_device_name(0)}")
print(f"{'Task':<14}{'obs dim':<9}{'device':<7}{'fps':<9}{'wall-clock (s)':<14}")

for env_id in ["Hopper-v5", "Humanoid-v5"]:
    obs_dim = gym.make(env_id).observation_space.shape[0]
    for device in ["cpu", "cuda"]:
        fps, dt = bench(env_id, device)
        print(f"{env_id:<14}{obs_dim:<9}{device:<7}{fps:<9.0f}{dt:<14.1f}")
print()