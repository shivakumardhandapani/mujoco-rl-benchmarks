import time
import torch
import ale_py
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_atari_env
from stable_baselines3.common.vec_env import VecFrameStack

gym.register_envs(ale_py)

STEPS = 25_000          # measuring throughput (fps), not learning
N_ENVS = 4

def bench(device):
    env = make_atari_env("ALE/Breakout-v5", n_envs=N_ENVS)
    env = VecFrameStack(env, n_stack=4)
    model = PPO("CnnPolicy", env, device=device, verbose=0)
    model.learn(total_timesteps=2000)      # warmup: compile CUDA kernels, not timed
    t0 = time.time()
    model.learn(total_timesteps=STEPS)     # timed steady-state run
    dt = time.time() - t0
    env.close()
    return STEPS / dt, dt

print(f"\nGPU: {torch.cuda.get_device_name(0)}")
print(f"{'Task':<16}{'policy':<7}{'device':<7}{'fps':<9}{'wall-clock (s)':<14}")
for device in ["cpu", "cuda"]:
    fps, dt = bench(device)
    print(f"{'Breakout':<16}{'CNN':<7}{device:<7}{fps:<9.0f}{dt:<14.1f}")
print()