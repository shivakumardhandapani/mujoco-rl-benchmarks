import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

# 4 parallel copies of the environment -> more experience per wall-clock second
env = make_vec_env("Hopper-v5", n_envs=4)

model = PPO(
    "MlpPolicy", env,
    verbose=1,
    tensorboard_log="./hopper_tb/",   # logs the reward curve for TensorBoard
)

# 200k steps: enough to clearly see it learn to hop. ~3-6 min on CPU.
model.learn(total_timesteps=200_000)
model.save("ppo_hopper")
print("done -> saved ppo_hopper.zip")