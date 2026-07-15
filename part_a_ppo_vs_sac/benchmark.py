import time
import gymnasium as gym
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.env_util import make_vec_env

STEPS = 200_000
results = {}

# ---- PPO (on-policy) ----
env = make_vec_env("Hopper-v5", n_envs=4)
ppo = PPO("MlpPolicy", env, verbose=0, tensorboard_log="./bench_tb/")
t0 = time.time()
ppo.learn(total_timesteps=STEPS, tb_log_name="PPO")
results["PPO"] = {"wall_s": time.time() - t0}
ppo.save("bench_ppo")
env.close()

# ---- SAC (off-policy) ----
# SAC uses a single env; it replays stored experience instead of parallel rollouts.
env = gym.make("Hopper-v5")
sac = SAC("MlpPolicy", env, verbose=0, tensorboard_log="./bench_tb/")
t0 = time.time()
sac.learn(total_timesteps=STEPS, tb_log_name="SAC")
results["SAC"] = {"wall_s": time.time() - t0}
sac.save("bench_sac")
env.close()

# ---- Evaluate both deterministically over 10 episodes ----
from stable_baselines3.common.evaluation import evaluate_policy
for name, model in [("PPO", ppo), ("SAC", sac)]:
    eval_env = gym.make("Hopper-v5")
    mean_r, std_r = evaluate_policy(model, eval_env, n_eval_episodes=10, deterministic=True)
    results[name]["eval_mean"] = mean_r
    results[name]["eval_std"] = std_r
    eval_env.close()

print("\n===== BENCHMARK RESULTS (Hopper-v5, 200k steps) =====")
print(f"{'Algo':<6}{'eval reward':<22}{'wall-clock (s)':<16}")
for name in ["PPO", "SAC"]:
    r = results[name]
    print(f"{name:<6}{r['eval_mean']:>7.0f} +/- {r['eval_std']:<10.0f}{r['wall_s']:>10.1f}")
print("=====================================================")