import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback
import torch
import matplotlib.pyplot as plt
import os
import numpy as np

ENV_NAME = "Humanoid-v4"
MODEL_PATH = "humanoid_models/ppo_humanoid_model"
TOTAL_TIMESTEPS = 10000000  
TEST_EPISODES = 5            
USE_GPU = torch.cuda.is_available()  

device = "cuda" if USE_GPU else "cpu"
print(f"Using device: {device}")


class RewardCallback(BaseCallback):
    def __init__(self):
        super().__init__()
        self.episode_rewards = []

    def _on_step(self) -> bool:
        if len(self.locals.get('infos', [])) > 0:
            for info in self.locals['infos']:
                if 'episode' in info:
                    self.episode_rewards.append(info['episode']['r'])
        return True

os.makedirs("logs", exist_ok=True)
env = Monitor(gym.make(ENV_NAME), filename="logs/monitor.csv")
callback = RewardCallback()

model = PPO(
    "MlpPolicy",
    env,
    verbose=1,
    device=device,
    batch_size=1024,
    n_steps=2048,
    learning_rate=3e-4
)

if os.path.exists(MODEL_PATH + ".zip"):
    print("Loading existing model...")
    model = PPO.load(MODEL_PATH, env=env, device=device)

model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=callback)
model.save(MODEL_PATH)
print(f"Model saved to {MODEL_PATH}.zip")

if len(callback.episode_rewards) > 0:
    rewards = np.array(callback.episode_rewards)
    plt.plot(rewards)
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.title("Training Episode Rewards")
    plt.grid()
    plt.show()

test_env = gym.make(ENV_NAME, render_mode="human")
for ep in range(TEST_EPISODES):
    obs, _ = test_env.reset()
    done = False
    total_reward = 0
    while not done:
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = test_env.step(action)
        total_reward += reward
        done = terminated or truncated
    print(f"Episode {ep+1} Reward: {total_reward}")
test_env.close()
