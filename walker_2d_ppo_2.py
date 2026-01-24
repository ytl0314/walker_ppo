import os
import gymnasium as gym
import numpy as np
import torch

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize


ENV_NAME = "Walker2d-v4"
LOG_DIR = "./walker2d_logs/"
MODEL_DIR = "./walker2d_models/"
SEED = 42

os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


# ===============================稳定行走奖励=============================
class Walker2dNoJumpWrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        data = self.env.unwrapped.data

        # ================== 防跳跃 ===========================
        z_vel = data.qvel[1]             # torso vertical velocity
        reward -= 2.0 * np.square(z_vel)

        # ================== 防奔跑 =========================
        x_vel = data.qvel[0]
        if x_vel > 1.2:
            reward -= (x_vel - 1.2) * 5.0

        # ================== 双脚同时蹬地 =========================
        contact = data.contact
        left, right = False, False
        for c in contact:
            if c.geom1 == 4 or c.geom2 == 4:
                left = True
            if c.geom1 == 7 or c.geom2 == 7:
                right = True
        if left and right:
            reward -= 0.5

        # ====================== 动作平滑 ==========================
        reward -= 0.05 * np.sum(np.square(action))

        return obs, reward, terminated, truncated, info


# ===================== 创建环境 ==========================
def make_env(seed):
    def _init():
        env = gym.make(ENV_NAME)
        env = Walker2dNoJumpWrapper(env)
        env = Monitor(env)
        env.reset(seed=seed)
        return env
    return _init


# ===================== 训练 ================================
def train():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    env = DummyVecEnv([make_env(SEED)])
    env = VecNormalize(env, norm_obs=True, norm_reward=True)

    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=256,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,       
        vf_coef=0.5,
        max_grad_norm=0.5,
        tensorboard_log=LOG_DIR,
        device="auto",
        seed=SEED,
        verbose=1
    )

    model.learn(total_timesteps=3_000_000)
    model.save(os.path.join(MODEL_DIR, "walker2d_stable_walk"))
    env.save(os.path.join(MODEL_DIR, "vecnormalize.pkl"))

    print("训练完成")


if __name__ == "__main__":
    train()
