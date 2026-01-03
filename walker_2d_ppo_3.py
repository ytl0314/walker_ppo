import os
import gymnasium as gym
import torch
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import EvalCallback

# ===================== 基础配置 =====================
SEED = 42
ENV_NAME = "Walker2d-v4"

LOG_DIR = "./walker2d_logs_3/"
MODEL_DIR = "./walker2d_models_3/"

os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


# ===================== 自定义环境 =====================
class Walker2dHumanLikeEnv(gym.Wrapper):
    """
    1) 起步不摔
    2) 双脚交替
    3) 不跳、不单腿踮脚
    """

    def __init__(self, env):
        super().__init__(env)
        self.step_count = 0

    def reset(self, **kwargs):
        self.step_count = 0
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, _, done, truncated, info = self.env.step(action)
        self.step_count += 1

        data = self.env.unwrapped.data

        # ===================== 读取状态 =====================
        torso_angle = abs(data.qpos[1])
        torso_height = data.qpos[2]
        x_vel = data.qvel[0]

        # 足部接触力（左右）
        left_force = np.sum(data.sensordata[0:3])
        right_force = np.sum(data.sensordata[3:6])
        foot_force = np.array([left_force, right_force])

        # ===================== 起步阶段（前 40 步）=====================
        if self.step_count < 40:
            reward = 2.0                        # 存活
            reward -= torso_angle * 1.0         # 站直
            reward += np.clip(x_vel, 0.0, 0.6)  # 轻微前进

            if done:
                reward -= 50.0

            return obs, reward, done, truncated, info

        # ===================== 正式步态阶段 =====================
        reward = 0.0

        # ---------- 存活 ----------
        reward += 3.0
        if done:
            reward -= 200.0

        # ---------- 姿态稳定 ----------
        reward -= torso_angle * 2.0

        # ---------- 禁止跳跃 ----------
        if torso_height > 0.85:
            reward -= (torso_height - 0.85) * 20.0

        # ---------- 速度 ----------
        if 0.3 <= x_vel <= 1.2:
            reward += x_vel * 2.0
        elif x_vel > 1.2:
            reward -= (x_vel - 1.2) * 4.0

        # ---------- 双脚交替奖励 ----------
        force_diff = abs(foot_force[0] - foot_force[1])
        reward += np.tanh(force_diff) * 4.0

        # 双脚同时蹬地
        if foot_force[0] > 0.6 and foot_force[1] > 0.6:
            reward -= 8.0

        # 单腿长期
        if foot_force[0] > 1.0 or foot_force[1] > 1.0:
            reward -= 6.0

        # ---------- 动作平滑 ----------
        reward -= 0.05 * np.sum(action ** 2)

        return obs, reward, done, truncated, info


# ===================== 环境=====================
def make_env(seed):
    def _init():
        env = gym.make(ENV_NAME, render_mode="human")  # ✅ 这里必须加 human
        env.reset(seed=seed)
        env = Walker2dHumanLikeEnv(env)
        env = Monitor(env)
        return env
    return _init



def create_env(seed, normalize=True):
    env = DummyVecEnv([make_env(seed)])
    if normalize:
        env = VecNormalize(env, norm_obs=True, norm_reward=False)
    return env


# ===================== 训练 =====================
def train():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    env = create_env(SEED)

    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=128,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,         
        vf_coef=0.5,
        max_grad_norm=0.5,
        verbose=1,
        tensorboard_log=LOG_DIR,
        device="auto",
        seed=SEED
    )

    eval_env = create_env(SEED + 1)
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=MODEL_DIR,
        log_path=LOG_DIR,
        eval_freq=10_000,
        deterministic=True,
        n_eval_episodes=5
    )

    print("开始训练========")
    model.learn(
        total_timesteps=600_000,   
        callback=eval_callback,
        tb_log_name="walker2d_human_walk"
    )

    model.save(f"{MODEL_DIR}/final_model")
    env.save(f"{MODEL_DIR}/vecnormalize.pkl")

    env.close()
    eval_env.close()
    print("训练完成")


# ===================== 测试 =====================
def test():
    env = DummyVecEnv([make_env(0)])
    env = VecNormalize.load(f"{MODEL_DIR}/vecnormalize.pkl", env)
    env.training = False
    env.norm_reward = False

    model = PPO.load(f"{MODEL_DIR}/best_model")

    obs = env.reset()
    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, done, _ = env.step(action)
        env.render("human")
        if done:
            obs = env.reset()


if __name__ == "__main__":
    # train()
    test() 
