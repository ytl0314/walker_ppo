"""
使用原版gym里边封装的奖励训练，只包含了生存奖励、速度奖励 动作惩罚，导致经常选取蓄力跳着走的策略
"""

import os
import gymnasium as gym
import torch
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
from stable_baselines3.common.evaluation import evaluate_policy
import matplotlib.pyplot as plt

# 随机种子 
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

# 环境配置
ENV_NAME = "Walker2d-v4"
LOG_DIR = "./walker2d_logs/"
MODEL_DIR = "./walker2d_models/"
VIDEO_DIR = "./walker2d_videos/"

# 创建必要的目录
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(VIDEO_DIR, exist_ok=True)

def create_env(env_name, seed=SEED, normalize=True):

    def _init_env():
        
        env = gym.make(env_name, render_mode="rgb_array")

        env.reset(seed=seed)
        
        env = Monitor(env, LOG_DIR)
        return env
    
    # 创建向量环境
    env = DummyVecEnv([_init_env])
    
    # 环境归一化
    if normalize:
        env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.)
    
    return env

def train_ppo_walker2d():

    env = create_env(ENV_NAME, seed=SEED)
    
    model = PPO(
        policy="MlpPolicy",  # 多层感知机
        env=env,
        learning_rate=3e-4,  # 学习率
        n_steps=2048,        # 每个批次的步数
        batch_size=64,       # 批次大小
        n_epochs=10,         # 每个批次的迭代次数
        gamma=0.99,          # 折扣因子
        gae_lambda=0.95,     # GAE lambda参数
        clip_range=0.2,      # PPO裁剪范围
        clip_range_vf=None,  # 值函数裁剪（None表示不裁剪）
        ent_coef=0.0,        # 熵系数
        vf_coef=0.5,         # 值函数损失系数
        max_grad_norm=0.5,   # 梯度裁剪
        tensorboard_log=LOG_DIR,
        device="cuda",       
        seed=SEED
    )
    
    # 评估回调：定期评估模型性能
    eval_env = create_env(ENV_NAME, seed=SEED+1)
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=MODEL_DIR,
        log_path=LOG_DIR,
        eval_freq=5000,      # 每5000步评估一次
        deterministic=True,  # 确定性评估
        render=False,
        n_eval_episodes=10   # 评估次数
    )
    
    # 定期保存模型
    checkpoint_callback = CheckpointCallback(
        save_freq=10000,     # 每10000步保存一次
        save_path=MODEL_DIR,
        name_prefix="walker2d_ppo",
        save_replay_buffer=True,
        save_vecnormalize=True
    )
    
    # =============开始训练=============================
    print("开始训练")
    model.learn(
        total_timesteps=1_000_000,  
        callback=[eval_callback, checkpoint_callback],
        log_interval=10,
        tb_log_name="ppo_walker2d_v4"
    )
    
    # 保存模型和环境归一化参数
    model.save(os.path.join(MODEL_DIR, "final_model"))
    env.save(os.path.join(MODEL_DIR, "vecnormalize.pkl"))
    
    return model, env


if __name__ == "__main__":
    
    model, env = train_ppo_walker2d()
    env.close()