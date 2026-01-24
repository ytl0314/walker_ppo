import gymnasium 
import d4rl
import torch
import numpy as np

# 1. 验证D4RL环境与数据集加载
env = gymnasium.make('halfcheetah-medium-v2', render_mode=None)
obs, info = env.reset()
dataset = env.get_dataset()
print(" 数据集加载成功，观测数据形状：", dataset['observations'].shape)

# # 2. 验证Torch与CUDA（可选，确认GPU加速可用）
# print(" Torch版本：", torch.__version__)
# print(" CUDA是否可用：", torch.cuda.is_available())

# # 3. 验证Stable-Baselines3 PPO可导入
# from stable_baselines3 import PPO
# print(" PPO算法框架导入成功")

# # 4. 验证环境step方法正常
# action = env.action_space.sample()
# next_obs, reward, terminated, truncated, step_info = env.step(action)
# print(" 环境step方法运行正常，即时奖励：", reward)

# env.close()