import os
import gymnasium as gym
import torch
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.evaluation import evaluate_policy
import imageio  # 可选：用于保存GIF动画

# ===================== 配置参数 =====================
ENV_NAME = "Walker2d-v4"
MODEL_DIR = "./walker2d_models_3/"  # 模型保存目录
BEST_MODEL_PATH = os.path.join(MODEL_DIR, "best_model")  # 最优模型路径
FINAL_MODEL_PATH = os.path.join(MODEL_DIR, "final_model")  # 最终模型路径
VEC_NORMALIZE_PATH = os.path.join(MODEL_DIR, "vecnormalize.pkl")  # 归一化参数路径
VIDEO_DIR = "./walker2d_videos/"  # 可视化结果保存目录
SEED = 42  # 随机种子（保证测试可复现）
N_EVAL_EPISODES = 10  # 评估轮数（越多结果越稳定）
RENDER_EPISODES = 1  # 可视化轮数（生成GIF）

# 创建视频保存目录
os.makedirs(VIDEO_DIR, exist_ok=True)

# ===================== 工具函数 =====================
def create_test_env(normalize=True):
    """创建测试环境（带归一化，与训练时保持一致）"""
    def _init_env():
        env = gym.make(ENV_NAME, render_mode="rgb_array")  # rgb_array用于渲染帧
        env.reset(seed=SEED)
        env = Monitor(env)  # 记录单轮数据
        return env
    
    # 创建向量环境（兼容SB3的模型输入）
    env = DummyVecEnv([_init_env])
    
    # 加载训练时的归一化参数（关键：必须和训练时的归一化规则一致）
    if normalize and os.path.exists(VEC_NORMALIZE_PATH):
        env = VecNormalize.load(VEC_NORMALIZE_PATH, env)
        env.training = False  # 评估模式：关闭归一化参数的动态更新
        env.norm_reward = False  # 关闭奖励归一化，还原原始奖励尺度
    return env

def load_model(model_path, env):
    """加载训练好的PPO模型"""
    if not os.path.exists(f"{model_path}.zip"):
        raise FileNotFoundError(f"模型文件不存在：{model_path}.zip")
    
    model = PPO.load(
        model_path,
        env=env,
        device="auto"  # 自动选择GPU/CPU
    )
    print(f"✅ 成功加载模型：{model_path}")
    return model

def evaluate_single_model(model, env, model_name):
    """评估单个模型的性能"""
    print(f"\n========== 评估 {model_name} ==========")
    # 定量评估：计算平均奖励、标准差
    mean_reward, std_reward = evaluate_policy(
        model,
        env,
        n_eval_episodes=N_EVAL_EPISODES,
        deterministic=True,  # 确定性策略（关闭探索，取最优动作）
        render=False  # 先不渲染，快速完成定量评估
    )
    print(f"📊 定量评估结果（{N_EVAL_EPISODES}轮）：")
    print(f"   平均奖励：{mean_reward:.2f} ± {std_reward:.2f}")
    
    # 可视化评估：生成GIF动画
    if RENDER_EPISODES > 0:
        print(f"\n🎬 生成{model_name}可视化GIF...")
        for episode in range(RENDER_EPISODES):
            obs = env.reset()
            frames = []
            total_reward = 0
            done = False
            
            while not done:
                # 预测动作（确定性策略）
                action, _states = model.predict(obs, deterministic=True)
                obs, reward, done, info = env.step(action)
                total_reward += reward[0]
                # 保存渲染帧
                frame = env.render()
                frames.append(frame)
            
            print(f"   可视化轮次 {episode+1} 奖励：{total_reward:.2f}")
            # 保存GIF（帧率30，与环境默认帧率匹配）
            gif_path = os.path.join(VIDEO_DIR, f"{model_name}_episode_{episode+1}.gif")
            imageio.mimsave(gif_path, frames, fps=30)
            print(f"   GIF已保存：{gif_path}")
    
    return mean_reward, std_reward

    
def main():
    
    env = create_test_env(normalize=True)
    print("测试环境创建完成（已加载归一化参数）")
    
    
    best_model = load_model(BEST_MODEL_PATH, env)
    evaluate_single_model(best_model, env, "best_model")
    
   
    #final_model = load_model(FINAL_MODEL_PATH, env)
    #evaluate_single_model(final_model, env, "final_model")
    
    
    env.close()
    print("\n测试完成！所有结果已保存至：", VIDEO_DIR)

if __name__ == "__main__":
    # 设置全局随机种子（保证测试可复现）
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    
    # 启动测试
    main()