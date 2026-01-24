import os
import gymnasium as gym
import torch
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.evaluation import evaluate_policy
import imageio  

# ===================== 
ENV_NAME = "Walker2d-v4"
MODEL_DIR = "./walker2d_models_3/"  
BEST_MODEL_PATH = os.path.join(MODEL_DIR, "best_model")  
FINAL_MODEL_PATH = os.path.join(MODEL_DIR, "final_model")  
VEC_NORMALIZE_PATH = os.path.join(MODEL_DIR, "vecnormalize.pkl") 
VIDEO_DIR = "./walker2d_videos/" 
SEED = 42  
N_EVAL_EPISODES = 10  
RENDER_EPISODES = 1  

os.makedirs(VIDEO_DIR, exist_ok=True)


def create_test_env(normalize=True):
    def _init_env():
        env = gym.make(ENV_NAME, render_mode="rgb_array")  # rgb_array用于渲染帧
        env.reset(seed=SEED)
        env = Monitor(env)  # 记录单轮数据
        return env
    env = DummyVecEnv([_init_env])
    
    if normalize and os.path.exists(VEC_NORMALIZE_PATH):
        env = VecNormalize.load(VEC_NORMALIZE_PATH, env)
        env.training = False  
        env.norm_reward = False  
    return env

def load_model(model_path, env):
    if not os.path.exists(f"{model_path}.zip"):
        raise FileNotFoundError(f"模型文件不存在：{model_path}.zip")
    
    model = PPO.load(
        model_path,
        env=env,
        device="auto"  
    )
    print(f"成功加载模型：{model_path}")
    return model

def evaluate_single_model(model, env, model_name):
    print(f"\n========== 评估 {model_name} ==========")
    # 定量评估：计算平均奖励、标准差
    mean_reward, std_reward = evaluate_policy(
        model,
        env,
        n_eval_episodes=N_EVAL_EPISODES,
        deterministic=True, 
        render=False 
    )
    print(f"   定量评估结果（{N_EVAL_EPISODES}轮）： ")
    print(f"   平均奖励：{mean_reward:.2f} ± {std_reward:.2f}")
    

    if RENDER_EPISODES > 0:
        print(f"生成{model_name}GIF")
        for episode in range(RENDER_EPISODES):
            obs = env.reset()
            frames = []
            total_reward = 0
            done = False
            
            while not done:
                action, _states = model.predict(obs, deterministic=True)
                obs, reward, done, info = env.step(action)
                total_reward += reward[0]

                frame = env.render()
                frames.append(frame)

            print(f"   可视化轮次 {episode+1} 奖励：{total_reward:.2f}")
            
            gif_path = os.path.join(VIDEO_DIR, f"{model_name}_episode_{episode+1}.gif")
            imageio.mimsave(gif_path, frames, fps=30)
            print(f"   GIF已保存：{gif_path}")
    
    return mean_reward, std_reward

    
def main():
    
    env = create_test_env(normalize=True)
    
    best_model = load_model(BEST_MODEL_PATH, env)
    evaluate_single_model(best_model, env, "best_model")
    
    #final_model = load_model(FINAL_MODEL_PATH, env)
    #evaluate_single_model(final_model, env, "final_model")
    
    env.close()
    print("\n测试完成！所有结果已保存至：", VIDEO_DIR)

if __name__ == "__main__":
    # 设置全局随机种子
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    
    main()