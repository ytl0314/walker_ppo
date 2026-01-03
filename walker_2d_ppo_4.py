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

LOG_DIR = "./walker2d_logs_4/"
MODEL_DIR = "./walker2d_models_4/"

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
        # 新增：交替行走
        self.last_support_leg = -1  # 上一步支撑腿（0左，1右，-1无）
        self.single_leg_steps = 0   
        self.max_single_leg_steps = 4  # 单腿最多连续支撑4步
        self.leg_land_count = np.zeros(2)  # 左右腿落地次数

    def reset(self,** kwargs):
        self.step_count = 0
        self.last_support_leg = -1
        self.single_leg_steps = 0
        self.leg_land_count = np.zeros(2)
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, _, done, truncated, info = self.env.step(action)
        self.step_count += 1

        data = self.env.unwrapped.data

        # ===================== 读取状态 =====================
        torso_angle = abs(data.qpos[1])
        torso_height = data.qpos[2]
        x_vel = data.qvel[0]

        # 足部接触力（归一化到0-1）
        left_force = np.clip(np.sum(data.sensordata[0:3]), 0, 1)
        right_force = np.clip(np.sum(data.sensordata[3:6]), 0, 1)
        foot_force = np.array([left_force, right_force])

        # 新增：判断支撑腿（受力>0.2视为支撑）
        support_leg = -1
        if foot_force[0] > 0.2 and foot_force[1] <= 0.2:
            support_leg = 0
            self.leg_land_count[0] += 1
        elif foot_force[1] > 0.2 and foot_force[0] <= 0.2:
            support_leg = 1
            self.leg_land_count[1] += 1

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

        # ---------- 存活（最高） ----------
        reward += 5.0   
        if done:
            reward -= 500.0 

        # ---------- 姿态稳定 ----------
        reward -= torso_angle * 3.0  # 加重躯干倾斜惩罚，强制站直
        # 禁止跳跃（躯干高度>0.85视为跳跃，重罚）
        if torso_height > 0.85:
            reward -= (torso_height - 0.85) * 50.0  

        # ---------- 速度（低速） ----------
        if 0.2 <= x_vel <= 0.8:  # 降低速度上限，避免快走导致双脚蹬地
            reward += x_vel * 2.0
        elif x_vel > 0.8:
            reward -= (x_vel - 0.8) * 8.0  # 加重超速惩罚

        # ---------- 4. 强制交替行走 ----------
        # 惩罚双脚同时蹬地（受力>0.4就罚，阈值更低）
        if foot_force[0] > 0.4 and foot_force[1] > 0.4:
            reward -= 20.0  

        # 惩罚单腿持续支撑
        if support_leg != -1 and support_leg == self.last_support_leg:
            self.single_leg_steps += 1
            if self.single_leg_steps > self.max_single_leg_steps:
                # 单腿支撑越久，惩罚越重
                reward -= self.single_leg_steps * 10.0
        else:
            self.single_leg_steps = 0  # 切换支撑腿，重置计数
            reward += 15.0  # 切换支撑腿奖励（鼓励交替）
        self.last_support_leg = support_leg

        # 惩罚单腿过度发力（受力>0.8视为踮脚）
        if foot_force[0] > 0.8 or foot_force[1] > 0.8:
            reward -= 15.0 

        # 奖励双腿落地次数均衡（避免一条腿几乎不用）
        land_diff = abs(self.leg_land_count[0] - self.leg_land_count[1])
        if land_diff < 2:
            reward += (2 - land_diff) * 8.0  # 落地次数接近就奖励
        else:
            reward -= land_diff * 8.0

        # 弱化原有的force_diff奖励（避免投机）
        force_diff = abs(foot_force[0] - foot_force[1])
        reward += force_diff * 5.0  # 去掉tanh，直接线性奖励

        # ---------- 5. 动作平滑 ----------
        reward -= 0.1 * np.sum(action ** 2)  # 惩罚力度翻倍

        # 每50步重置落地计数，避免累计偏差
        if self.step_count % 50 == 0:
            self.leg_land_count = np.zeros(2)

        return obs, reward, done, truncated, info


# ===================== 环境创建 =====================
def make_env(seed, is_train=True):
   
    def _init():
        # 训练：关闭可视化（rgb_array），测试：开启可视化（human）
        render_mode = "rgb_array" if is_train else "human"
        env = gym.make(ENV_NAME, render_mode=render_mode)
        env.reset(seed=seed)
        env = Walker2dHumanLikeEnv(env)
        env = Monitor(env)
        return env
    return _init


def create_env(seed, is_train=True, normalize=True):
    env = DummyVecEnv([make_env(seed, is_train=is_train)])
    if normalize:
        env = VecNormalize(env, norm_obs=True, norm_reward=False)
    return env


# ===================== 训练 =====================
def train():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

   
    env = create_env(SEED, is_train=True)
   
    eval_env = create_env(SEED + 1, is_train=True)

    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=1e-4,  # 降低学习率，避免策略震荡
        n_steps=4096,        # 增加步长，关注长期步态
        batch_size=256,      # 增大批次，训练更稳定
        n_epochs=15,         # 增加迭代次数，拟合精细步态
        gamma=0.995,         # 增大gamma，关注更长期的奖励
        gae_lambda=0.98,     # 提升GAE，更稳定的优势估计
        clip_range=0.15,     # 减小裁剪范围，策略更平滑
        ent_coef=0.005,      # 降低熵系数，减少无效探索
        vf_coef=0.7,         # 增大值函数权重，强化步态评估
        max_grad_norm=0.3,   # 减小梯度裁剪，避免策略突变
        verbose=1,
        tensorboard_log=LOG_DIR,
        device="auto",
        seed=SEED
    )

   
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
        total_timesteps=1_000_000, 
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
    
    env = DummyVecEnv([make_env(0, is_train=False)])
    env = VecNormalize.load(f"{MODEL_DIR}/vecnormalize.pkl", env)
    env.training = False
    env.norm_reward = False

    model = PPO.load(f"{MODEL_DIR}/best_model")

    obs = env.reset()
    step = 0
    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, done, _ = env.step(action)
        
        env.render("human")
        
        step += 1
        if step % 10 == 0:
            data = env.unwrapped.envs[0].env.unwrapped.data
            left_force = np.clip(np.sum(data.sensordata[0:3]), 0, 1)
            right_force = np.clip(np.sum(data.sensordata[3:6]), 0, 1)
            support_leg = "左" if left_force>0.2 and right_force<=0.2 else "右" if right_force>0.2 and left_force<=0.2 else "双脚"
            print(f"第{step}步 | 左腿力：{left_force:.2f} | 右腿力：{right_force:.2f} | 支撑腿：{support_leg}")
        
        if done:
            print("===== 本轮结束 =====")
            obs = env.reset()
            step = 0


if __name__ == "__main__":
    
   # train()
    test() 