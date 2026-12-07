"""跟随夹取（A）训练脚本：带面持续运动下把手臂跟到方块上方。

与 train_phase12 的区别
-----------------------
* 方块在带面上持续移动（带速按课程递增）；
* 观测追加 [带速, lead]，共 25 维；
* still_threshold=0（目标在动，不可能"静止"）；
* 带速课程：0.03~0.06 -> 0.06~0.10 -> 0.10~0.15。

用法
----
    python train_follow.py --steps 1200000 --envs 16
"""
import argparse
import os

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from envs.arm_env import ArmEnv

HERE = os.path.dirname(os.path.abspath(__file__))

# 带速课程：(下限, 上限)，按成功率升档
SPEED_SCHEDULE = (
    (0.05, 0.08),
    (0.08, 0.12),
    (0.12, 0.16),
    (0.16, 0.20),
)

BATCH_SIZE = 1024
N_EPOCHS = 6


def stage_for(idx):
    return SPEED_SCHEDULE[max(0, min(idx, len(SPEED_SCHEDULE) - 1))]


def make_env(seed, v_range):
    def _init():
        env = ArmEnv()
        env.enable_belt_train(v_range[0], v_range[1], learn_lead=True)
        env.still_threshold = 10
        env.dist_threshold = 0.015
        env.angle1_threshold = 0.96
        env.angle2_threshold = 0.80
        env = Monitor(env)
        env.reset(seed=seed)
        return env
    return _init


def probe(v, episodes=20, seed=12345):
    """在固定带速 v 下跑确定性回合，返回成功率。"""
    env = ArmEnv()
    env.enable_belt_train(v, v)
    env.still_threshold = 10
    env.dist_threshold = 0.015
    env.angle1_threshold = 0.96
    env.angle2_threshold = 0.80
    env.reset(seed=seed)
    ok = 0
    for _ in range(episodes):
        obs, _ = env.reset()
        done = False
        while not done:
            act, _ = env_model_predict(obs)
            obs, r, te, tr, info = env.step(act)
            done = te or tr
            if info.get("success"):
                ok += 1
                break
    return ok / episodes


env_model_predict = None      # 由回调注入


class SpeedCurriculum(BaseCallback):
    """按探针成功率升带速档位。"""

    def __init__(self, probe_every=50_000, probe_episodes=20, verbose=1,
                 save_best="saves/follow_best.zip"):
        super().__init__(verbose)
        self.probe_every = probe_every
        self.probe_episodes = probe_episodes
        self.last_probe = -1
        self.idx = 0
        self.passes = 0
        self.best = -1.0
        self.save_best = save_best

    def _on_step(self):
        step = self.num_timesteps
        if step - self.last_probe < self.probe_every:
            return True
        self.last_probe = step

        global env_model_predict
        env_model_predict = lambda obs: self.model.predict(obs, deterministic=True)

        lo, hi = stage_for(self.idx)
        rate = probe(hi, self.probe_episodes)
        if rate >= 0.80:
            self.passes += 1
        else:
            self.passes = 0

        tag = "✅ 升档" if self.passes >= 2 and self.idx < len(SPEED_SCHEDULE) - 1 else ""
        print(f"[probe] 步 {step} | 档 {self.idx + 1}/{len(SPEED_SCHEDULE)} "
              f"({lo:.2f}~{hi:.2f} m/s) | 成功率 {rate * 100:.0f}% {tag}")

        # 探针最优模型保存（防止后续崩溃丢掉好结果）
        if rate > self.best:
            self.best = rate
            try:
                self.model.save(self.save_best)
                print(f"[best] 保存 {self.save_best}（成功率 {rate*100:.0f}%）")
            except Exception as exc:      # noqa: BLE001
                print("[best] 保存失败:", exc)
        if self.passes >= 2 and self.idx < len(SPEED_SCHEDULE) - 1:
            self.idx += 1
            self.passes = 0
            nlo, nhi = stage_for(self.idx)
            print(f"[speed] 升档 -> {nlo:.2f}~{nhi:.2f} m/s")
            if self.idx >= len(SPEED_SCHEDULE) - 1:
                self.model.learning_rate = 1e-4      # 最高档降学习率，减少遗忘
            self.training_env.env_method("set_stage", self.idx)
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1_200_000)
    ap.add_argument("--envs", type=int, default=16)
    ap.add_argument("--save", default=os.path.join("saves", "follow.zip"))
    args = ap.parse_args()

    v_range = SPEED_SCHEDULE[0]   # (lo, hi)
    env = DummyVecEnv([make_env(100 + i, v_range) for i in range(args.envs)])

    model = PPO("MlpPolicy", env, verbose=1, learning_rate=3e-4,
                n_steps=512, batch_size=BATCH_SIZE, n_epochs=N_EPOCHS,
                gamma=0.99, gae_lambda=0.95, ent_coef=0.005,
                device="cpu", policy_kwargs=dict(net_arch=[256, 256]), seed=0)

    print(f"开始训练跟随夹取：{args.steps} 步，{args.envs} 环境")
    model.learn(total_timesteps=args.steps, log_interval=5,
                callback=[SpeedCurriculum()])

    out = os.path.join(HERE, args.save)
    model.save(out)
    print(f"已保存 {os.path.relpath(out, HERE)}")


if __name__ == "__main__":
    main()
