"""phase 3 下压训练（IK + 残差）。

任务
----
从 phase 2 的悬停高度（方块中心 +15 cm）开始，用 smoothstep 下压到抓取高度；
策略只输出 **IK 残差**（action[:5]），用来补偿 IK 模型误差（bias）造成的
横向偏差 —— 这是零残差做不到的部分（实测 bias 0.5% 时零残差只有 4/8）。

课程
----
    (bias, still, f_min)
    1. ±0.4%  2 帧  0.10 N
    2. ±0.6%  2 帧  0.15 N
    3. ±0.8%  3 帧  0.20 N
    4. ±1.0%  3 帧  0.25 N

用法
----
    python train_grasp.py --steps 300000
    python train_grasp.py --resume saves/phase3_newest.zip
"""
import argparse
import importlib.util
import os
import sys
import time

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from envs.arm_grasp import ArmGraspEnv
from lib.stage_curriculum import StageCurriculum
from lib.logging_utils import CSVLogger, ProbeCSV
from lib.probe_guard import ProbeBestGuard

HERE = os.path.dirname(os.path.abspath(__file__))
START_STAGE = 0
BATCH_SIZE = 512
N_EPOCHS = 6


class GraspCurriculum(StageCurriculum):
    """按成功率收紧：IK 偏差 ↑、稳定帧 ↑、闭合力阈值 ↑。"""

    # (bias, dxy_tol, angle2, still, f_min)；逐项收紧
    # (bias, dxy_tol, dz_tol, angle1, angle2, still, f_min)
    # (bias, dxy_tol, dz_tol, angle1, angle2, still, f_min)
    # 难度主要靠 bias 递增：bias 小时零残差就能过，策略先学会"别推歪 IK 基准"
    # (bias, dxy_tol, dz_tol, angle1, angle2, still, f_min, spawn_x)
    # 出生范围从中间窄区逐步放宽到整条 A 带：边缘处手臂接近工作空间极限
    STAGES = [
        (0.002, 0.008, 0.008, 0.960, 0.960, 1, 0.10, (-0.35, 0.05)),
        (0.004, 0.006, 0.006, 0.980, 0.980, 2, 0.15, (-0.40, 0.10)),
        (0.006, 0.005, 0.005, 0.990, 0.990, 2, 0.20, (-0.45, 0.15)),
        (0.008, 0.004, 0.004, 0.994, 0.995, 3, 0.25, (-0.475, 0.20)),
        (0.010, 0.003, 0.003, 0.996, 0.997, 3, 0.30, (-0.475, 0.225)),
    ]

    def _apply_stage(self, stage):
        self.training_env.env_method("_set_grasp_stage", *stage)

    def _apply_probe(self, env, stage):
        env._set_grasp_stage(*stage)


class GraspLog(BaseCallback):
    """按步数节流打印抓取成功率（只报本窗口，累计没有参考价值）。"""

    def __init__(self, print_every_steps=20_000, min_interval_s=10.0, verbose=1):
        super().__init__(verbose=verbose)
        self.print_every_steps = int(print_every_steps)
        self.min_interval_s = float(min_interval_s)
        self._w_ok = 0
        self._w_total = 0
        self._last_steps = 0
        self._last_ts = time.time()

    def _on_step(self) -> bool:
        dones = self.locals.get("dones", [])
        infos = self.locals.get("infos", [])
        for done, info in zip(dones, infos):
            if not done:
                continue
            self._w_total += 1
            if info.get("success"):
                self._w_ok += 1
        if (self.num_timesteps - self._last_steps >= self.print_every_steps
                and time.time() - self._last_ts >= self.min_interval_s and self._w_total):
            self._last_steps = self.num_timesteps
            self._last_ts = time.time()
            print(f"[grasp] 步 {self.num_timesteps // 1000}k | 本窗口 {self._w_total} 局 "
                  f"成功率 {self._w_ok / self._w_total:.0%}")
            self._w_ok = self._w_total = 0
        return True


def make_env(seed):
    def _init():
        env = Monitor(ArmGraspEnv(seed=seed))
        env.reset(seed=seed)
        return env
    return _init


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=5000_000)
    ap.add_argument("--envs", type=int, default=16)
    ap.add_argument("--resume", default="")
    ap.add_argument("--save", default=os.path.join("saves", "model2_last.zip"))
    args = ap.parse_args()

    env = DummyVecEnv([make_env(i) for i in range(args.envs)])
    eval_env = DummyVecEnv([make_env(999)])
    eval_cb = EvalCallback(eval_env, best_model_save_path=os.path.join(HERE, "saves"),
                           log_path=os.path.join(HERE, "saves", "eval_logs"),
                           eval_freq=max(1000, 50_000 // args.envs),
                           n_eval_episodes=5, deterministic=True, verbose=1)

    if args.resume:
        path = args.resume if os.path.isabs(args.resume) else os.path.join(HERE, args.resume)
        if not os.path.exists(path):
            raise SystemExit(f"--resume 不存在：{path}")
        print(f"加载：{os.path.relpath(path, HERE)}")
        model = PPO.load(path, env=env, device="cpu", learning_rate=3e-5)
        # 续训时防守：限制每次更新的 KL，避免把已经不错的策略推坏
        model.target_kl = 0.01
        model.batch_size = BATCH_SIZE
        model.n_epochs = N_EPOCHS
    else:
        print("从头训练 phase 3 残差策略")
        model = PPO("MlpPolicy", env, verbose=1, learning_rate=3e-4,
                    n_steps=256, batch_size=BATCH_SIZE, n_epochs=N_EPOCHS,
                    gamma=0.99, gae_lambda=0.95, ent_coef=0.003,
                    device="cpu", tensorboard_log=(os.path.join(HERE, "logs", "tb_grasp")
                                                  if importlib.util.find_spec("tensorboard") else None),
                    policy_kwargs=dict(net_arch=[256, 256], log_std_init=-1.0), seed=0)

    cur = GraspCurriculum(probe_env_fn=lambda: ArmGraspEnv(seed=777),
                          min_steps=100_000, probe_every=100_000,
                          probe_episodes=100, success_threshold=0.75,
                          start_idx=START_STAGE,
                          save_path=os.path.join("saves", "phase3_newest.zip"))
    model.learn(
        total_timesteps=args.steps,
        log_interval=5,
        callback=[
            cur,
            GraspLog(print_every_steps=20_000),
            ProbeBestGuard(probe_env_fn=lambda: ArmGraspEnv(seed=999),
                           stage_getter=lambda: cur._stages()[cur.idx],
                           episodes=40, every_steps=50_000,
                           path=os.path.join("saves", "model2.zip")),
            CSVLogger("grasp", keys=("grasp_dxy_mm", "grasp_dz_mm", "grasp_angle1",
                                     "grasp_angle2", "force_l", "force_r")),
            ProbeCSV(cur, "grasp"),
            eval_cb,
        ],
        progress_bar=False,
    )
    out = os.path.join(HERE, args.save)
    model.save(out)
    print(f"已保存 {out}")


if __name__ == "__main__":
    main()
