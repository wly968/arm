"""phase 2 精调训练（IK 基线 + 策略残差）。

与粗定位训练的区别
------------------
* 环境：`ArmFineEnv` —— 从"悬停位 + 1 cm 扰动"起步，只练 phase 2；
* 控制：`ctrl = q_IK + τ_bias/kp + action * ik_scale`（环境内已实现）；
* 判据：8 mm / 0.995 / 0.990（粗定位是 50 mm / 0.90 / 0.80）；
* 观测/动作仍是 23 维 / 6 维，所以粗定位模型可以直接热启动。

用法
----
    python train_fine.py                     # 从 scratch 训
    python train_fine.py --resume saves/phase2.zip
    python train_fine.py --steps 200000 --ik-scale 0.02
"""
import argparse
import os
import sys
import time

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from envs.arm_fine import ArmFineEnv
from lib.fine_curriculum import FineCurriculum
from lib.logging_utils import CSVLogger, ProbeCSV

HERE = os.path.dirname(os.path.abspath(__file__))

# 课程从第几档开始（0 起）：0 = 第 1 档；卡在第 5 档就从 4 开始。
START_STAGE = 9
#   精调共 12 档：0=10mm/±0.4% ... 4=6mm/±0.8% ... 11=2.5mm/±2.0%

# ---- 训练速度相关（只影响速度，不影响模型结构）----
BATCH_SIZE = 1024     # 512 -> 1024
N_EPOCHS = 6          # 10 -> 6


def make_env(seed, ik_scale):
    def _init():
        env = Monitor(ArmFineEnv(seed=seed))
        env.unwrapped.ik_scale = ik_scale
        env.reset(seed=seed)
        return env
    return _init


class FineLog(BaseCallback):
    """精调日志：按训练步数节流，打印窗口内的成功率与误差分位数（mm）。"""

    def __init__(self, print_every_steps=20_000, min_interval_s=10.0, verbose=1):
        super().__init__(verbose=verbose)
        self.print_every_steps = int(print_every_steps)
        self.min_interval_s = float(min_interval_s)
        self.errors = []
        self.success = 0
        self.episodes = 0
        self._window_ok = 0
        self._window_err = []
        self._last_steps = 0
        self._last_ts = time.time()

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])
        for done, info in zip(dones, infos):
            if not done:
                continue
            self.episodes += 1
            ok = int(bool(info.get("success")))
            self.success += ok
            self._window_ok += ok
            if "err_mm" in info:
                self.errors.append(float(info["err_mm"]))
                self._window_err.append(float(info["err_mm"]))

        if (self.num_timesteps - self._last_steps >= self.print_every_steps
                and time.time() - self._last_ts >= self.min_interval_s):
            self._last_steps = self.num_timesteps
            self._last_ts = time.time()
            n = max(1, self._window_ok + 0)   # 仅用于格式化
            if self._window_err:
                import numpy as np
                print(f"[fine] 步 {self.num_timesteps // 1000}k | 本窗口 {len(self._window_err)} 局 | "
                      f"成功率 {self._window_ok / len(self._window_err):.0%} | "
                      f"误差 中位 {np.median(self._window_err):.2f} mm "
                      f"P90 {np.percentile(self._window_err, 90):.2f} mm")
            self._window_ok = 0
            self._window_err = []
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=5000_000)
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--ik-scale", type=float, default=0.02)
    ap.add_argument("--bias", type=float, default=0.006, help="IK 模型偏差比例")
    ap.add_argument("--resume", default="")
    args = ap.parse_args()

    env = DummyVecEnv([make_env(i, args.ik_scale) for i in range(args.envs)])
    eval_env = DummyVecEnv([make_env(999, args.ik_scale)])
    # eval_freq 的单位是"向量步"（= 时间步 / n_envs）
    eval_cb = EvalCallback(eval_env, best_model_save_path=os.path.join(HERE, "saves"),
                           log_path=os.path.join(HERE, "saves", "eval_logs"),
                           eval_freq=max(2000, 100_000 // args.envs),
                           n_eval_episodes=5, deterministic=True, verbose=1)

    if args.resume and os.path.exists(args.resume):
        print(f"热启动：{args.resume}")
        model = PPO.load(args.resume, env=env, device="cpu", learning_rate=1e-4)
        model.batch_size = BATCH_SIZE
        model.n_epochs = N_EPOCHS
    else:
        print("从头训练精调策略")
        model = PPO("MlpPolicy", env, verbose=1, learning_rate=3e-4,
                    n_steps=256, batch_size=BATCH_SIZE, n_epochs=N_EPOCHS,
                    gamma=0.99, gae_lambda=0.95, ent_coef=0.002,
                    device="cpu", policy_kwargs=dict(net_arch=[128, 128]), seed=0)

    cur = FineCurriculum(probe_env_fn=lambda: ArmFineEnv(seed=777),
                         min_steps=100_000, probe_every=100_000,
                         probe_episodes=100, success_threshold=0.80,
                         start_idx=START_STAGE)
    model.learn(total_timesteps=args.steps,
                log_interval=5,
                callback=[
                    cur,
                    FineLog(print_every_steps=20_000, min_interval_s=10.0),
                    CSVLogger("fine", keys=("err_mm",)),
                    ProbeCSV(cur, "fine"),
                    eval_cb,
                ],
                progress_bar=False)
    out = os.path.join(HERE, "saves", "phase2_fine_newest.zip")
    model.save(out)
    print(f"已保存 {out}")


if __name__ == "__main__":
    main()
