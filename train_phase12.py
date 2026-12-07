"""phase 1-2 训练脚本（夹爪臂，6 维动作，23 维观测）。

由你决定训练方式
----------------
    python train_phase12.py                      # 从头训练
    python train_phase12.py --resume saves/best_models/best_model.zip
    python train_phase12.py --resume newest      # 用 saves 里最新修改的那个 .zip

不再自动挑选模型：不带 `--resume` 就是从头开始。

其它参数
--------
    --steps 1500000   训练总步数
    --envs  16        并行环境数
    --save  saves/phase12_final.zip
"""
import argparse
import glob
import os
import sys

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from lib.callbacks import Phase2Curriculum, PhaseDiag
from lib.logging_utils import CSVLogger, ProbeCSV
from envs.arm_env import ArmEnv

HERE = os.path.dirname(os.path.abspath(__file__))

# 课程从第几档开始（0 起）：0 = 第 1 档。改这里即可从中间档继续训练。
START_STAGE = 0
#   粗定位共 9 档：0=50mm/0.900/0.800 ... 8=30mm/0.975/0.960

# ---- 训练速度相关（只影响速度，不影响模型结构）----
BATCH_SIZE = 1024     # 512 -> 1024：BLAS 更充分
N_EPOCHS = 6          # 10 -> 6：每轮梯度步数减半



def make_env(seed):
    """构造一个带固定种子的环境（DummyVecEnv 需要工厂函数）。"""
    def _init():
        # Monitor 负责把 episode 的回报/长度写进 info，SB3 才能记录
        # rollout/ep_rew_mean 与 rollout/ep_len_mean
        env = Monitor(ArmEnv())
        env.reset(seed=seed)
        return env
    return _init


def resolve_resume(spec):
    """把 `--resume` 解析成真实路径。

    spec 可以是：具体路径 / `newest`（saves 下最新的 .zip）/ 空字符串（从头训练）。
    """
    if not spec:
        return ""
    if spec == "newest":
        cands = glob.glob(os.path.join(HERE, "saves", "**", "*.zip"), recursive=True)
        cands = [c for c in cands if "best_models" not in c or True]
        if not cands:
            raise SystemExit("saves 下没有找到任何 .zip")
        newest = max(cands, key=os.path.getmtime)
        print(f"--resume newest -> {os.path.relpath(newest, HERE)}")
        return newest
    if not os.path.isabs(spec):
        spec = os.path.join(HERE, spec)
    if not os.path.exists(spec):
        raise SystemExit(f"--resume 指定的文件不存在：{spec}")
    return spec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1_500_000)
    ap.add_argument("--envs", type=int, default=16)
    ap.add_argument("--resume", default="", help="模型路径或 newest；留空=从头训练")
    ap.add_argument("--save", default=os.path.join("saves", "model1.zip"),
                    help="默认 saves/model1.zip（phase 2 刚训完的模型）")
    args = ap.parse_args()

    env = DummyVecEnv([make_env(i) for i in range(args.envs)])
    eval_env = DummyVecEnv([make_env(1000)])

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=os.path.join(HERE, "saves", "best_models"),
        log_path=os.path.join(HERE, "saves", "eval_logs"),
        eval_freq=max(1000, 50_000 // args.envs),
        n_eval_episodes=5,
        deterministic=True,
        render=False,
        verbose=1,
    )

    resume = resolve_resume(args.resume)
    if resume:
        print(f"加载模型继续训练：{os.path.relpath(resume, HERE)}")
        model = PPO.load(resume, env=env, device="cpu", learning_rate=1e-4)
        # 超参来自 zip：显式覆盖提速项
        model.batch_size = BATCH_SIZE
        model.n_epochs = N_EPOCHS
    else:
        print("从头训练（未指定 --resume）")
        model = PPO("MlpPolicy", env, verbose=1, learning_rate=3e-4,
                    n_steps=512, batch_size=BATCH_SIZE, n_epochs=N_EPOCHS,
                    gamma=0.99, gae_lambda=0.95, ent_coef=0.005,
                    device="cpu", policy_kwargs=dict(net_arch=[256, 256]), seed=0)

    print(f"开始训练 phase 1-2：{args.steps} 步，{args.envs} 个环境")
    cur = Phase2Curriculum(probe_env_fn=ArmEnv, min_steps=100_000,
                           probe_every=100_000, probe_episodes=100,
                           success_threshold=0.80, target_rate=0.99,
                           start_idx=START_STAGE,
                           save_path=os.path.join('saves', 'phase2_newest.zip'),
                           clear_best_on_advance=True)
    model.learn(
        total_timesteps=args.steps,
        log_interval=5,
        callback=[
            cur,
            PhaseDiag(print_every_steps=50_000, min_interval_s=10.0),
            CSVLogger("phase12", keys=("dxy_mm", "dz_mm", "contact_cube")),
            ProbeCSV(cur, "phase12"),
            eval_callback,
        ],
        progress_bar=False,
    )
    out = os.path.join(HERE, args.save)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    model.save(out)
    print(f"训练完成，已保存 {out}")


if __name__ == "__main__":
    main()
