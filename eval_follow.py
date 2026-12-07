"""评估跟随策略：不同带速下的成功率与跟随误差。

用法
----
    python eval_follow.py --model saves/follow.zip --episodes 20
"""
import argparse
import os

import numpy as np
from stable_baselines3 import PPO

from envs.arm_env import ArmEnv

SPEEDS = (0.05, 0.08, 0.10, 0.12, 0.15)


def run(model, v, episodes, seed=0):
    env = ArmEnv()
    env.enable_belt_train(v, v)
    env.still_threshold = 10
    env.dist_threshold = 0.015
    env.angle1_threshold = 0.96
    env.angle2_threshold = 0.80
    env.reset(seed=seed)

    ok = 0
    errs = []
    steps = []
    for _ in range(episodes):
        obs, _ = env.reset()
        done = False
        k = 0
        while not done:
            act, _ = model.predict(obs, deterministic=True)
            obs, r, te, tr, info = env.step(act)
            ee = np.asarray(env.data.site_xpos[env.ee_id], dtype=float)
            cube = np.asarray(env.data.xpos[env.box_body_id], dtype=float)
            errs.append(1000.0 * np.hypot(ee[0] - cube[0], ee[1] - cube[1]))
            k += 1
            done = te or tr
            if info.get("success"):
                ok += 1
                steps.append(k)
                break
    return ok / episodes, float(np.median(errs)), float(np.mean(steps)) if steps else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join("saves", "follow.zip"))
    ap.add_argument("--episodes", type=int, default=20)
    args = ap.parse_args()

    model = PPO.load(args.model, device="cpu")
    print(f"{'带速':>6}{'成功率':>10}{'中位跟随误差':>14}{'平均步数':>10}")
    for v in SPEEDS:
        rate, err, st = run(model, v, args.episodes)
        print(f"{v:>6.2f}{rate*100:>9.0f}%{err:>12.1f}mm{st:>10.0f}")


if __name__ == "__main__":
    main()
