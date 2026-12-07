"""干净评估：只看抓取窗口内的跟随误差；并与纯 IK（零残差）对比。"""
import sys

sys.path.insert(0, ".")

import numpy as np
from stable_baselines3 import PPO

from envs.arm_env import ArmEnv

SPEEDS = (0.05, 0.08, 0.10, 0.12, 0.15)


def episode(env, model=None):
    obs, _ = env.reset()
    d = env.data
    win = []
    ok = False
    for _ in range(env.max_steps):
        if model is None:
            act = np.zeros(6)
            act[5] = 1.0
        else:
            act, _ = model.predict(obs, deterministic=True)
        obs, r, te, tr, info = env.step(act)
        ee = np.asarray(d.site_xpos[env.ee_id], dtype=float)
        cube = np.asarray(d.xpos[env.box_body_id], dtype=float)
        if abs(env.box_pos[0] - env.belt_train["pick_x"]) < env.belt_train["window"]:
            win.append(1000.0 * np.hypot(ee[0] - cube[0], ee[1] - cube[1]))
        if info.get("success"):
            ok = True
            break
        if te or tr:
            break
    return ok, (float(np.median(win)) if win else float("nan"),
                float(np.max(win)) if win else float("nan"))


def main():
    model = PPO.load("saves/follow.zip", device="cpu")
    print(f"{'带速':>6}{'策略成功率':>12}{'窗口内中位':>12}{'窗口内最大':>12}{'纯IK中位':>12}")
    for v in SPEEDS:
        env = ArmEnv()
        env.enable_belt_train(v, v)
        env.still_threshold = 10
        env.dist_threshold = 0.015
        env.angle1_threshold = 0.96
        env.angle2_threshold = 0.80
        env.reset(seed=0)

        ok_n = 0
        med, mx = [], []
        for _ in range(10):
            ok, (m, x) = episode(env, model)
            ok_n += ok
            med.append(m)
            mx.append(x)
        _, (bmed, _) = episode(env, None)
        print(f"{v:>6.2f}{ok_n * 10:>11.0f}%{np.nanmedian(med):>11.1f}mm"
              f"{np.nanmax(mx):>11.1f}mm{bmed:>11.1f}mm")


if __name__ == "__main__":
    main()
