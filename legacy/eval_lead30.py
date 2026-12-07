"""30 局可靠评估（0.12 / 0.16 / 0.20）。"""
import sys

sys.path.insert(0, ".")

import numpy as np
from stable_baselines3 import PPO

from envs.arm_env import ArmEnv

SPEEDS = (0.12, 0.16, 0.20)
EPS = 30


def run(model, v, episodes=EPS, thresh=0.015):
    env = ArmEnv()
    env.enable_belt_train(v, v, lead_nominal=0.0, learn_lead=True)
    env.still_threshold = 10
    env.dist_threshold = thresh
    env.angle1_threshold = 0.96
    env.angle2_threshold = 0.80
    env.reset(seed=0)

    ok_n = 0
    meds, leads = [], []
    for _ in range(episodes):
        obs, _ = env.reset()
        win, lead_win = [], []
        for _ in range(env.max_steps):
            act, _ = model.predict(obs, deterministic=True)
            obs, r, te, tr, info = env.step(act)
            ee = np.asarray(env.data.site_xpos[env.ee_id], dtype=float)
            cube = np.asarray(env.data.xpos[env.box_body_id], dtype=float)
            if abs(env.box_pos[0] - env.belt_train["pick_x"]) < env.belt_train["window"]:
                win.append(1000.0 * np.hypot(ee[0] - cube[0], ee[1] - cube[1]))
                lead_win.append(env.lead_now * 1000.0)
            if info.get("success"):
                ok_n += 1
                break
            if te or tr:
                break
        meds.append(np.median(win) if win else np.nan)
        leads.append(np.mean(lead_win) if lead_win else np.nan)
    return ok_n / episodes, np.nanmedian(meds), np.nanmean(leads)


def main():
    model = PPO.load("saves/follow_best.zip", device="cpu")
    print(f"每档 {EPS} 局\n")
    print(f"{'带速':>6}{'成功率':>9}{'窗口内中位误差':>15}{'学到的 lead':>13}")
    for v in SPEEDS:
        rate, med, lead = run(model, v)
        print(f"{v:>6.2f}{rate*100:>8.0f}%{med:>13.1f}mm{lead:>11.0f}mm")


if __name__ == "__main__":
    main()
