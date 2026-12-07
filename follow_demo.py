"""跟随策略演示：方块在传送带上移动，手臂用学到的策略跟住它。

与 demo.py 的区别
-----------------
demo.py 是"静态快照"流水线（phase1-2 -> phase3-4 -> 脚本搬运）；
本脚本演示**动态跟随**：方块以指定带速持续移动，策略输出 7 维动作
（第 7 维是它自己学出来的提前量 lead）。

用法
----
    python follow_demo.py                       # 默认 0.20 m/s，开窗口
    python follow_demo.py --speed 0.12          # 换带速
    python follow_demo.py --headless --episodes 10   # 只统计、不开窗口
"""
import argparse
import os
import time

import mujoco
import numpy as np
from stable_baselines3 import PPO

from envs.arm_env import ArmEnv

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "saves", "follow_best.zip")
PICK_X = -0.45


def build_env(speed):
    env = ArmEnv()
    env.enable_belt_train(speed, speed, lead_nominal=0.0, learn_lead=True)
    env.still_threshold = 10
    env.dist_threshold = 0.015
    env.angle1_threshold = 0.96
    env.angle2_threshold = 0.80
    return env


def run_episode(env, model, viewer=None, disp=None, speed_scale=1.0, verbose=False):
    obs, _ = env.reset()
    errs, leads = [], []
    ok = False
    for _ in range(env.max_steps):
        act, _ = model.predict(obs, deterministic=True)
        obs, _r, term, trunc, info = env.step(act)
        if viewer is not None:
            disp.qpos[:] = env.data.qpos
            disp.qvel[:] = env.data.qvel
            viewer.sync()
            if speed_scale > 0:
                time.sleep(1.0 / (60.0 * speed_scale))
        ee = np.asarray(env.data.site_xpos[env.ee_id], dtype=float)
        cube = np.asarray(env.data.xpos[env.box_body_id], dtype=float)
        if abs(env.box_pos[0] - PICK_X) < env.belt_train["window"]:
            errs.append(1000.0 * np.hypot(ee[0] - cube[0], ee[1] - cube[1]))
            leads.append(1000.0 * env.lead_now)
        if info.get("success"):
            ok = True
            break
        if term or trunc:
            break
    err = float(np.median(errs)) if errs else float("nan")
    lead = float(np.mean(leads)) if leads else float("nan")
    if verbose:
        print(f"  跟随 {'✅' if ok else '❌'} | 窗口内误差中位 {err:5.1f} mm | "
              f"学到的 lead {lead:5.1f} mm")
    return ok, err, lead


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speed", type=float, default=0.20, help="带速 m/s")
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--headless", action="store_true", help="不开窗口")
    ap.add_argument("--playback", type=float, default=1.0, help="回放倍速")
    args = ap.parse_args()

    model = PPO.load(MODEL, device="cpu")
    env = build_env(args.speed)
    n_act = int(model.action_space.shape[0])
    print(f"带速 {args.speed:.2f} m/s | 动作维度 {n_act}（7 = 含学习 lead）")

    if args.headless:
        oks, errs, leads = 0, [], []
        for _ in range(args.episodes):
            ok, err, lead = run_episode(env, model, verbose=True)
            oks += ok
            errs.append(err)
            leads.append(lead)
        print(f"\n成功 {oks}/{args.episodes} | 误差中位 {np.nanmedian(errs):.1f} mm "
              f"| lead 均值 {np.nanmean(leads):.1f} mm")
        return

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.sync()
        for _ in range(args.episodes):
            if not viewer.is_running():
                break
            run_episode(env, model, viewer=viewer, disp=env.data,
                        speed_scale=args.playback, verbose=True)


if __name__ == "__main__":
    main()
