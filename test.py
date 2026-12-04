"""phase 1-2 可视化/批量测试（夹爪臂，6 维动作）。

用法
----
    python test.py                 # 打开窗口，实时播放
    python test.py --headless 8    # 不开窗口，跑 8 局并打印成功率

说明
----
本项目的当前范围是 **phase 1（悬停）+ phase 2（姿态对准 + 夹爪张开）**：
到达 phase 2 即算成功，回合结束。phase 3-6（下压、闭合、搬运、归位）尚未实现。
"""
import argparse
import os
import sys
import time

import mujoco
import mujoco.viewer
import numpy as np
from stable_baselines3 import PPO

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from envs.arm_env import ArmEnv

HERE = os.path.dirname(os.path.abspath(__file__))


def run_episode(env, policy, viewer=None, fps=60.0):
    """跑一局，返回 (成功与否, 步数, 累计奖励, info)。"""
    obs, _ = env.reset()
    total, steps = 0.0, 0
    while True:
        action, _ = policy.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        total += reward
        steps += 1
        if viewer is not None:
            viewer.sync()
            time.sleep(1.0 / fps)
        if terminated or truncated:
            return bool(info.get("success", terminated and env.phase == 2)), steps, total, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--headless", type=int, default=0,
                    help=">0 时不开窗口，跑指定局数并统计成功率")
    ap.add_argument("--model", default=os.path.join(HERE, "saves", "model1.zip"))
    args = ap.parse_args()

    env = ArmEnv()
    if not os.path.exists(args.model):
        raise SystemExit(f"缺少模型：{args.model}")
    policy = PPO.load(args.model, device="cpu")

    if args.headless > 0:
        ok = 0
        for i in range(args.headless):
            success, steps, total, info = run_episode(env, policy)
            ok += int(success)
            print(f"第 {i+1} 局：{'✅' if success else '❌'} "
                  f"phase={info.get('final_phase')} 步数={steps} 奖励={total:.1f}")
        print(f"\n成功率 {ok}/{args.headless}")
        return

    print("启动可视化窗口（到达 phase 2 即重置）…")
    with mujoco.viewer.launch_passive(env.model, env.data,
                                      show_left_ui=False, show_right_ui=False) as viewer:
        viewer.cam.distance = 2.5
        viewer.cam.elevation = -30
        viewer.cam.azimuth = 90
        while viewer.is_running():
            success, steps, total, info = run_episode(env, policy, viewer=viewer)
            flag = "🎯 成功" if success else "⏱️ 未到达"
            print(f"{flag} | phase={info.get('final_phase')} 步数={steps} 奖励={total:.1f}")
            time.sleep(0.4)


if __name__ == "__main__":
    main()
