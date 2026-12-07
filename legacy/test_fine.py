"""两段式接力测试：粗定位（phase 1）-> IK 精调（phase 2）。

流程
----
1. `ArmEnv` 从头开始，用 `saves/phase2.zip`（粗定位策略）跑到 phase 2；
2. 打开 `phase2_ik`，控制律切成 `ctrl = q_IK + τ_bias/kp + action*ik_scale`；
3. 用 `saves/fine.zip`（精调策略）继续；没有该文件时退化为"零残差"，
   即纯 IK 控制，用来验证接力链路与 IK 精度。

用法
----
    python test_fine.py                 # 开窗口
    python test_fine.py --headless 5    # 批量，打印最终误差（mm）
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


def run_episode(env, coarse, fine, viewer=None, fps=60.0, verbose=True):
    """跑一局两段式接力，返回 (成功, 最终误差 mm, 步数)。"""
    # 每局开始先恢复粗定位判据：上一局精调阶段会把阈值改严（4 mm / 0.995），
    # 若不清除，下一局的 phase 1 会因为这些严判据永远达不到而超时。
    env._set_dist(0.05)
    env._set_angle1(0.90)
    env._set_angle2(0.80)
    obs, _ = env.reset()
    steps = 0

    # ---- 第一段：粗定位 ----
    while env.phase == 1:
        action, _ = coarse.predict(obs, deterministic=True)
        obs, _, terminated, truncated, info = env.step(action)
        steps += 1
        if viewer is not None:
            viewer.sync()
            time.sleep(1.0 / fps)
        if terminated or truncated:
            # 旧模型与新观测（夹爪朝向改用 body 帧）不兼容时会走到这里
            print("❌ phase 1 未能在步数预算内到达 phase 2；"
                  "若模型是旧版训练的，需用 train_phase12.py 重训")
            return False, float("nan"), steps, info

    # ---- 第二段：IK 精调 ----
    # 切到精调判据（与 ArmFineEnv 一致），否则粗定位的 5 cm 判据会立刻判成功
    env._set_dist(0.004)
    env._set_angle1(0.995)
    env._set_angle2(0.990)
    while True:
        if fine is not None:
            action, _ = fine.predict(obs, deterministic=True)
        else:
            # 零残差 + 夹爪全开：纯 IK 兜底（否则夹爪只开一半，永远不满足判据）
            action = np.array([0, 0, 0, 0, 0, 1.0], dtype=np.float32)
        obs, _, terminated, truncated, info = env.step(action)
        steps += 1
        if viewer is not None:
            viewer.sync()
            time.sleep(1.0 / fps)
        if terminated or truncated:
            break

    target = np.array([env.box_pos[0], env.box_pos[1], env.box_pos[2] + 0.15])
    err_mm = float(np.linalg.norm(env.data.site_xpos[env.ee_id] - target)) * 1000.0
    if verbose:
        flag = "✅" if info.get("success") else "❌"
        print(f"{flag} phase={info.get('final_phase')} 步数={steps} "
              f"末端误差={err_mm:.2f} mm")
    return bool(info.get("success")), err_mm, steps, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--headless", type=int, default=0)
    ap.add_argument("--fine-only", action="store_true",
                    help="跳过 phase 1，直接在 ArmFineEnv 里验证 IK 精调")
    ap.add_argument("--bias", type=float, default=0.0,
                    help="仅 --fine-only 时生效：IK 模型偏差（0 = 纯 IK 可达亚毫米）")
    ap.add_argument("--coarse", default=os.path.join(HERE, "saves", "phase2_newest.zip"),
                    help="粗定位模型路径（必须显式指定，不做自动挑选）")
    ap.add_argument("--fine", default=os.path.join(HERE, "saves", "fine.zip"))
    args = ap.parse_args()

    if args.fine_only:
        from envs.arm_fine import ArmFineEnv
        env = ArmFineEnv(bias=args.bias, bias_random=False)
        print(f"--fine-only：bias={args.bias:.3%}，只验证第二段")
        obs, info = env.reset()
        done = False
        for k in range(env.max_steps):
            obs, _, te, tr, info = env.step(np.array([0, 0, 0, 0, 0, 1.0]))
            if te or tr:
                break
        print(f"{'✅' if info.get('success') else '❌'} 步数={k + 1} "
              f"末端误差={info.get('err_mm', float('nan')):.2f} mm")
        return

    env = ArmEnv()
    env.max_steps = 250          # phase 2 的 IK 收敛需要约 2~3 s（200~300 步）

    coarse_path = args.coarse
    if not os.path.isabs(coarse_path):
        coarse_path = os.path.join(HERE, coarse_path)
    if not os.path.exists(coarse_path):
        raise SystemExit(f"粗定位模型不存在：{coarse_path}\n"
                         f"请用 --coarse <路径> 指定；从头训练请先跑 train_phase12.py")
    print(f"粗定位模型：{os.path.relpath(coarse_path, HERE)}")
    coarse = PPO.load(coarse_path, device="cpu")
    fine = PPO.load(args.fine, device="cpu") if os.path.exists(args.fine) else None
    if fine is None:
        print("⚠️ 未找到精调模型，第二段退化为纯 IK（零残差）")

    if args.headless:
        ok = 0
        errs = []
        for _ in range(args.headless):
            success, err, _, _ = run_episode(env, coarse, fine)
            ok += int(success)
            if not np.isnan(err):
                errs.append(err)
        print(f"\n成功 {ok}/{args.headless} | 误差中位 {np.median(errs):.2f} mm")
        return

    print("启动窗口：粗定位 -> IK 精调")
    with mujoco.viewer.launch_passive(env.model, env.data,
                                      show_left_ui=False, show_right_ui=False) as viewer:
        viewer.cam.distance = 2.2
        viewer.cam.elevation = -35
        viewer.cam.azimuth = 95
        while viewer.is_running():
            run_episode(env, coarse, fine, viewer=viewer)
            time.sleep(0.3)


if __name__ == "__main__":
    main()
