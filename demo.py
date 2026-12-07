"""连续抓取演示（RL 抓取 + 脚本搬运）。

每个循环
--------
1. 随机方块位置（A 带），可选视觉定位（`--vision`）
2. **phase 1-2**：`saves/model1.zip` —— 悬停 + 对准 + 张开夹爪
3. **phase 3-4**：`saves/model2.zip` —— 下压 + 自动闭合 + 抬起
4. **phase 5-6**：脚本 IK —— 搬运 + 放置 + 回位（复用 `show.py`）
5. 回位后重新随机方块位置，进入下一循环

用法
----
    python demo.py                          # 开窗口，默认 20 轮，用两个 RL 模型
    python demo.py --no-window --cycles 10 --seed 3
    python demo.py --no-vision              # 关掉相机，直接用真值（默认用相机）
    python demo.py --scripted               # 退化为纯脚本 IK（不加载模型）
    python demo.py --stage 3                # 抓取环境用第 3 档偏差设定（bias ±0.6%）

说明
----
场景里只有一个方块（freejoint），每轮把同一个方块**瞬移**回 A 带；
要多方块需在 XML 里预置多个 body。
"""
import argparse
import contextlib
import io
import os
import random
import sys
import time

import mujoco
import mujoco.viewer
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import show as sh
from envs.arm_env import ArmEnv
from envs.arm_grasp import ArmGraspEnv
from train_grasp import GraspCurriculum

# ---- 方块区域：与训练覆盖范围一致（ArmEnv/GraspEnv 的出生范围）----
CUBE_X = (-0.47, 0.22)
CUBE_Y = (0.48, 0.82)
# 纯脚本模式不受训练范围限制，可以用更宽的区域
CUBE_X_SCRIPTED = (-0.75, -0.25)
CUBE_Y_SCRIPTED = (0.50, 0.78)
DROPS = [(0.65, -0.45), (0.55, -0.30), (0.70, -0.55), (0.60, -0.20)]
SUCCESS_MM = 30.0

MODEL_P12 = os.path.join(HERE, "saves", "model1.zip")
MODEL_P34 = os.path.join(HERE, "saves", "model2.zip")


class Demo:
    """两个 RL 模型接力抓取，再用脚本完成搬运/放置/回位。"""

    def __init__(self, viewer=None, speed=1.0, use_vision=True, scripted=False, stage=3):
        self.env12 = ArmEnv()
        self.env12.reset()
        self.scripted = bool(scripted)
        self.stage = int(stage)
        self.use_vision = bool(use_vision)
        self.locator = None
        self.viewer = viewer
        self.sleep_dt = 0.0 if viewer is None else 1.0 / (60.0 * max(0.05, speed))

        # 显示缓冲：两个 env 共用同一个 model，渲染时把活动 env 的状态拷过来
        self.disp = mujoco.MjData(self.env12.model)

        # 脚本部分（搬运/放置/回位）复用 show.py
        self.show = sh.Show(self.env12, viewer=None)

        if not self.scripted:
            from stable_baselines3 import PPO
            self.p12 = PPO.load(MODEL_P12, device="cpu")
            self.p34 = PPO.load(MODEL_P34, device="cpu")
            self.env34 = ArmGraspEnv()
            self.env34.reset()
            self.env34._set_grasp_stage(*GraspCurriculum.STAGES[self.stage - 1])
        else:
            self.p12 = self.p34 = None
            self.env34 = None

        if self.use_vision:
            from lib.vision_locator import VisionLocator
            self.locator = VisionLocator(self.env12)

    # ---------- 渲染 ----------
    def attach_viewer(self, viewer, speed=1.0):
        self.viewer = viewer
        self.sleep_dt = 1.0 / (60.0 * max(0.05, speed))

    def _sync(self, env):
        if self.viewer is None:
            return
        self.disp.qpos[:] = env.data.qpos
        self.disp.qvel[:] = env.data.qvel
        self.viewer.sync()
        if self.sleep_dt:
            time.sleep(self.sleep_dt)

    # ---------- 场景 ----------
    def spawn_cube(self, xy, env=None):
        env = env or self.env12
        pos = np.array([xy[0], xy[1], sh.BELT_Z + sh.CUBE_HALF])
        env.data.qpos[env.box_qpos_adr:env.box_qpos_adr + 3] = pos
        env.data.qpos[env.box_qpos_adr + 3:env.box_qpos_adr + 7] = [1, 0, 0, 0]
        env.data.qvel[env.box_qvel_adr:env.box_qvel_adr + 6] = 0.0
        mujoco.mj_forward(env.model, env.data)
        env.box_pos = pos.copy()

    def look(self, n_frames=1):
        if self.locator is None:
            return None
        xy, _det = self.locator.cube_xy(n_frames=n_frames)
        return xy

    # ---------- 交接：ArmEnv -> ArmGraspEnv ----------
    def handoff(self):
        """把 phase 1-2 结束时的状态交给 grasp env，从 phase 3 开始。"""
        g, a = self.env34, self.env12
        g.reset()                                   # 初始化内部字段（会随机摆位，随后覆盖）
        g.data.qpos[:] = a.data.qpos
        g.data.qvel[:] = a.data.qvel
        g.data.time = a.data.time
        mujoco.mj_forward(g.model, g.data)
        g.box_pos = g.data.xpos[g.box_body_id].copy()
        g.cube_z0 = float(g.box_pos[2])
        g.z_start = g.cube_z0 + g.START_DZ
        g.z_cmd = g.z_start
        g.z_ref = g.z_start
        g.z_trim = 0.0
        g.ramp_t = 0
        g.steps = 0
        g.phase = 3
        g.grip_cmd = 0.045
        g.still_count = 0
        g.closing = False
        g._measure()
        g._prev_dxy = g.dxy

    # ---------- 单轮 ----------
    def one_cycle(self, cube_xy, drop_xy, n_frames=1, verbose=False):
        """返回 (抓取成功, 落点误差 m, 定位误差 m, 步数)。"""
        buf = io.StringIO()
        sink = contextlib.redirect_stdout(buf) if not verbose else contextlib.nullcontext()

        loc_err = float("nan")
        target = cube_xy

        if self.scripted:
            self.env12.reset()
            self.show.env = self.env12
            self.show.m, self.show.d = self.env12.model, self.env12.data
            self.show.roll_hold = None
            self.show.steps = 0
            self.show.t0 = time.time()
            self.spawn_cube(cube_xy)
            if self.use_vision:
                est = self.look(n_frames)
                if est is not None:
                    target = (float(est[0]), float(est[1]))
                    loc_err = float(np.linalg.norm(est - np.array(cube_xy)))
            with contextlib.redirect_stdout(buf):
                self.show.run(target, drop_xy)
            if verbose:
                print(buf.getvalue())
            landed = self.show.cube()
            err = float(np.linalg.norm(landed[:2] - np.array(drop_xy)))
            return True, err, loc_err, self.show.steps

        # ---- 1) phase 1-2 ----
        self.env12.reset()
        self.spawn_cube(cube_xy)
        obs = self.env12._get_obs()
        if self.use_vision:
            est = self.look(n_frames)
            if est is not None:
                target = (float(est[0]), float(est[1]))
                loc_err = float(np.linalg.norm(est - np.array(cube_xy)))
        # 目标点：策略看的是 obs 里的目标，这里方块已经摆到 target，无需额外设置

        info = {}
        ok12 = False
        with sink:
            for _ in range(300):
                action, _ = self.p12.predict(obs, deterministic=True)
                obs, _r, term, trunc, info = self.env12.step(action)
                self._sync(self.env12)
                if info.get("success"):
                    ok12 = True
                    break
                if term or trunc:
                    break
        if not ok12:
            return False, float("nan"), loc_err, self.env12.steps

        # ---- 2) phase 3-4 ----
        self.handoff()
        obs = self.env34._get_obs()
        ok34 = False
        with sink:
            for _ in range(self.env34.max_steps):
                action, _ = self.p34.predict(obs, deterministic=True)
                obs, _r, term, trunc, info = self.env34.step(action)
                self._sync(self.env34)
                if info.get("success"):
                    ok34 = True
                    break
                if term or trunc:
                    break
        if not ok34:
            return False, float("nan"), loc_err, self.env34.steps

        # ---- 3) 脚本搬运 / 放置 / 回位 ----
        self.show.env = self.env34
        self.show.m, self.show.d = self.env34.model, self.env34.data
        self.show.roll_hold = None
        self.show.steps = 0
        self.show.t0 = time.time()
        buf2 = io.StringIO()
        with contextlib.redirect_stdout(buf2):
            _landed, err = self.show.transfer_and_place(drop_xy, grip=0.0)
            self.show.return_home()
        if verbose:
            print(buf2.getvalue())
        return True, err, loc_err, self.show.steps


def run_cycles(demo, cycles, rng, verbose=False, n_frames=1):
    ok, errs, times, loc_errs, grasp_fail = 0, [], [], [], 0
    head = f"{'轮次':<5}{'方块 (x, y)':<20}{'落点 (x, y)':<20}"
    if demo.use_vision:
        head += f"{'定位误差':>11}"
    head += f"{'抓取':>6}{'落点误差':>11}{'耗时':>9}"
    print(head)
    for i in range(1, cycles + 1):
        if demo.scripted:
            cube = (rng.uniform(*CUBE_X_SCRIPTED), rng.uniform(*CUBE_Y_SCRIPTED))
        else:
            cube = (rng.uniform(*CUBE_X), rng.uniform(*CUBE_Y))
        drop = rng.choice(DROPS)
        ok_grasp, err, loc, steps = demo.one_cycle(cube, drop, n_frames=n_frames,
                                                   verbose=verbose)
        good = ok_grasp and (err < SUCCESS_MM / 1000.0)
        ok += good
        grasp_fail += int(not ok_grasp)
        if np.isfinite(err):
            errs.append(err * 1000.0)
        if np.isfinite(loc):
            loc_errs.append(loc * 1000.0)
        times.append(steps * 0.01)
        c = f"({cube[0]:+.2f}, {cube[1]:.2f})"
        d = f"({drop[0]:+.2f}, {drop[1]:+.2f})"
        line = f"{i:<5}{c:<20}{d:<20}"
        if demo.use_vision:
            line += f"{loc * 1000:>9.1f} mm" if np.isfinite(loc) else f"{'—':>11}"
        line += f"{'✅' if ok_grasp else '❌':>6}"
        line += f"{err * 1000:>9.1f} mm" if np.isfinite(err) else f"{'—':>11}"
        line += f"{steps * 0.01:>8.1f} s"
        line += '  ✅' if good else '  ❌'
        print(line)
    return ok, errs, times, loc_errs, grasp_fail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cycles", type=int, default=20, help="循环次数")
    ap.add_argument("--speed", type=float, default=1.0, help="窗口回放倍速")
    ap.add_argument("--seed", type=int, default=0, help="随机种子（0 = 每次不同）")
    ap.add_argument("--no-window", action="store_true", help="不开窗口，只打印")
    ap.add_argument("--verbose", action="store_true", help="打印每段细节")
    ap.add_argument("--no-vision", action="store_true", help="关掉相机，直接用真值（默认用相机）")
    ap.add_argument("--frames", type=int, default=1, help="视觉多帧中位数（真机才有用）")
    ap.add_argument("--scripted", action="store_true", help="纯脚本 IK（不加载模型）")
    ap.add_argument("--stage", type=int, default=3, choices=[1, 2, 3, 4, 5],
                    help="抓取环境用第几档课程设定（默认 3：bias ±0.6%%）")
    args = ap.parse_args()

    rng = random.Random(args.seed if args.seed else None)
    demo = Demo(use_vision=not args.no_vision, scripted=args.scripted, stage=args.stage)

    if args.no_window:
        ok, errs, times, locs, gfail = run_cycles(demo, args.cycles, rng,
                                                  verbose=args.verbose,
                                                  n_frames=args.frames)
        total = args.cycles
        print(f"\n成功 {ok}/{total}（{ok / total:.0%}）"
              f" | 抓取失败 {gfail} 次"
              f" | 平均落点误差 {np.mean(errs):.1f} mm（最大 {max(errs):.1f}）"
              f" | 平均耗时 {np.mean(times):.1f} s")
        if locs:
            print(f"视觉定位误差：中位 {np.median(locs):.2f} mm（最大 {max(locs):.2f}）")
        return

    with mujoco.viewer.launch_passive(demo.env12.model, demo.disp,
                                      show_left_ui=False,
                                      show_right_ui=False) as viewer:
        viewer.cam.distance = 2.6
        viewer.cam.elevation = -32
        viewer.cam.azimuth = 60
        demo.attach_viewer(viewer, speed=args.speed)
        demo._sync(demo.env12)
        ok, errs, times, locs, gfail = run_cycles(demo, args.cycles, rng,
                                                  verbose=args.verbose,
                                                  n_frames=args.frames)
        print(f"\n成功 {ok}/{args.cycles}（{ok / args.cycles:.0%}）"
              f" | 抓取失败 {gfail} 次"
              f" | 平均落点误差 {np.mean(errs):.1f} mm")
        print("\n循环结束，关闭窗口退出。")
        while viewer.is_running():
            viewer.sync()
            time.sleep(0.05)


if __name__ == "__main__":
    main()
