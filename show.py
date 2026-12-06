"""可视化全流程：抓取 -> 搬运 -> 放置 -> 回位（纯脚本 IK，不含策略）。

窗口里只留 3D 场景，左右两侧的 UI 面板已关闭
（`launch_passive(..., show_left_ui=False, show_right_ui=False)`）。

用法
----
    python show.py                      # 默认方块 (-0.45, 0.62)，落点 (0.65, -0.45)
    python show.py -x -0.6 -y 0.7       # 指定方块位置
    python show.py --drop 0.6 -0.5      # 指定落点
    python show.py --speed 0.5          # 慢放
    python show.py --no-window          # 不开窗口，只打印（调试/无显示环境用）

窗口操作
--------
    鼠标左键拖动 = 旋转 / 滚轮 = 缩放 / 关闭窗口 = 退出
"""
import argparse
import math
import os
import sys
import time

import mujoco
import mujoco.viewer
import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from envs.arm_env import ArmEnv

# ---- 常量（与 envs/arm_grasp.py 保持一致）----
PAD_HALF = 0.04          # 指垫半高（8 cm 高）
CUBE_HALF = 0.025
BELT_Z = 0.350
PAD_GAP = 0.006          # 指垫底距带面的余量
LIFT_DZ = 0.06
TRANSFER_Z = 0.62        # 转移高度（放低，减少腕部转动造成的搓动）
PAD_HOLD_Z = 0.358       # 闭合期间维持的指垫底高度（比方块底面 0.350 高 8 mm）
RELEASE_CLEAR = 0.02     # 释放时方块底面高于带面的高度
F_MIN = 0.20             # 判定【已接触】的最小力
F_CARRY = 1.20           # 抬升前要夹到的力（实测 0.9 N 才扛得住搬运加速度）
CLOSE_RATE = 0.0012
HOME_Q = np.array([1.57, -1.15, 2.0, 0.725])


class Show:
    """脚本控制 + 可选渲染。"""

    def __init__(self, env, viewer=None, speed=1.0):
        self.env = env
        self.m, self.d = env.model, env.data
        self.viewer = viewer
        # 渲染时按 60 fps 限速；不渲染则全速跑
        self.sleep_dt = 0.0 if viewer is None else 1.0 / (60.0 * max(0.05, speed))
        self.phase = "-"
        self.roll_hold = None
        self.steps = 0          # 控制步计数（每步 10 ms 仿真时间）

    # ---------- 基础 ----------
    def ee(self):
        return self.d.site_xpos[self.env.ee_id].copy()

    def cube(self):
        return self.d.xpos[self.env.box_body_id].copy()

    def pad_bottom(self):
        zl = float(self.d.geom_xpos[self.env.finger_L_id][2]) - PAD_HALF
        zr = float(self.d.geom_xpos[self.env.finger_R_id][2]) - PAD_HALF
        return min(zl, zr)

    def forces(self):
        fl = fr = 0.0
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            pair = {c.geom1, c.geom2}
            if self.env.box_geom_id not in pair:
                continue
            f = np.zeros(6)
            mujoco.mj_contactForce(self.m, self.d, i, f)
            if self.env.finger_L_id in pair:
                fl += abs(float(f[0]))
            if self.env.finger_R_id in pair:
                fr += abs(float(f[0]))
        return fl, fr

    def _belt(self):
        """带面摩擦（0 带速时走 MuJoCo 原生摩擦；>0 时走等效模型）。"""
        if hasattr(self.env, "_belt"):
            self.env._belt()

    def _sync(self):
        if self.viewer is not None:
            self.viewer.sync()
            if self.sleep_dt:
                time.sleep(self.sleep_dt)

    def step(self, target, grip, n=1):
        """推进 n 个控制步（每步 5 次 mj_step）。"""
        for _ in range(n):
            if self.roll_hold is None:
                q = self.env._gravity_ff(self.env._ik_target_q(np.asarray(target)))
            else:
                # 已夹住方块：roll 冻结，避免指垫在方块侧面搓动把它带下去
                q = self.env._gravity_ff(
                    self.env._ik_target_q(np.asarray(target), roll_align=False))
                q[4] = self.roll_hold
            self.d.ctrl[:5] = q
            self.d.ctrl[5] = float(grip)
            self.d.ctrl[6] = -float(grip)
            for _ in range(5):
                self._belt()
                mujoco.mj_step(self.m, self.d)
            self.steps += 1
            self.env.box_pos = self.d.xpos[self.env.box_body_id].copy()
            self._sync()

    def move(self, target, grip, speed=0.28, label=""):
        """按距离决定时长（smoothstep，端点速度为 0），最多补 40 步收敛。"""
        start = self.ee()
        target = np.asarray(target, dtype=float)
        dist = float(np.linalg.norm(target - start))
        n = max(15, int(dist / (max(0.02, speed) * 0.01)))
        for i in range(1, n + 1):
            f = i / n
            sc = f * f * (3.0 - 2.0 * f)
            self.step(start + (target - start) * sc, grip, 1)
        # 只处理小残差，避免"原地罚站"
        for _ in range(40):
            delta = target - self.ee()
            d = float(np.linalg.norm(delta))
            if d < 0.004:
                break
            self.step(self.ee() + delta / max(1e-9, d) * min(0.002, d), grip, 1)
        self.report(label)

    # ---------- 报告 ----------
    def report(self, label=""):
        fl, fr = self.forces()
        off = self.cube() - self.ee()
        el = self.steps * 0.01          # 仿真时间（每控制步 10 ms）
        print(f"  [{self.phase}] {label:<10} ee={np.round(self.ee(), 3)} "
              f"pad={self.pad_bottom():.3f} 力={fl:.2f}/{fr:.2f} N "
              f"方块偏移={np.round(off, 3)} | t=+{el:4.1f}s")

    # ---------- 路径辅助 ----------
    @staticmethod
    def arc_mid(a, b, radius=0.78, z=None, via=math.pi / 4):
        """取中间点：走向"两带之间"的方向（默认 45°），半径固定，手臂保持伸展。

        起止方位角接近 180° 相反时，"最短转向"会绕到手臂后方，
        因此这里在相差 180° 的两个候选里选靠近 via 的那个。
        """
        ta = math.atan2(a[1], a[0])
        tb = math.atan2(b[1], b[0])
        d = (tb - ta + math.pi) % (2 * math.pi) - math.pi
        cands = [ta + 0.5 * d, ta + 0.5 * d + math.pi]
        tm = min(cands, key=lambda t: abs((t - via + math.pi) % (2 * math.pi) - math.pi))
        zz = z if z is not None else TRANSFER_Z
        return (radius * math.cos(tm), radius * math.sin(tm), zz)

    # ---------- 可复用的后半段（供 RL 抓取接力）----------
    def transfer_and_place(self, drop_xy, grip=0.0):
        """第 5~7 步：搬运 -> 下压 -> 释放。返回 (landed_xyz, 落点误差 m)。"""
        env = self.env
        cube_xy = (float(self.cube()[0]), float(self.cube()[1]))
        if self.roll_hold is None:
            self.roll_hold = float(self.d.qpos[env.roll_qpos_adr])   # 抓住后冻结 roll

        self.phase = "5 搬运"
        # 必须让方块底面离带面 > 4 cm，否则横移会刮带面
        z_transfer = max(float(self.ee()[2]) + 0.02, 0.50)
        self.move((cube_xy[0], cube_xy[1], z_transfer), grip, label="微抬")
        mid = self.arc_mid(cube_xy, (drop_xy[0], drop_xy[1]),
                          radius=max(0.60, float(np.hypot(*cube_xy))), z=z_transfer)
        self.move(mid, grip, label="中途")
        self.move((drop_xy[0], drop_xy[1], z_transfer), grip, label="到落点上方")

        self.phase = "6 放置"
        hang = float(np.clip(self.cube()[2] - self.ee()[2], -0.07, -0.01))
        rel_z = BELT_Z + CUBE_HALF + RELEASE_CLEAR - hang
        self.move((drop_xy[0], drop_xy[1], rel_z), grip, speed=0.15, label="下压到释放高度")
        for _ in range(60):
            self.step((drop_xy[0], drop_xy[1], rel_z), grip, 1)
        self.report("静止")

        self.phase = "7 释放"
        for g in np.linspace(grip, 0.03, 25):
            self.step((drop_xy[0], drop_xy[1], rel_z), g, 1)
        for _ in range(50):
            self.step((drop_xy[0], drop_xy[1], rel_z), 0.03, 1)
        landed = self.cube()
        err = float(np.linalg.norm(landed[:2] - np.array(drop_xy)))
        print(f"  [7 释放] 方块落点 {np.round(landed, 3)} | 落点误差 {err * 1000:.1f} mm")
        return landed, err

    def return_home(self):
        """第 8 步：回 home。返回关节残差 (rad)。"""
        env = self.env
        self.phase = "8 回位"
        x, y = float(self.ee()[0]), float(self.ee()[1])
        self.move((x, y, max(float(self.ee()[2]), 0.52)), 0.03, label="先抬高")
        q_now = np.array([float(self.d.qpos[a]) for a in env.arm_qpos_adr])
        roll_now = float(self.d.qpos[env.roll_qpos_adr])
        n = 250
        for i in range(1, n + 1):
            f = i / n
            sc = f * f * (3.0 - 2.0 * f)
            q = q_now + (HOME_Q - q_now) * sc
            self.d.ctrl[:5] = env._gravity_ff(np.concatenate([q, [roll_now * (1 - sc)]]))
            self.d.ctrl[5] = 0.045
            self.d.ctrl[6] = -0.045
            for _ in range(5):
                self._belt()
                mujoco.mj_step(self.m, self.d)
            self._sync()
        for _ in range(300):
            q_now = np.array([float(self.d.qpos[a]) for a in env.arm_qpos_adr])
            if float(np.linalg.norm(q_now - HOME_Q)) < 0.02:
                break
            self.d.ctrl[:5] = env._gravity_ff(np.concatenate([HOME_Q, [0.0]]))
            self.d.ctrl[5] = 0.045
            self.d.ctrl[6] = -0.045
            for _ in range(5):
                self._belt()
                mujoco.mj_step(self.m, self.d)
            self._sync()
        q_end = np.array([float(self.d.qpos[a]) for a in env.arm_qpos_adr])
        res = float(np.linalg.norm(q_end - HOME_Q))
        print(f"  [8 回位] 关节残差 {1000 * res:.0f} mrad")
        return res


    # ---------- 主流程 ----------
    def run(self, cube_xy, drop_xy):
        env = self.env
        cube_z = CUBE_HALF + BELT_Z                     # 0.375

        # 1) 悬停
        self.phase = "1 悬停"
        self.move((cube_xy[0], cube_xy[1], cube_z + 0.15), 0.03, label="到上方 15cm")

        # 2) 下压（闭环到指垫底 0.356）
        self.phase = "2 下压"
        z = cube_z + 0.15
        for _ in range(400):
            if self.pad_bottom() <= BELT_Z + PAD_GAP + 0.001:
                break
            z -= 0.0015
            self.step((cube_xy[0], cube_xy[1], z), 0.03, 1)
        self.report("到位")

        # 3) 闭合（慢速，直到两侧有力）；期间维持指垫高度，避免下缘撬起方块
        self.phase = "3 闭合"
        grip = 0.045
        z_hold = z
        for _ in range(300):
            err = self.pad_bottom() - PAD_HOLD_Z
            if abs(err) > 0.0005:
                # 符号：pad 偏低(err<0) -> 抬高 z；单步限幅 0.5 mm 防振荡
                z_hold -= float(np.clip(0.8 * err, -0.0005, 0.0005))
                z_hold = float(np.clip(z_hold, 0.33, 0.50))
            self.step((cube_xy[0], cube_xy[1], z_hold), grip, 1)
            if min(self.forces()) >= F_CARRY:
                break
            grip = max(0.0, grip - CLOSE_RATE)
        z = z_hold
        self.roll_hold = float(self.d.qpos[self.env.roll_qpos_adr])   # 夹住后冻结 roll
        # 保持力闭合（grip=0 让伺服持续压紧）：实测只有 1.1 N 才扛得住搬运
        for _ in range(10):
            self.step((cube_xy[0], cube_xy[1], z_hold), grip, 1)
        self.report(f"grip={grip:.4f}")

        # 4) 抬起
        self.phase = "4 抬起"
        z_lift = z + LIFT_DZ
        while z < z_lift:
            z += 0.0015
            self.step((cube_xy[0], cube_xy[1], z), grip, 1)
        self.report(f"抬起 {LIFT_DZ * 1000:.0f} mm")

        # 5~7) 搬运 + 放置 + 释放
        self.transfer_and_place(drop_xy, grip)

        # 8) 回位
        self.return_home()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-x", type=float, default=-0.45, help="方块 x（距基座约 0.77 m）")
    ap.add_argument("-y", type=float, default=0.62, help="方块 y")
    ap.add_argument("--drop", nargs=2, type=float, default=[0.65, -0.45], help="落点 x y")
    ap.add_argument("--speed", type=float, default=1.0, help="播放速度（1=正常，0.5=慢放）")
    ap.add_argument("--no-window", action="store_true", help="不开窗口，只打印")
    args = ap.parse_args()

    env = ArmEnv()
    env.reset()
    env.box_pos = np.array([args.x, args.y, BELT_Z + CUBE_HALF])
    env.data.qpos[env.box_qpos_adr:env.box_qpos_adr + 3] = env.box_pos
    env.data.qpos[env.box_qpos_adr + 3:env.box_qpos_adr + 7] = [1, 0, 0, 0]
    env.data.qvel[env.box_qvel_adr:env.box_qvel_adr + 6] = 0.0
    mujoco.mj_forward(env.model, env.data)

    if args.no_window:
        Show(env).run((args.x, args.y), tuple(args.drop))
        return

    # 左右 UI 面板只能在启动时关闭
    with mujoco.viewer.launch_passive(env.model, env.data,
                                      show_left_ui=False,
                                      show_right_ui=False) as viewer:
        viewer.cam.distance = 2.6
        viewer.cam.elevation = -32
        viewer.cam.azimuth = 60
        Show(env, viewer=viewer, speed=args.speed).run((args.x, args.y), tuple(args.drop))
        print("\n流程结束，关闭窗口退出。")
        while viewer.is_running():
            viewer.sync()
            time.sleep(0.05)


if __name__ == "__main__":
    main()
