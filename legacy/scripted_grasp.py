"""脚本化 phase 3 原型：IK 悬停 → 下压 → 闭合 → 抬起（不训练，只验证物理）。

关键点（踩过的坑）
------------------
1. **下压用实测指垫高度闭环**，不是"目标走到哪算哪"——IK 有跟随滞后，
   按目标停机位会高 2 cm，结果是夹住方块上棱边、闭合时被挤得弹起来；
2. 指垫要覆盖方块侧面：指垫底 = 0.355（带面 0.350 + 5 mm），
   对应指尖（ee_site）停在方块中心高度；
3. 下压途中碰方块顶面是正常的，不能当碰撞中止；只有指垫接近带面才停。

流程
----
    HOVER    : 指尖到方块上方 8 cm
    DESCEND  : 按实测指垫底闭环下压到 0.355
    CLOSE    : 夹爪 0.03 -> 0，直到两侧接触力都 >= 0.3 N
    LIFT     : 指尖上升 6 cm
    HOLD     : 保持 1 s，量下滑
    判定     : 抬高 >= 3 cm 且 1 s 内下滑 <= 3 mm

用法
----
    python scripted_grasp.py              # 开窗口
    python scripted_grasp.py --headless   # 只看数字
"""
import argparse
import os
import sys

import mujoco
import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from envs.arm_env import ArmEnv

CUBE_XY = (-0.80, 0.60)
CUBE_Z = 0.375
BELT_Z = 0.350
PAD_HALF_H = 0.04          # 指垫 8 cm 高（half=0.04）
PAD_TARGET_Z = BELT_Z + 0.001      # 指垫底的目标高度
HOVER_DZ = 0.08
LIFT_DZ = 0.06
HOLD_STEPS = 100
DZ_PER_STEP = 0.0015
CLOSE_FORCE = 0.30


class ScriptedGrasp:
    def __init__(self, env):
        self.env = env
        self.m, self.d = env.model, env.data
        self.belt_id = None
        for g in range(self.m.ngeom):
            name = mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_GEOM, g)
            if name and "beltA_surface" in name:
                self.belt_id = g
                break

    # ---------- 测量 ----------
    def cube_z(self):
        return float(self.d.xpos[self.env.box_body_id][2])

    def pad_bottom(self):
        """指垫最低点 z（8 cm 高，中心≈指尖高度，故底部 = 中心 - 0.04）。"""
        zl = float(self.d.geom_xpos[self.env.finger_L_id][2]) - PAD_HALF_H
        zr = float(self.d.geom_xpos[self.env.finger_R_id][2]) - PAD_HALF_H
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

    def belt_hit(self):
        """指垫或手掌碰到带面。"""
        if self.belt_id is None:
            return False
        tp = {self.env.finger_L_id, self.env.finger_R_id, self.env.palm_id}
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            if self.belt_id in (c.geom1, c.geom2) and ({c.geom1, c.geom2} & tp):
                return True
        return False

    # ---------- 驱动 ----------
    def step(self, target, grip_cmd, n=1):
        for _ in range(n):
            self.d.ctrl[:5] = self.env._gravity_ff(self.env._ik_target_q(target))
            self.d.ctrl[5] = float(grip_cmd)
            self.d.ctrl[6] = -float(grip_cmd)
            mujoco.mj_step(self.m, self.d, 5)
            self.env.box_pos = self.d.xpos[self.env.box_body_id].copy()
            self.env.steps += 1

    # ---------- 流程 ----------
    def run(self, verbose=True):
        env = self.env
        base = np.array([CUBE_XY[0], CUBE_XY[1], CUBE_Z])

        # 1) 悬停
        self.step(np.array([base[0], base[1], CUBE_Z + HOVER_DZ]), 0.03, 60)
        if verbose:
            print(f"[hover] 指尖 z={self.d.site_xpos[env.ee_id][2]:.3f} | "
                  f"指垫底 {self.pad_bottom():.3f}")

        # 2) 下压（实测闭环）
        z_cmd = CUBE_Z + HOVER_DZ
        for _ in range(500):
            if self.pad_bottom() <= PAD_TARGET_Z or self.belt_hit():
                break
            z_cmd -= DZ_PER_STEP
            self.step(np.array([base[0], base[1], z_cmd]), 0.03, 1)
        if verbose:
            print(f"[descend] 指垫底 {self.pad_bottom():.3f}（目标 {PAD_TARGET_Z:.3f}）"
                  f" | 触碰带面={self.belt_hit()}")

        # 3) 闭合
        cmd = 0.03
        for _ in range(120):
            fl, fr = self.forces()
            if fl >= CLOSE_FORCE and fr >= CLOSE_FORCE:
                break
            cmd = max(0.0, cmd - 0.0006)
            self.step(np.array([base[0], base[1], z_cmd]), cmd, 1)
        fl, fr = self.forces()
        if verbose:
            print(f"[close] cmd={cmd:.4f} | 力 {fl:.2f}/{fr:.2f} N")

        # 4) 抬起（同样按实测闭环）
        z_lift = z_cmd + LIFT_DZ
        while z_cmd < z_lift:
            z_cmd = min(z_lift, z_cmd + DZ_PER_STEP)
            self.step(np.array([base[0], base[1], z_cmd]), cmd, 1)

        # 5) 保持
        z0 = self.cube_z()
        self.step(np.array([base[0], base[1], z_lift]), cmd, HOLD_STEPS)
        z1 = self.cube_z()

        lifted = z1 - CUBE_Z
        slip = max(0.0, z0 - z1)
        ok = lifted >= 0.03 and slip <= 0.003
        if verbose:
            print(f"[lift] 抬高 {lifted * 1000:.1f} mm | 保持 1 s 下滑 {slip * 1000:.1f} mm")
            print(f"[result] {'✅ 抓起来了' if ok else '❌ 没抓住'}")
        return ok, lifted, slip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--headless", action="store_true")
    args = ap.parse_args()

    env = ArmEnv()
    env.reset()
    env.box_pos = np.array([CUBE_XY[0], CUBE_XY[1], CUBE_Z])
    env.data.qpos[env.box_qpos_adr:env.box_qpos_adr + 3] = env.box_pos
    env.data.qpos[env.box_qpos_adr + 3:env.box_qpos_adr + 7] = [1, 0, 0, 0]
    env.data.qvel[env.box_qvel_adr:env.box_qvel_adr + 6] = 0.0
    mujoco.mj_forward(env.model, env.data)

    runner = ScriptedGrasp(env)
    if args.headless:
        ok, lifted, slip = runner.run()
        print(f"\n结果：{'成功' if ok else '失败'} | 抬高 {lifted*1000:.1f} mm | "
              f"下滑 {slip*1000:.1f} mm")
        return

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.distance = 2.0
        viewer.cam.elevation = -35
        runner.run()
        while viewer.is_running():
            viewer.sync()


if __name__ == "__main__":
    main()
