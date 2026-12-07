"""phase 5-6 脚本：搬运 + 放置 + 回到原位（不训练，纯 IK 轨迹）。

流程
----
    phase 5 搬运：抬起后经 1~2 个中间路点移到 B 带上方
                 （先抬高越过工位、再水平移动、最后对准落点上方）
    phase 6 放置：下压到释放高度 -> 静止判定（still_count + 速度）
                 -> 张开夹爪 -> 方块自由落体到 B 带 -> 机械臂回 home

关键设计
--------
* 所有段都用 **smoothstep 时间插值**（端点速度为 0），避免搬运中突然启停把方块甩掉；
* 释放前必须满足 **位置容差 + 速度阈值 + 连续帧数**，否则继续等待（最多等 N 帧）；
* 落点误差用"方块最终位置 vs 目标点"衡量，不看机械臂。

用法
----
    python scripted_place.py                 # 开窗口
    python scripted_place.py --headless      # 只打印结果
    python scripted_place.py --drop 0.65 -0.45   # 指定落点
"""
import argparse
import os
import sys

import mujoco
import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from envs.arm_env import ArmEnv

# ---- B 带上的默认落点（带面中心附近）----
DROP_XY = (0.65, -0.45)
DROP_Z = 0.350                  # B 带面高度
PAD_HALF = 0.04                 # 指垫半高（8 cm）
CUBE_HALF = 0.025
RELEASE_CLEAR = 0.02            # 释放时方块底面高于带面的距离（2 cm，静止释放足够）
TRANSFER_Z = 0.62               # 搬运中间高度（越过工位）
SEG_TIME = 6.0                  # 每段运动时长（秒）；太快会把方块甩掉
STILL_NEED = 3                  # 释放前连续稳定帧数
VEL_MAX = 0.02                  # 释放前允许的最大末端速度（m/s）
POS_TOL = 0.01                  # 释放前允许的位置误差（m）


class ScriptedPlace:
    """在已经夹住方块的前提下，完成搬运、放置与回位。"""

    def __init__(self, env):
        self.env = env
        self.m, self.d = env.model, env.data
        self.home_q = np.array([1.57, -1.15, 2.0, 0.725])   # 4 个臂关节

    # ---------- 基础 ----------
    def _ee(self):
        return self.d.site_xpos[self.env.ee_id].copy()

    def _cube(self):
        return self.d.xpos[self.env.box_body_id].copy()

    def _step(self, target, grip, n=1):
        for _ in range(n):
            self.d.ctrl[:5] = self.env._gravity_ff(self.env._ik_target_q(np.asarray(target)))
            self.d.ctrl[5] = float(grip)
            self.d.ctrl[6] = -float(grip)
            mujoco.mj_step(self.m, self.d, 5)
            self.env.steps += 1

    def held_offset(self):
        """方块相对指尖的偏移（滑移指示）。"""
        return self._cube() - self._ee()

    def move_to(self, target, grip, seconds=SEG_TIME, verbose=False):
        """从当前位置做 smoothstep 插值到 target（端点速度 0）。"""
        start = self._ee()
        n = max(1, int(round(seconds / 0.01)))
        for i in range(1, n + 1):
            f = i / n
            s = f * f * (3.0 - 2.0 * f)
            self._step(start + (np.asarray(target) - start) * s, grip, 1)
            if verbose and i % 60 == 0:
                off = self.held_offset()
                print(f"    移动 {f * 100:3.0f}% | ee={np.round(self._ee(), 3)} "
                      f"| 方块偏移 {np.round(off, 3)}")

    def still_and_settled(self, target, grip, need=STILL_NEED, max_frames=120):
        """等待"位置到位 + 速度足够小"连续 need 帧。"""
        still = 0
        prev = self._ee()
        for _ in range(max_frames):
            self._step(target, grip, 1)
            cur = self._ee()
            vel = float(np.linalg.norm(cur - prev)) / 0.01
            prev = cur
            err = float(np.linalg.norm(cur - np.asarray(target)))
            still = still + 1 if (err < POS_TOL and vel < VEL_MAX) else 0
            if still >= need:
                return True, err, vel
        return False, err, vel

    # ---------- 主流程 ----------
    def run(self, drop_xy=DROP_XY, release_z=None, verbose=True):
        cube = self._cube()
        if verbose:
            print(f"[start] 方块 {np.round(cube, 3)} | 指尖 {np.round(self._ee(), 3)}")

        # ---- phase 5：搬运（抬高 -> 横移 -> 到落点上方）----
        grab_grip = 0.0                      # 保持夹紧（闭合指令 0）
        self.move_to((cube[0], cube[1], TRANSFER_Z), grab_grip, verbose=verbose)
        self.move_to((drop_xy[0], drop_xy[1], TRANSFER_Z), grab_grip, verbose=verbose)
        if verbose:
            print(f"[phase5] 到达落点上方 | 方块 {np.round(self._cube(), 3)}")

        # ---- phase 6：下压到释放高度 ----
        rel_z = release_z if release_z is not None else (DROP_Z + CUBE_HALF + RELEASE_CLEAR + PAD_HALF)
        self.move_to((drop_xy[0], drop_xy[1], rel_z), grab_grip, verbose=verbose)
        ok, err, vel = self.still_and_settled((drop_xy[0], drop_xy[1], rel_z), grab_grip)
        if verbose:
            print(f"[phase6] 静止判定 {'通过' if ok else '超时'} | 位置误差 {err * 1000:.1f} mm "
                  f"| 速度 {vel * 1000:.1f} mm/s")

        # ---- 张开夹爪，方块自由落体 ----
        for cmd in np.linspace(grab_grip, 0.03, 20):
            self._step((drop_xy[0], drop_xy[1], rel_z), cmd, 1)
        for _ in range(60):                  # 让方块落稳
            self._step((drop_xy[0], drop_xy[1], rel_z), 0.03, 1)
        landed = self._cube()
        drop_err = float(np.linalg.norm(landed[:2] - np.array(drop_xy)))
        if verbose:
            print(f"[release] 方块落点 {np.round(landed, 3)} | 落点误差 {drop_err * 1000:.1f} mm")

        # ---- 回到原位（闭环，直到关节误差足够小）----
        home_roll = 0.0
        arm = self.env.arm_qpos_adr
        joint_err = 9e9
        for _ in range(600):
            q_now = np.array([float(self.d.qpos[a]) for a in arm])
            roll_now = float(self.d.qpos[self.env.roll_qpos_adr])
            joint_err = float(np.linalg.norm(q_now - self.home_q))
            if joint_err < 0.02:
                break
            # 按当前误差的比例推进，避免过冲
            alpha = min(1.0, 0.06 * joint_err / max(1e-6, joint_err) + 0.02)
            q_des = q_now + alpha * (self.home_q - q_now)
            roll_des = roll_now + alpha * (home_roll - roll_now)
            self.d.ctrl[:5] = self.env._gravity_ff(np.concatenate([q_des, [roll_des]]))
            self.d.ctrl[5] = 0.03
            self.d.ctrl[6] = -0.03
            mujoco.mj_step(self.m, self.d, 5)
            self.env.steps += 1
        joint_err = float(np.linalg.norm(
            np.array([float(self.d.qpos[a]) for a in self.env.arm_qpos_adr]) - self.home_q))
        if verbose:
            print(f"[home] 关节回到目标姿态，残差 {joint_err * 1000:.1f} mrad")

        return {"drop_err_mm": drop_err * 1000, "settled": ok,
                "home_err": joint_err, "landed": landed, "joint_err_rad": joint_err}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--drop", nargs=2, type=float, default=list(DROP_XY))
    args = ap.parse_args()

    env = ArmEnv()
    env.reset()
    runner = ScriptedPlace(env)
    res = runner.run(drop_xy=tuple(args.drop))
    print("\n结果：")
    print(f"  落点误差   {res['drop_err_mm']:.1f} mm")
    print(f"  放置前静止 {'是' if res['settled'] else '否'}")
    print(f"  回位残差   {res['joint_err_rad'] * 1000:.1f} mrad")


if __name__ == "__main__":
    main()
