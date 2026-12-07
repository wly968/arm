"""视觉定位：从 MuJoCo 俯视相机（birdeye）拍一帧，检测方块并给出世界坐标。

用途
----
把"上帝视角的方块真值"换成"相机看到的方块位置"，用来验证视觉链路是否够用。

    loc = VisionLocator(env)
    xy, det = loc.cube_xy()      # 世界坐标 (m)；det 里有像素坐标/面积/σ
    err = np.linalg.norm(xy - 真值)

依赖
----
`vision/` 里的 `ColorDetector` + `calib.npz`（本场景已标定：往返 0.56 mm、定位 0.94 mm）。
"""
import os
import sys

import mujoco
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # arm/
HERE = ROOT   # 兼容旧写法：路径一律相对仓库根
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from vision.detect import ColorDetector

CAM_NAME = "birdeye"
DEFAULT_W, DEFAULT_H = 640, 480


class VisionLocator:
    """用离屏渲染 + 颜色检测给出方块世界坐标。"""

    def __init__(self, env, calib_path=None, width=DEFAULT_W, height=DEFAULT_H):
        """参数
        ----
        env        : ArmEnv（提供 model/data，模型里必须有 `birdeye` 相机）
        calib_path : 标定文件，默认 vision/calib.npz
        width/height : 渲染分辨率，必须与标定时一致（640×480）
        """
        self.env = env
        self.model, self.data = env.model, env.data
        cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, CAM_NAME)
        if cam_id < 0:
            raise RuntimeError(
                f"模型里没有相机 {CAM_NAME!r}；train_scene.xml 需要一行 "
                f'<camera name="birdeye" .../>（vision_scene.xml 里有）')
        self.cam_id = cam_id
        self.width, self.height = int(width), int(height)
        self.renderer = mujoco.Renderer(self.model, self.height, self.width)
        # 面积区间：方块在 640×480 下约 440~560 px；场景里另有一块 ~2100 px 的红色区域要滤掉
        self.detector = ColorDetector(
            calib_path=calib_path or os.path.join(HERE, "vision", "calib.npz"),
            min_area=150, max_area=1200)

    # ---------- 采集 ----------
    def render(self):
        """返回当前仿真状态下的俯视图 (H, W, 3) uint8。"""
        self.renderer.update_scene(self.data, camera=self.cam_id)
        return self.renderer.render()

    def detections(self):
        """返回本帧所有检测（按面积从大到小）。"""
        dets = self.detector.detect(self.render())
        return sorted(dets, key=lambda d: d.area, reverse=True)

    def cube_xy(self, n_frames=1, max_frames=5):
        """返回 (世界 xy, Detection)；没检测到时返回 (None, None)。

        n_frames > 1 时渲染多帧取**中位数**：
            真实相机有用（抗遮挡/反光/运动模糊）；
            仿真里渲染是确定性的，多帧完全一样，等于没测（默认 1 帧）。
        """
        n = int(max(1, min(n_frames, max_frames)))
        samples, last = [], None
        for _ in range(n):
            dets = self.detections()
            if dets:
                samples.append(np.asarray(dets[0].xy, dtype=float))
                last = dets[0]
        if not samples:
            return None, None
        if len(samples) == 1:
            return samples[0], last
        return np.median(np.stack(samples, axis=0), axis=0), last


def _selftest():
    """自检：把方块放到若干已知位置，比较"检测值 vs 真值"。"""
    from envs.arm_env import ArmEnv

    env = ArmEnv()
    env.reset()
    loc = VisionLocator(env)
    print(f"{'真值 (x, y)':<20}{'检测 (x, y)':<22}{'误差':>9}{'面积':>7}")
    errs = []
    for xy in ((-0.70, 0.55), (-0.55, 0.65), (-0.40, 0.60), (-0.30, 0.75), (-0.60, 0.48)):
        env.box_pos = np.array([xy[0], xy[1], 0.375])
        env.data.qpos[env.box_qpos_adr:env.box_qpos_adr + 3] = env.box_pos
        env.data.qpos[env.box_qpos_adr + 3:env.box_qpos_adr + 7] = [1, 0, 0, 0]
        env.data.qvel[env.box_qvel_adr:env.box_qvel_adr + 6] = 0.0
        mujoco.mj_forward(env.model, env.data)
        est, det = loc.cube_xy()
        if est is None:
            print(f"{str(xy):<20}{'未检测到':<22}")
            continue
        err = float(np.linalg.norm(est - np.array(xy))) * 1000
        errs.append(err)
        print(f"{str(tuple(np.round(xy, 3))):<20}{str(tuple(np.round(est, 3))):<22}"
              f"{err:>7.1f}mm{det.area:>7d}")
    if errs:
        print(f"\n定位误差：中位 {np.median(errs):.2f} mm，最大 {max(errs):.2f} mm")


if __name__ == "__main__":
    _selftest()
