"""C：用卡尔曼滤波估计方块速度 + 预测到达时间（`BeltTracker`）。

背景
----
方块在带上是匀速运动，CV 模型（状态 [x, y, vx, vy]）完全匹配。
两个用途：
    1. **估速**：实测模型里方块稳态速度与设定有偏差，用估计值而不是名义值；
    2. **预测到达时间**：`t = (x_pick − x) / vx`，用于提前把手臂摆到拦截点。

复用 `vision/tracker.py` 的 `KalmanTrack`（einsum 实现的 4 状态 KF，规避本机 BLAS 崩溃）。

用法
----
    trk = BeltTracker()
    trk.update(measured_xy, t)          # 每帧（可用视觉或真值）
    xy = trk.predict(t + 0.05)          # 遮挡时纯预测
    t_arr = trk.arrive_time(x_pick, t)  # 何时进入抓取区
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from vision.tracker import KalmanTrack, MultiTracker


class BeltTracker:
    """单目标：带面方块的匀速跟踪 + 到达时间预测。"""

    def __init__(self, sigma_mm=2.0, q_mm=5.0, gate_mm=25.0):
        """参数
        ----
        sigma_mm : 测量噪声（视觉定位误差，实测 ~1.1 mm，取 2 保守）
        q_mm     : 过程噪声（加速度不确定度 mm/s²；带速很稳可给小）
        gate_mm  : 新息门限，超过就重初始化（遮挡后重现/被夹爪推动）
        """
        self.sigma_mm = float(sigma_mm)
        self.q_mm = float(q_mm)
        self.gate = float(gate_mm) / 1000.0
        self.track = None
        self.t = None

    # ---------- 更新 ----------
    def update(self, xy, t):
        """喂一帧测量（世界坐标 m）。返回是否被接受。"""
        xy = np.asarray(xy, dtype=float)[:2]
        t = float(t)
        if self.track is None:
            self.track = KalmanTrack(xy, t, sigma_mm=self.sigma_mm, q_mm=self.q_mm)
            self.t = t
            return True

        self.track.predict(t)
        innov = float(np.linalg.norm(xy - self.track.pos))
        if innov > self.gate:
            # 跳太远：重初始化（遮挡后重现、或被夹爪推走）
            self.track = KalmanTrack(xy, t, sigma_mm=self.sigma_mm, q_mm=self.q_mm)
            self.t = t
            return False

        self.track.update(xy, self.sigma_mm)
        self.t = t
        return True

    # ---------- 查询 ----------
    def ready(self):
        return self.track is not None

    def pos(self):
        return None if self.track is None else np.asarray(self.track.pos, dtype=float)

    def vel(self):
        return None if self.track is None else np.asarray(self.track.vel, dtype=float)

    def predict(self, t):
        """预测 t 时刻的位置（遮挡时用）。"""
        if self.track is None:
            return None
        dt = float(t) - float(self.t)
        return np.asarray(self.track.predicted_pos(dt), dtype=float)

    def arrive_time(self, x_target, t=None, min_vx=1e-3):
        """预测到达 x_target 的时间（秒，从现在算）。

        vx 太小（<1 mm/s）或方向不对时返回 None。
        """
        if self.track is None:
            return None
        v = self.vel()
        if v is None or abs(v[0]) < min_vx:
            return None
        t0 = self.t if t is None else float(t)
        x = float(self.predict(t0)[0])
        dt = (float(x_target) - x) / float(v[0])
        return dt if dt > 0 else None
