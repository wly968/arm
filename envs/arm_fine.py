"""phase 2 精调环境：IK 基线 + 策略残差。

为什么需要单独的精调环境
------------------------
粗定位（phase 1）只要到"方块上方 15 cm、误差几厘米"即可；
但抓取要毫米级，靠关节空间策略很难压下去。所以 phase 2 改成：

    ctrl = q_IK + τ_bias/kp + action * ik_scale

其中 IK 保证"目标位姿一算就准"（实测静差 0.33 mm），策略只学残差。

为什么还要给 IK 加偏差
----------------------
如果物理与 IK 模型完全一致，IK 开环就有 0.33 mm，策略学不到东西。
真实系统里总有模型误差（连杆长度、零位、弹性）。所以本环境故意让
**IK 用的连杆长度**与**物理连杆长度**相差 bias（默认 ±0.6%，可随机），
IK 开环就会偏几毫米，策略必须学会用残差抵消——这正是精调要练的能力。

观测与动作
----------
沿用父类的 23 维观测与 6 维动作（第 6 维是夹爪开合），模型可互换。
"""
import numpy as np

from .arm_env import ArmEnv


class ArmFineEnv(ArmEnv):
    """从"悬停位 + 小扰动"起步，只训练 phase 2 的残差控制。"""

    def __init__(self, bias=0.008, bias_random=True, seed=None):
        """参数
        ----
        bias : IK 模型偏差比例（默认 0.8%，工业可达范围 0.1%~1%）。
               0.8% -> IK 开环误差约 6 mm，策略需压到 4 mm 以内。
        bias_random : True 时每回合在 [-bias, +bias] 内随机，训练更稳
        """
        super().__init__()
        self.ik_bias = float(bias)
        self.bias_random = bool(bias_random)
        self.ik_scale = self._residual_scale_for(self.ik_bias)

        # 精调判据：比粗定位严格得多
        self.dist_threshold = 0.004      # 4 mm（IK 开环约 8 mm，必须靠残差补）
        self.angle1_threshold = 0.995
        self.angle2_threshold = 0.990
        self.max_steps = 250   # 扰动后 IK + 重力前馈需要约 2~3 s 收敛
        self.ik_scale = 0.02             # 每单位残差 ≈ 3.4 mm（工具长 0.17 m）

        # 日志用
        self.err_mm = float("nan")

    # ---------- 内部 ----------
    def _hover_target(self):
        """phase 2 的目标：方块中心上方 15 cm。"""
        return np.array([self.box_pos[0], self.box_pos[1], self.box_pos[2] + 0.15])

    def _set_fine_stage(self, bias, dist, angle1, angle2, still, decay=1):
        """精调课程用：一次性设置本档的 IK 偏差、四条判据与 dwell 衰减方式。

        decay=1 表示"每次不满足 -1"，适合较大的 still 门槛；
        decay=999 表示"一失误清零"，只适合 still <= 5 的宽松要求。
        """
        self.ik_bias = float(bias)
        self.dist_threshold = float(dist)
        self.angle1_threshold = float(angle1)
        self.angle2_threshold = float(angle2)
        self.still_threshold = int(still)
        self.still_decay = int(decay)
        # 残差权限随 bias 放大（继承自 ArmEnv 的规则）
        self.ik_scale = self._residual_scale_for(bias)

    def reset(self, seed=None, option=None):
        obs, info = super().reset(seed=seed, option=option)
        self._apply_bias()

        # 直接把手臂摆到 IK 悬停位 + 小扰动（省掉 phase 1 的爬升）
        q = self._ik_target_q(self._hover_target())
        arm = self.arm_qpos_adr
        self.data.qpos[arm] = q[:4]
        self.data.qpos[int(arm[0]) + 4] = q[4]
        self.data.qpos[int(arm[0]) + 5] = 0.03      # 夹爪全开
        self.data.qpos[int(arm[0]) + 6] = -0.03
        self.data.qvel[:] = 0.0
        # 扰动：模拟"粗定位停在附近"，幅度约 1 cm
        self.data.qpos[arm] += self.np_random.uniform(-0.03, 0.03, size=4)
        self.data.qpos[int(arm[0]) + 4] += self.np_random.uniform(-0.1, 0.1)
        import mujoco
        mujoco.mj_forward(self.model, self.data)

        self.phase = 2
        self.steps = 0
        self.still_count = 0
        self.prev_action = np.zeros(6, dtype=np.float64)
        self.err_mm = float(np.linalg.norm(
            self.data.site_xpos[self.ee_id] - self._hover_target())) * 1000.0
        return self._get_obs(), {"err_mm": self.err_mm, "phase": 2}

    def step(self, action):
        """与父类相同，但奖励改成毫米级的精调奖励。

        父类 phase 2 的奖励以米为单位（-dist*2），8 mm 与 1 mm 的差异只有
        -0.014，几乎无法学习；这里直接用毫米，并给"夹爪张开"单独加权。
        """
        obs, reward, terminated, truncated, info = super().step(action)
        self.err_mm = float(np.linalg.norm(
            self.data.site_xpos[self.ee_id] - self._hover_target())) * 1000.0
        info["err_mm"] = self.err_mm

        if not terminated:
            open_value = float(self.data.qpos[self.finger_qpos_adr])
            action_change = float(np.sum(np.square(
                np.asarray(action, dtype=np.float64) - self.prev_action)))
            reward = (-0.3 * self.err_mm                          # 毫米级误差
                      - 200.0 * max(0.0, 0.029 - open_value)      # 夹爪必须张开
                      - 0.3 * action_change)                      # 动作平滑
        else:
            reward += 20.0
        return obs, reward, terminated, truncated, info
