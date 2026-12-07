import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np
import os
from stable_baselines3.common.callbacks import BaseCallback


class ArmEnv(gym.Env):
    def __init__(self):
        super().__init__()
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        xml_path = os.path.join(base_dir, "assets", "models", "train_scene.xml")

        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)

        self._action_dim = 7 if getattr(self, "lead_mode", "none") == "learned" else 6
        self.action_space = spaces.Box(low=-1.0, high=1.0,
                                       shape=(self._action_dim,), dtype=np.float32)
        self.ctrl_scale = np.array([3.0, 3.0, 3.0, 3.0, 3.14, 0.03, -0.03], dtype=np.float64)
        self.residual_scale = 0.05
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(23,), dtype=np.float32
        )

        self.dist_threshold = 0.05      # 现在是 dxy 阈值
        self.dz_tol = 0.010             # 高度差容差（±1 cm）
        self.contact_cube = 0           # 与方块的接触点数
        self.contact_belt = False       # 指垫/手掌是否碰带面
        self.speed_scale = 0.0          # 带速倍率（0 = 静止；1 = BELTS 默认速度）
        self.belt_mps = 0.0             # 实际带速（m/s）
        self.belt_dir = np.array([1.0, 0.0])
        self.lead_mode = "none"          # none / analytic / learned
        self.lead_max = 0.06            # lead 上限（米）
        self.lead_tau = 0.30            # analytic 模式的延迟补偿（秒）
        self.lead_now = 0.0             # 本步生效的 lead（米）
        self.lead_prev = 0.0            # 上一步的 lead（进观测）
        self.obs_extra = False          # 观测是否追加 [带速, lead_prev]
        self.belt_train = None          # 带面训练配置（dict）
        self.angle1_threshold = 0.9
        self.angle2_threshold = 0.8
        self.half_open_max = 0.045
        self.minfoce = 0.2
        self.left_force = 0.0
        self.right_force = 0.0

        self.steps = 0
        self.max_steps = 150
        self.phase = 1
        # dwell：连续多少帧同时满足四条判据才算成功（磁吸项目里的 still_count）
        self.still_threshold = 0
        self.still_decay = 1        # 每次不满足 -1（软衰减）；999 = 一失误就清零

        # ---- IK 精调相关 ----
        # 臂的几何参数（与 assets/models/train_scene.xml 一致，见 README）
        self.L1 = 0.70            # 上臂长（shoulder -> elbow）
        self.L2 = 0.55            # 前臂长（elbow -> wrist）
        self.TOOL = 0.17          # 腕 -> 指尖（gripper 0.10 + finger 0.07）
        self.SHOULDER_Z = 0.52    # 肩关节在世界系的高度
        self.kp = np.array([160.0, 300.0, 220.0, 90.0, 50.0])  # 执行器增益
        # phase 1/2 都用 IK + 重力前馈 + 残差（与磁吸项目一致）
        self.use_ik = True
        self.ik_scale = 0.03      # 残差每单位动作对应的关节角（rad）
        self.use_gravity_ff = True  # 是否叠加重力前馈（消静差）
        self.L1_true = self.L1    # 物理真实连杆长（IK 可能被 bias 污染）
        self.L2_true = self.L2
        self.ik_bias = 0.0        # IK 模型偏差比例（0 = IK 与物理一致）
        self.bias_min_frac = 0.5   # 难侧采样时的最小幅度（占 ik_bias 的比例）
        self.bias_hard_frac = 0.5  # 有多少比例的回合走难侧采样（0.5 = 一半难侧、一半全范围）
        self.bias_random = True   # True 时每回合在 [-bias, +bias] 随机
        self.still_count = 0

        self.arm_joints = [
            self.model.joint(n).id
            for n in ("joint_yaw", "joint_shoulder", "joint_elbow", "joint_wrist")
        ]
        self.arm_qpos_adr = self.model.jnt_qposadr[self.arm_joints]
        self.arm_dof_adr = self.model.jnt_dofadr[self.arm_joints]
        self.roll_joint_id = self.model.joint("joint_tool_roll").id
        self.roll_dof_adr = self.model.jnt_dofadr[self.roll_joint_id]
        self.roll_qpos_adr = self.model.jnt_qposadr[self.roll_joint_id]

        self.box_pos = np.zeros(3)
        self.box_body_id = self.model.body("cube_0").id
        self.box_geom_id = self.model.geom("cube_0_geom").id
        self.box_qpos_adr = self.model.jnt_qposadr[self.model.joint("cube_0_joint").id]
        self.box_qvel_adr = self.model.jnt_dofadr[self.model.joint("cube_0_joint").id]

        self.prev_action = np.zeros(self._action_dim, dtype=np.float64)

        self.ee_id = self.model.site("ee_site").id
        self.palm_id = self.model.geom("palm").id
        self.gripper_body_id = self.model.body("gripper").id
        self.finger_joint_id = self.model.joint("joint_finger_L").id
        self.finger_qpos_adr = self.model.jnt_qposadr[self.finger_joint_id]
        self.finger_L_id = self.model.geom("finger_L_geom").id
        self.finger_R_id = self.model.geom("finger_R_geom").id


    def reset(self, seed=None, option=None):
        super().reset(seed=seed)

        key_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "home")
        mujoco.mj_resetDataKeyframe(self.model, self.data, key_id)

        if self.belt_train is not None:
            cfg = self.belt_train
            v = float(self.np_random.uniform(cfg["v_min"], cfg["v_max"]))
            self.belt_mps = v
            self.speed_scale = v / self.BELT_NOMINAL
            box_x = cfg["x_start"]
            box_y = float(self.np_random.uniform(*cfg["y_range"]))
        elif getattr(self, "belt_mps", 0.0) > 0.0:
            box_x, box_y = self.belt_spawn
        else:
            box_x = self.np_random.uniform(-0.5 + 0.025, 0.25 - 0.025)
            box_y = self.np_random.uniform(0.45 + 0.025, 0.85 - 0.025)
        self.box_pos = np.array([box_x, box_y, 0.35 + 0.025])
        self.data.qpos[self.box_qpos_adr:self.box_qpos_adr + 3] = self.box_pos
        self.data.qpos[self.box_qpos_adr + 3:self.box_qpos_adr + 7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qvel[self.box_qvel_adr:self.box_qvel_adr + 6] = 0.0
        mujoco.mj_forward(self.model, self.data)

        self._apply_bias()        # 先决定本回合的 IK 偏差，再摆姿态
        self.steps = 0
        self.phase = 1
        self.still_count = 0
        self.prev_action = np.zeros(self._action_dim, dtype=np.float64)

        if False:  # phase 3/4 的初始位姿逻辑已删除，保留结构便于将来重写
            bx, by, bz = self.box_pos
            yaw = float(np.arctan2(by, bx))
            r = float(np.hypot(bx, by))
            wrist_z = bz + 0.15 + 0.17
            dz = wrist_z - 0.52
            c2 = (r * r + dz * dz - 0.70 * 0.70 - 0.55 * 0.55) / (2.0 * 0.70 * 0.55)
            c2 = max(-1.0, min(1.0, float(c2)))
            p2 = -np.arccos(c2)
            p1 = np.arctan2(dz, r) - np.arctan2(0.55 * np.sin(p2), 0.70 + 0.55 * np.cos(p2))
            t1, t2 = -p1, -p2
            t3 = np.pi / 2 - (t1 + t2)
            rot = self.data.geom_xmat[self.box_geom_id].reshape(3, 3)
            edge = float(np.arctan2(rot[1, 0], rot[0, 0]))
            q_roll = edge - yaw - np.pi / 2
            q_roll = (q_roll + np.pi) % (2 * np.pi) - np.pi
            self.data.qpos[self.arm_qpos_adr] = [yaw, t1, t2, t3]
            self.data.qpos[self.arm_qpos_adr[0] + 4] = q_roll
            self.data.qpos[self.arm_qpos_adr[0] + 5] = 0.045
            self.data.qpos[self.arm_qpos_adr[0] + 6] = -0.045
            self.data.qvel[:] = 0.0
            mujoco.mj_forward(self.model, self.data)

        return self._get_obs(), {}

    # ---------------- IK 精调 ----------------
    def _gripper_yaw(self):
        """夹爪 y 轴（两指开合方向）在世界系的方位角（弧度）。"""
        R = self.data.xmat[self.gripper_body_id].reshape(3, 3)
        a = R[:2, 1]
        n = float(np.linalg.norm(a))
        if n < 1e-6:
            return 0.0
        return float(np.arctan2(a[1], a[0]))

    def _box_edge_angle(self):
        """方块一条水平棱边在世界系里的方位角（弧度）。"""
        rot = self.data.geom_xmat[self.box_geom_id].reshape(3, 3)
        return float(np.arctan2(rot[1, 0], rot[0, 0]))

    BELT_NOMINAL = 0.15      # BELTS 里 A 带的名义速度（m/s）

    def set_belt_speed(self, mps):
        """设置传送带速度，单位 **m/s**（0 = 静止）。"""
        self.speed_scale = float(mps) / self.BELT_NOMINAL

    def _belt(self):
        """带面驱动。带速为 0 时**完全不做任何事**（与原版一致，排除训练变量）。"""
        from .belts import BELTS, apply_conveyors
        if abs(self.speed_scale) < 1e-9:
            return []
        belts = [dict(b, speed=b["speed"] * self.speed_scale) for b in BELTS]
        return apply_conveyors(self.model, self.data, belts=belts,
                               mode=getattr(self, "belt_mode", "servo"),
                               t=self.data.time)

    def _apply_bias(self):
        """按 ik_bias 给 IK 用的连杆长引入偏差（物理不变，只有 IK 算错）。"""
        b = float(self.ik_bias)
        if b <= 0.0:
            self.L1, self.L2 = self.L1_true, self.L2_true
            return
        if self.bias_random:
            # 只在 [bias_min_frac*b, b] 内取幅度、符号随机：
            # 避免大量"零残差就能过"的简单样本把策略养成"不动"（实测 +1% 一侧永远学不会）
            hard = self.np_random.random() < float(getattr(self, "bias_hard_frac", 0.7))
            lo = b * float(getattr(self, "bias_min_frac", 0.5)) if hard else 0.0
            s1 = 1.0 if self.np_random.random() < 0.5 else -1.0
            s2 = 1.0 if self.np_random.random() < 0.5 else -1.0
            b1 = self.np_random.uniform(lo, b) * s1
            b2 = self.np_random.uniform(lo, b) * s2
        else:
            b1 = b2 = b
        self.L1 = self.L1_true * (1.0 + b1)
        self.L2 = self.L2_true * (1.0 + b2)

    def _residual_scale_for(self, bias):
        """残差尺度：ik_scale = clamp(3*bias, 0.02, 0.04)。

        实测 ik_scale=0.02 时动作 +1 约扳动 11 mm，
        bias=1% 的误差约 7 mm，3 倍余量足够。
        """
        return float(min(0.07, max(0.02, 6.0 * float(bias))))   # 3x -> 6x：让 +1% 的补偿落在动作中段而不是边缘

    def _ik_target_q(self, target_pos, roll_align=True):
        """解析 IK：求 [yaw, shoulder, elbow, wrist, tool_roll] 使指尖到达 target_pos。

        参数
        ----
        target_pos : 指尖（ee_site）的目标世界坐标
        roll_align : True 时把 tool_roll 对齐到方块棱边（两指与棱边平行）

        返回
        ----
        np.ndarray(5) —— 关节角目标（弧度），可直接写 ctrl[:5]

        原理
        ----
        1. 底座 yaw = atan2(y, x)；
        2. 在 r-z 平面解两连杆 IK（上臂 L1、前臂 L2），手腕补偿使工具竖直朝下；
        3. tool_roll 让指垫与棱边平行：roll = 棱边角 - yaw - π/2。
        """
        x, y, z = (float(v) for v in target_pos)
        r = float(np.hypot(x, y))
        yaw = float(np.arctan2(y, x))

        # 指尖 -> 手腕：工具竖直向下，长度 TOOL
        wrist_z = z + self.TOOL
        dz = wrist_z - self.SHOULDER_Z

        c2 = (r * r + dz * dz - self.L1 ** 2 - self.L2 ** 2) / (2.0 * self.L1 * self.L2)
        c2 = max(-1.0, min(1.0, c2))
        p2 = -float(np.arccos(c2))
        p1 = np.arctan2(dz, r) - np.arctan2(self.L2 * np.sin(p2),
                                            self.L1 + self.L2 * np.cos(p2))
        t1, t2 = -float(p1), -float(p2)
        t3 = np.pi / 2 - (t1 + t2)          # 让工具轴竖直

        if roll_align:
            # 实测 dφ/droll = -1，所以从当前 φ 出发直接修正到棱边方向
            roll_cur = float(self.data.qpos[self.roll_qpos_adr])
            delta = self._gripper_yaw() - self._box_edge_angle()
            delta = (delta + np.pi) % (2 * np.pi) - np.pi
            q_roll = roll_cur + delta
        else:
            q_roll = 0.0
        q_roll = (q_roll + np.pi) % (2 * np.pi) - np.pi
        return np.array([yaw, t1, t2, t3, q_roll])

    def _gravity_ff(self, q_ref):
        """重力前馈：把 qfrc_bias/kp 加到关节目标上，消掉重力造成的静差。

        注意：qfrc_bias 取的是**当前**状态的偏置力，是近似值；
        迭代几步后误差会收敛到亚毫米（磁吸方案实测 41 mm -> 0.06 mm）。
        """
        if not self.use_gravity_ff:
            return np.asarray(q_ref, dtype=np.float64)
        q = np.asarray(q_ref, dtype=np.float64).copy()
        for i in range(5):
            dof = int(self.arm_dof_adr[i]) if i < 4 else int(self.roll_dof_adr)
            q[i] += float(self.data.qfrc_bias[dof]) / self.kp[i]
        return q

    def ik_residual_ctrl(self, action, target_pos):
        """phase 2 的控制律：IK 基线 + 重力前馈 + 策略残差。"""
        q_ik = self._ik_target_q(target_pos)
        q_ref = self._gravity_ff(q_ik)
        return q_ref + np.asarray(action[:5], dtype=np.float64) * self.ik_scale

    def _resolve_lead(self, action):
        """按 lead_mode 计算本步 lead（米），并记录上一步的值。"""
        self.lead_prev = float(self.lead_now)
        if self.lead_mode == "analytic":
            self.lead_now = float(self.lead_tau * self.belt_mps)
        elif self.lead_mode == "learned" and len(action) > 6:
            self.lead_now = float(np.clip(float(action[6]), -1.0, 1.0) * self.lead_max)
        else:
            self.lead_now = 0.0

    def enable_belt_train(self, v_min=0.05, v_max=0.15, x_start=None,
                          y_range=(0.50, 0.75), pick_x=-0.45, window=0.10,
                          lead_nominal=0.30, learn_lead=False):
        if learn_lead:
            self.set_lead_mode("learned", lead_max=0.06)
        """训练用：每次 reset 随机带速，方块从带子左端出发。"""
        if x_start is None:
            x_start = float(pick_x) - 0.25
        # 回合长度：以最慢带速走完 0.25 m 再加 2 s 余量
        self.max_steps = int(round((0.25 / max(v_min, 1e-3) + 2.0) / 0.01))
        self.belt_train = dict(v_min=float(v_min), v_max=float(v_max),
                              x_start=float(x_start), y_range=tuple(y_range),
                              pick_x=float(pick_x), window=float(window),
                              lead_nominal=float(lead_nominal),
                              learn_lead=bool(learn_lead))
        self.obs_extra = True
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(25,), dtype=np.float32)

    def set_stage(self, idx):
        """课程升档：更新带面训练的速度区间（供 callback 调用）。"""
        STAGES = ((0.03, 0.05), (0.05, 0.08), (0.08, 0.12), (0.12, 0.16))
        lo, hi = STAGES[max(0, min(idx, len(STAGES) - 1))]
        if self.belt_train is not None:
            self.belt_train["v_min"] = lo
            self.belt_train["v_max"] = hi
            self.max_steps = int(round((0.25 / max(lo, 1e-3) + 2.0) / 0.01))

    def enable_belt(self, speed_mps=0.10, x_start=-0.55, y=0.62, direction=(1.0, 0.0)):
        """打开带面输送：方块从 x_start 开始，由带面带着走。"""
        self.belt_mps = float(speed_mps)
        self.belt_dir = np.asarray(direction, dtype=float)
        self.belt_dir /= max(1e-9, float(np.linalg.norm(self.belt_dir)))
        self.set_belt_speed(speed_mps)
        self.belt_spawn = (float(x_start), float(y))

    def set_lead_mode(self, mode, lead_max=None, lead_tau=None):
        self.lead_mode = str(mode)
        if lead_max is not None:
            self.lead_max = float(lead_max)
        if lead_tau is not None:
            self.lead_tau = float(lead_tau)
        self._action_dim = 7 if self.lead_mode == "learned" else 6
        self.action_space = spaces.Box(low=-1.0, high=1.0,
                                       shape=(self._action_dim,), dtype=np.float32)

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self._resolve_lead(action)

        # 6 维动作：[yaw, shoulder, elbow, wrist, tool_roll, 夹爪开合]
        # ctrl 7 维：前 5 个是关节目标，最后两维是左右指的镜像指令
        if self.use_ik:
            # IK 基线 + 重力前馈 + 策略残差（phase 1/2 同一套语义）
            target = np.array([self.box_pos[0] + self.lead_now * self.belt_dir[0],
                          self.box_pos[1] + self.lead_now * self.belt_dir[1],
                          self.box_pos[2] + 0.15])
            self.data.ctrl[:5] = self.ik_residual_ctrl(action, target)
        else:
            # 传统关节空间控制（留作对照/兼容旧模型）
            self.data.ctrl[:5] = action[:5] * self.ctrl_scale[:5]
        gripper_cmd = (action[5] + 1.0) / 2.0 * 0.045
        self.data.ctrl[5] = gripper_cmd
        self.data.ctrl[6] = -gripper_cmd

        for _ in range(5):
            self._belt()
            mujoco.mj_step(self.model, self.data)

        self.steps += 1

        if np.isnan(self.data.qacc).any():
            return self._get_obs(), -10.0, True, False, {"nan": True, "final_phase": self.phase}

        info = {"final_phase": self.phase}
        truncated = self.steps >= self.max_steps
        if self.belt_train is not None:
            cube_x = float(self.data.qpos[self.box_qpos_adr])
            if cube_x > 0.20:
                truncated = True
        self.box_pos = self.data.xpos[self.box_body_id].copy()

        reward = 0.0
        ee_pos = self.data.site_xpos[self.ee_id].copy()
        lead_m = 0.0
        if self.belt_train is not None:
            if self.belt_train.get("learn_lead", False):
                lead_m = float(self.lead_now)
            else:
                lead_m = float(self.belt_train.get("lead_nominal", 0.0)) * self.belt_mps
        # 判据一律相对方块真实位置
        judge_pos = np.array([self.box_pos[0], self.box_pos[1], self.box_pos[2] + 0.15])
        # 控制目标可以带前馈 lead
        target_pos = np.array([judge_pos[0] + lead_m, judge_pos[1], judge_pos[2]])
        if self.phase in (3, 4):
            target_pos = np.array([self.box_pos[0], self.box_pos[1], self.box_pos[2] + 0.03])
        rel = ee_pos - judge_pos
        dist = float(np.linalg.norm(rel))          # 旧判据（3D），保留对照
        dxy = float(np.linalg.norm(rel[:2]))       # 横向偏差
        dz = float(rel[2])                          # 高度偏差

        # 碰撞检测：与方块、与带面
        self.contact_cube = 0
        self.contact_belt = False
        _belt = getattr(self, "_belt_geom_id", None)
        if _belt is None:
            for g in range(self.model.ngeom):
                name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, g)
                if name and "beltA_surface" in name:
                    self._belt_geom_id = _belt = g
                    break
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            pair = {c.geom1, c.geom2}
            if self.box_geom_id in pair and (pair & {self.finger_L_id,
                                                    self.finger_R_id,
                                                    self.palm_id}):
                self.contact_cube += 1
            if _belt is not None and _belt in pair:
                if pair & {self.finger_L_id, self.finger_R_id, self.palm_id}:
                    self.contact_belt = True

        # 诊断字段在 dxy/dz/接触都算完之后再补进 info
        info.update({"dxy_mm": dxy * 1000.0, "dz_mm": dz * 1000.0,
                     "dist_mm": dist * 1000.0,
                     "contact_cube": self.contact_cube,
                     "contact_belt": self.contact_belt})
        dist2 = float(np.linalg.norm(ee_pos[:2] - target_pos[:2]))

        rot_mat = self.data.geom_xmat[self.box_geom_id].reshape(3, 3)
        box_edge_dir = rot_mat[:2, 0].copy()
        # 两指开合方向 = 夹爪 body 的 y 轴（geom 自带旋转，不能用 geom 矩阵）
        palm_mat = self.data.xmat[self.gripper_body_id].reshape(3, 3)
        gripper_y_axis = palm_mat[:2, 1].copy()
        n = float(np.linalg.norm(gripper_y_axis))
        a = gripper_y_axis / n if n > 1e-6 else np.array([1.0, 0.0])
        b = box_edge_dir / np.linalg.norm(box_edge_dir)
        angle2 = abs(float(np.dot(a, b)))
        angle_error2 = 1.0 - angle2

        joint_3_pos = self.data.xanchor[self.arm_joints[3]].copy()
        forward = ee_pos - joint_3_pos
        forward = forward / np.linalg.norm(forward)
        angle1 = float(np.dot(forward, np.array([0, 0, -1])))
        angle_error1 = 1.0 - angle1

        gripper_open_value = float(self.data.qpos[self.finger_qpos_adr])
        a_cmp = action[:self.prev_action.size]
        action_change = float(np.sum(np.square(a_cmp - self.prev_action)))
        self.prev_action = action[:self.prev_action.size].copy()

        left_touched = False
        right_touched = False
        left_force = 0.0
        right_force = 0.0
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            if (contact.geom1 == self.finger_L_id and contact.geom2 == self.box_geom_id) or \
               (contact.geom1 == self.box_geom_id and contact.geom2 == self.finger_L_id):
                left_touched = True
                force = np.zeros(6)
                mujoco.mj_contactForce(self.model, self.data, i, force)
                left_force = abs(force[0])
            if (contact.geom1 == self.finger_R_id and contact.geom2 == self.box_geom_id) or \
               (contact.geom1 == self.box_geom_id and contact.geom2 == self.finger_R_id):
                right_touched = True
                force = np.zeros(6)
                mujoco.mj_contactForce(self.model, self.data, i, force)
                right_force = abs(force[0])
        self.left_force = left_force
        self.right_force = right_force
        half_open = 0.02 + gripper_open_value

        if self.phase == 1:
            reward -= dist * 2
            reward -= (angle_error1 ** 2) * 5.0
            if angle1 > 0.98:
                reward += 0.1
            reward += gripper_open_value
            reward -= action_change * 0.5
            if (dist < self.dist_threshold and angle1 > self.angle1_threshold):
                reward += 60
                self.phase = 2
                info["final_phase"] = 2
                return self._get_obs(), reward, False, False, info

        elif self.phase == 2:
            # 四条判据同时满足才算一帧"合格"，再要求连续 still_threshold 帧
            _all_ok = (dxy < self.dist_threshold
                       and abs(dz) < self.dz_tol
                       and angle1 > self.angle1_threshold
                       and angle2 > self.angle2_threshold
                       and gripper_open_value > 0.029
                       and self.contact_cube == 0)
            if _all_ok:
                self.still_count += 1
            elif self.still_decay >= 999:
                self.still_count = 0
            else:
                self.still_count = max(0, self.still_count - 1)
            info["still_count"] = self.still_count

            reward -= action_change * 0.5
            reward -= dist * 2
            reward -= (angle_error1 ** 2) * 5.0
            reward -= (angle_error2 ** 2) * 5.0
            # 夹爪张开：比例项 + 达标一次性奖励（拉开 0.03 才算完全张开）
            reward -= (0.03 - gripper_open_value) * 5
            reward += 1.0 * min(1.0, gripper_open_value / 0.029)
            if gripper_open_value >= 0.029:
                reward += 0.5
            reward -= 0.5

            # 带面训练：只在抓取窗口内判定成功，防止"待在原地等方块路过"
            if self.belt_train is not None:
                cube_x = float(self.data.qpos[self.box_qpos_adr])
                if abs(cube_x - self.belt_train["pick_x"]) > self.belt_train["window"]:
                    _all_ok = False

            if _all_ok and self.still_count >= self.still_threshold:
                reward += 60
                # 3 = 已完成 phase 2（区别于 2 = 停在 phase 2 未成功）
                info["final_phase"] = 3
                info["still"] = int(self.still_count)
                info["success"] = True
                # phase 2 是当前项目的终点：姿态对准 + 夹爪全开
                return self._get_obs(), reward, True, truncated, info

        return self._get_obs(), reward, False, truncated, info


    def _get_obs(self):
        qpos = self.data.qpos[self.arm_qpos_adr].copy()[:]
        qval = self.data.qvel[self.arm_dof_adr].copy()[:]
        ee_pos = self.data.site_xpos[self.ee_id].copy()
        target_pos = np.array([self.box_pos[0], self.box_pos[1], self.box_pos[2] + 0.15])
        rel_pos = target_pos - ee_pos

        rot_mat = self.data.geom_xmat[self.box_geom_id].reshape(3, 3)
        box_edge_dir = rot_mat[:2, 0].copy()

        palm_mat = self.data.xmat[self.gripper_body_id].reshape(3, 3)
        gripper_y_axis = palm_mat[:2, 1].copy()
        gripper_open_value = np.array([float(self.data.qpos[self.finger_qpos_adr])])
        phase = np.array([float(self.phase)])

        extra = np.array([self.belt_mps, self.lead_prev]) \
            if (self.obs_extra or self.lead_mode != "none") else np.zeros(0)
        return np.concatenate(
            [qpos, qval, ee_pos, target_pos, rel_pos, box_edge_dir,
             gripper_y_axis, gripper_open_value, phase, extra]
        ).astype(np.float32)

    def _set_ik(self, on):
        """开启/关闭 IK 残差控制（phase 1/2 同时生效）。"""
        self.use_ik = bool(on)

    def _set_ik_bias(self, bias, random=True):
        """设置 IK 模型偏差比例，并按偏差自动选残差尺度。"""
        self.ik_bias = float(bias)
        self.bias_random = bool(random)
        self.ik_scale = self._residual_scale_for(self.ik_bias)

    def _set_ik_scale(self, scale):
        """设置残差尺度（rad / 单位动作）。"""
        self.ik_scale = float(scale)

    def _set_gravity_ff(self, on):
        self.use_gravity_ff = bool(on)

    def _diag(self):
        """返回诊断字典（课程/日志用）：位置、姿态、接触、稳定帧。"""
        ee = self.data.site_xpos[self.ee_id]
        tgt = np.array([self.box_pos[0], self.box_pos[1], self.box_pos[2] + 0.15])
        rel = ee - tgt
        return {"phase": int(self.phase),
                "dxy_mm": float(np.linalg.norm(rel[:2])) * 1000.0,
                "dz_mm": float(rel[2]) * 1000.0,
                "dist_mm": float(np.linalg.norm(rel)) * 1000.0,
                "contact_cube": int(self.contact_cube),
                "contact_belt": bool(self.contact_belt),
                "still": int(self.still_count),
                "still_need": int(self.still_threshold)}

    def _set_still_count(self, n):
        """dwell 帧数门槛：连续 n 帧满足判据才成功。"""
        self.still_threshold = int(n)

    def _set_still_decay(self, mode):
        """999 = 不满足即清零；其它值 = 每次减 1（更宽容）。"""
        self.still_decay = int(mode)

    def _set_dz_tol(self, tol):
        """高度差容差（米）。"""
        self.dz_tol = float(tol)

    def _set_dist(self, dist):
        self.dist_threshold = dist

    def _set_angle1(self, angle):
        self.angle1_threshold = angle

    def _set_angle2(self, angle):
        self.angle2_threshold = angle

    def _set_minforce(self, force):
        self.minfoce = force

    def _set_half_open(self, hi):
        self.half_open_max = hi

