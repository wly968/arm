"""phase 3-4 抓取环境：IK 轨迹 + 脚本闭合 + 策略残差。

阶段划分
--------
    phase 3  下压 + 闭合（闭合由脚本自动完成）
             1) IK 目标 z 按固定速度下降（残差由策略修正 xy / roll）
             2) 指垫底到达 PAD_TARGET 且连续稳定 STILL_NEED 帧 -> 自动开始闭合
             3) 两侧接触力都 >= F_MIN -> phase 3 完成，进入 phase 4
    phase 4  抬起：IK 目标 z 上升
             抬高 >= LIFT_TARGET 且接触力维持 -> 成功，final_phase = 5

final_phase 约定（k+1 = 第 k 阶段完成）
    3 = 下压到位但没夹住（超时）
    4 = 夹住了但没提起来（超时）
    5 = 抓住并提起

为什么闭合用脚本
    闭合是"到点 -> 夹紧 -> 判力"的确定性逻辑；交给策略容易学出"边降边夹"，
    实测会夹到方块上棱边、把方块顶起 13 mm。策略只负责几何残差。

动作（6 维）
    0-4 : IK 残差（rad × ik_scale）
    5   : 保留（闭合由脚本控制），训练时可固定为 0
"""
import mujoco
import numpy as np

from .arm_env import ArmEnv
from lib.probe_points import make_grid


class ArmGraspEnv(ArmEnv):
    """从 phase 2 终点起步，练"下压 -> 自动闭合 -> 抬起"。"""

    # ---- 几何 ----
    START_DZ = 0.15        # 起始指尖高度（相对方块中心，与 phase 2 一致）
    PAD_TARGET = 0.356     # 指垫底目标 z（带面 0.350 上方 6 mm）
    PAD_HALF = 0.04        # 指垫半高（8 cm 高）
    BELT_Z = 0.350

    # ---- 流程 ----
    DESCEND_TIME = 1.5     # 下压总时长（秒）：12.9 cm / 1.5 s ≈ 8.6 cm/s（峰值约 12.9）
    DT = 0.01              # 一个控制步 = 10 ms
    LIFT_RATE = 0.0020     # 抬升速度 m/step
    STILL_NEED = 2         # 到位后连续多少帧开始闭合
    BELT_K = 0.05          # 带面接触罚系数：每牛顿 -0.05/步
    BELT_F_CAP = 20.0      # 力度罚上限（N）
    BELT_HARD_N = 6.0      # 超过这个力算"大力撞击"
    BELT_HARD_PEN = 1.0    # 大力撞击的额外惩罚
    CLOSE_RATE = 0.0004    # 每步减小的夹爪指令（慢闭合：峰值力 < 带面摩擦 1.18 N）
    F_MIN = 0.20           # 闭合完成的接触力阈值（N）
    F_HOLD = 0.10          # 抬升过程中允许的最小力
    LIFT_TARGET = 0.05     # 抬起距离（m）

    def __init__(self, seed=None):
        """构造环境。"""
        super().__init__()
        # 抓取阶段残差要更细：探索 ±1 动作 ≈ ±5.5 mm，与 dxy 容差同量级
        self.ik_scale = 0.01
        self.max_steps = 450   # 下压 250 + 闭合 ~60 + 抬升 ~30 + 余量
        self.phase = 3
        self.z_cmd = 0.0           # 实际发给 IK 的目标
        self.z_ref = 0.0           # 参考轨迹（算 dz 误差用）
        self.z_trim = 0.0          # 闭环补偿量
        self.grip_cmd = 0.045
        self.cube_z0 = 0.0
        self.pad_bottom = 0.0
        self.force_l = 0.0
        self.force_r = 0.0
        self.contact_belt = False
        self.belt_force = 0.0             # 带面接触的法向力总和（N）
        self.belt_blocks_depth = False    # True = 碰带面就不算到位（旧行为）
        self.still_count = 0
        self.grasp_metrics = {}      # 进入 phase 4 时的四项指标快照
        self._prev_dxy = None        # 上一步的横向偏差（做势能塑形）
        self._prev_lift = 0.0        # 上一步的抬升高度（做增量奖励）
        self.still_need = self.STILL_NEED   # 课程可调
        self.f_min = self.F_MIN             # 课程可调
        self.spawn_x = (-0.475, 0.225)      # 方块出生 x 范围（课程可收窄）
        self.use_grid_spawn = True          # True = 均匀网格轮询；False = 纯随机
        self._grid_pts = None               # 缓存的网格点
        self._grid_idx = 0                  # 轮询指针
        self.dxy_tol = 0.004                # 指垫中心与方块中心的 xy 容差
        self.dz_tol = 0.004                 # 高度容差（过压 + 跟踪误差）
        self.angle1_min = 0.990             # 工具轴竖直度
        self.angle2_min = 0.990             # 指垫与棱边的平行度
        self.dxy = 0.0                      # 实测 xy 偏差
        self.dz_err = 0.0                   # 实测跟踪误差（相对参考轨迹）
        self.angle1 = 1.0                   # 实测竖直度
        self.angle2 = 1.0                   # 实测平行度
        self.closing = False
        self.z_start = 0.0         # 本回合下压起点
        self.z_end = 0.0           # 本回合下压终点（指尖高度）
        self.ramp_steps = 1        # 下压所需步数
        self.ramp_t = 0            # 已下压步数
        self._belt_geom = None

    # ---------------- 测量 ----------------
    def _measure(self):
        """刷新指垫高度、接触力、方块高度、带面接触。"""
        zl = float(self.data.geom_xpos[self.finger_L_id][2]) - self.PAD_HALF
        zr = float(self.data.geom_xpos[self.finger_R_id][2]) - self.PAD_HALF
        self.pad_bottom = min(zl, zr)

        fl = fr = 0.0
        belt_f = 0.0
        self.contact_belt = False
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            pair = {c.geom1, c.geom2}
            if self.box_geom_id in pair:
                f = np.zeros(6)
                mujoco.mj_contactForce(self.model, self.data, i, f)
                if self.finger_L_id in pair:
                    fl += abs(float(f[0]))
                if self.finger_R_id in pair:
                    fr += abs(float(f[0]))
            if self._belt_geom is not None and self._belt_geom in pair:
                if pair & {self.finger_L_id, self.finger_R_id, self.palm_id}:
                    self.contact_belt = True
                    f = np.zeros(6)
                    mujoco.mj_contactForce(self.model, self.data, i, f)
                    belt_f += abs(float(f[0]))
        self.force_l, self.force_r = fl, fr
        self.belt_force = belt_f
        self.box_pos = self.data.xpos[self.box_body_id].copy()

        # 指垫中心（两指中点）与方块中心的 xy 偏差
        cx = 0.5 * (self.data.geom_xpos[self.finger_L_id][0] +
                    self.data.geom_xpos[self.finger_R_id][0])
        cy = 0.5 * (self.data.geom_xpos[self.finger_L_id][1] +
                    self.data.geom_xpos[self.finger_R_id][1])
        self.dxy = float(np.hypot(cx - self.box_pos[0], cy - self.box_pos[1]))

        # angle1：前臂方向（ee - 腕锚点）与竖直向下的余弦
        wrist = self.model.joint("joint_wrist").id
        fwd = self.data.site_xpos[self.ee_id] - self.data.xanchor[wrist]
        nf = float(np.linalg.norm(fwd))
        self.angle1 = float(fwd[2] / nf) * (-1.0) if nf > 1e-6 else 0.0

        # dz 跟踪误差：只在 phase 3（有参考轨迹）时有意义
        if self.phase == 3:
            self.dz_err = float(self.pad_bottom - (self.z_ref - self.PAD_HALF))
        else:
            self.dz_err = 0.0

        # roll 对齐：夹爪 body 的 y 轴（开合方向）与方块棱边夹角
        R = self.data.xmat[self.gripper_body_id].reshape(3, 3)
        a = R[:2, 1]
        n = float(np.linalg.norm(a))
        if n > 1e-6:
            a = a / n
            th = self._box_edge_angle()
            self.angle2 = abs(float(a[0] * np.cos(th) + a[1] * np.sin(th)))
        else:
            self.angle2 = 0.0

    def _f_hold(self):
        """抬升时维持的最小力：随课程 f_min 缩放（否则早期档位 0.05<0.10 永远失败）。"""
        return max(0.05, 0.5 * self.f_min)

    def _target(self):
        """当前 IK 目标（xy 跟方块，z 由 ramp 决定）。"""
        return np.array([self.box_pos[0], self.box_pos[1], self.z_cmd])

    # ---------------- 环境接口 ----------------
    def set_spawn_range(self, x_range):
        """设置出生 x 范围（探针与训练共用），并让网格缓存失效。"""
        self.spawn_x = (float(x_range[0]), float(x_range[1]))
        self._grid_pts = None
        self._grid_idx = 0

    def _spawn_point(self):
        """训练用出生点：网格轮询 + 格心抖动。"""
        if not self.use_grid_spawn:
            x0, x1 = self.spawn_x
            return (float(self.np_random.uniform(x0, x1)),
                    float(self.np_random.uniform(0.475, 0.825)))
        if self._grid_pts is None:
            self._grid_pts = self.probe_grid(100)
        x0, x1 = self.spawn_x
        cell_x = (x1 - x0) / 10.0
        cell_y = (0.825 - 0.475) / 10.0
        px, py = self._grid_pts[self._grid_idx % len(self._grid_pts)]
        self._grid_idx += 1
        return (float(px + self.np_random.uniform(-0.25, 0.25) * cell_x),
                float(py + self.np_random.uniform(-0.25, 0.25) * cell_y))

    def probe_grid(self, n=100):
        """在当前出生范围内均匀铺 n 个 (x, y) 点（探针用）。"""
        return make_grid(n, x_range=self.spawn_x, y_range=(0.475, 0.825))

    def probe_cases(self, n=100, n_bias=5):
        """评测组合：(位置 × IK 偏差) 网格，返回 list[dict]。

        位置取 n // n_bias 个均匀点（至少 4 个），偏差取
        [−b, −b/2, 0, +b/2, +b]，覆盖最坏情况。
        """
        n_pos = max(4, n // max(1, n_bias))
        pts = self.probe_grid(n_pos)
        b = float(self.ik_bias)
        biases = [(-1.0 + 2.0 * i / (n_bias - 1)) * b for i in range(n_bias)] if n_bias > 1 else [0.0]
        return [{"box_xy": p, "bias": bi} for bi in biases for p in pts]

    def reset(self, seed=None, option=None):
        """摆好方块与手臂，进入 phase 3。

        option["box_xy"] 指定方块位置（探针用，跳过随机出生）。
        """
        forced_bias = (option or {}).get("bias")
        if forced_bias is not None:
            self.ik_bias = float(forced_bias)
            self.bias_random = False
        elif "random_bias" in (option or {}):
            self.bias_random = bool(option["random_bias"])
        obs, info = super().reset(seed=seed, option=option)
        explicit = (option or {}).get("box_xy")
        if explicit is not None:
            bx, by = float(explicit[0]), float(explicit[1])
        else:
            bx, by = self._spawn_point()
        adr = self.box_qpos_adr
        self.data.qpos[adr:adr + 3] = [bx, by, 0.375]
        self.data.qpos[adr + 3:adr + 7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qvel[self.box_qvel_adr:self.box_qvel_adr + 6] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self.box_pos = self.data.xpos[self.box_body_id].copy()
        if self._belt_geom is None:
            for g in range(self.model.ngeom):
                name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, g)
                if name and "beltA_surface" in name:
                    self._belt_geom = g
                    break

        self.cube_z0 = float(self.box_pos[2])
        self.z_start = self.cube_z0 + self.START_DZ
        self.z_end = self.PAD_TARGET + self.PAD_HALF
        self.z_cmd = self.z_start
        self.z_ref = self.z_start
        self.z_trim = 0.0
        self.ramp_steps = max(1, int(round(self.DESCEND_TIME / self.DT)))
        self.ramp_t = 0
        q = self._ik_target_q(self._target())
        arm = self.arm_qpos_adr
        self.data.qpos[arm] = q[:4]
        self.data.qpos[int(arm[0]) + 4] = q[4]
        self.data.qpos[int(arm[0]) + 5] = 0.045
        self.data.qpos[int(arm[0]) + 6] = -0.045
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        self.phase = 3
        self.steps = 0
        self.grip_cmd = 0.045
        self.still_count = 0
        self.closing = False
        self._measure()
        self._prev_dxy = self.dxy
        return self._get_obs(), {"phase": 3, "pad_bottom": self.pad_bottom}

    def step(self, action):
        """一个控制步：下压 -> 自动闭合 -> 抬起。"""
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self.steps += 1

        # ---- 1) 目标 z 与夹爪指令 ----
        if self.phase == 3:
            if not self.closing:
                if self.ramp_t < self.ramp_steps:
                    # smoothstep 参考轨迹：两端速度为 0
                    self.ramp_t = min(self.ramp_steps, self.ramp_t + 1)
                    f = self.ramp_t / self.ramp_steps
                    s_curve = f * f * (3.0 - 2.0 * f)
                    self.z_ref = self.z_start + (self.z_end - self.z_start) * s_curve
                else:
                    # 到位后闭环补偿：把实测指垫高拉到目标（吸收伺服静差/下沉）
                    err = self.PAD_TARGET - self.pad_bottom
                    if abs(err) > 0.0005:            # 0.5 mm 死区，避免抖动
                        self.z_trim += 0.2 * err      # 增益 0.6 -> 0.2，防极限环
                    self.z_trim = float(np.clip(self.z_trim, -0.012, 0.012))
                self.z_cmd = self.z_ref + self.z_trim
            else:
                self.z_cmd = self.z_end + self.z_trim   # 闭合期间也保留闭环补偿
                self.grip_cmd = max(0.0, self.grip_cmd - self.CLOSE_RATE)
        else:
            self.z_cmd += self.LIFT_RATE

        # ---- 2) 控制：IK + 重力前馈 + 残差 ----
        q = self._gravity_ff(self._ik_target_q(self._target()))
        self.data.ctrl[:5] = q + action[:5] * self.ik_scale
        self.data.ctrl[5] = self.grip_cmd
        self.data.ctrl[6] = -self.grip_cmd
        for _ in range(5):
            self._belt()
            mujoco.mj_step(self.model, self.data)
        self._measure()

        if np.isnan(self.data.qacc).any():
            return self._get_obs(), -10.0, True, False, {"nan": True, "final_phase": self.phase}

        info = {"final_phase": self.phase, "pad_bottom": self.pad_bottom,
                "force_l": self.force_l, "force_r": self.force_r,
                "still": self.still_count, "closing": self.closing,
                "dxy_mm": self.dxy * 1000.0, "dz_err_mm": self.dz_err * 1000.0,
                "angle1": self.angle1, "angle2": self.angle2,
                "contact_belt": self.contact_belt, "belt_force": self.belt_force,
                "grasp_dxy_mm": self.grasp_metrics.get("dxy_mm", float("nan")),
                "grasp_dz_mm": self.grasp_metrics.get("dz_mm", float("nan")),
                "grasp_angle1": self.grasp_metrics.get("angle1", float("nan")),
                "grasp_angle2": self.grasp_metrics.get("angle2", float("nan"))}
        reward = 0.0
        terminated = False
        f_min = min(self.force_l, self.force_r)

        # ---- 3) phase 3：下压 + 自动闭合 ----
        if self.phase == 3:
            ramp_done = self.ramp_t >= self.ramp_steps
            at_depth = (self.pad_bottom <= self.PAD_TARGET + 0.001        # 压到位
                        and self.pad_bottom >= self.PAD_TARGET - self.dz_tol  # 没压过头
                        and abs(self.dz_err) < self.dz_tol                    # 跟住了参考轨迹
                        and self.dxy < self.dxy_tol                           # 横向对中
                        and self.angle1 > self.angle1_min                     # 工具竖直
                        and self.angle2 > self.angle2_min                     # 指垫与棱边平行
                        and (not self.belt_blocks_depth or not self.contact_belt))
            if not self.closing:
                # 下压途中只奖励"跟住目标 + xy 对齐"；到位后才计 stable 帧
                if ramp_done:
                    self.still_count = self.still_count + 1 if at_depth else 0
                    if self.still_count >= self.still_need:
                        self.closing = True
                        reward += 5.0          # 到位并稳定 -> 闭合奖励
                else:
                    self.still_count = 0
                xy_err = float(np.linalg.norm(
                    self.data.site_xpos[self.ee_id][:2] - self.box_pos[:2]))
                # 毫米尺度：5 mm 偏差 ≈ -10/步，比-0.2 有区分度
                reward -= 0.2 * self.dxy * 1000.0   # 每步约 -1.6，整局 ~-240（原来 -16 -> -2400）
                # 势能塑形：每减少 1 mm 偏差 +20（不影响最优策略，只改善信用分配）
                if self._prev_dxy is not None:
                    reward += 2.0 * (self._prev_dxy - self.dxy) * 1000.0
                self._prev_dxy = self.dxy
                # 跟踪惩罚以 1 cm 封顶，避免失败回合累计到 -900
                reward -= 0.5 * min(0.01, abs(self.pad_bottom - (self.z_ref - self.PAD_HALF))) * 100.0
                reward -= 0.05 * float(np.sum(np.square(action[:5])))   # 鼓励残差≈0
                if self.belt_force > 0.0:
                    # 轻触几乎不罚，大力撞击才痛（不终止）
                    reward -= self.BELT_K * min(self.belt_force, self.BELT_F_CAP)
                    if self.belt_force > self.BELT_HARD_N:
                        reward -= self.BELT_HARD_PEN
            else:
                reward += 0.5 * min(f_min, 1.0) - 0.3 * abs(self.force_l - self.force_r)
                if f_min >= self.f_min:
                    reward += 15.0
                    self.phase = 4
                    self._prev_lift = 0.0
                    self.grasp_metrics = {
                        "dxy_mm": self.dxy * 1000.0,
                        "dz_mm": self.dz_err * 1000.0,
                        "angle1": self.angle1,
                        "angle2": self.angle2,
                    }
                    info.update({f"grasp_{k}": v for k, v in self.grasp_metrics.items()})
                    info["final_phase"] = 4
                elif self.grip_cmd <= 0.002:
                    # 夹爪全闭仍没夹住：判失败，避免无意义地耗到超时
                    info["success"] = False
                    info["grasp_failed"] = True
                    reward -= 5.0
                    terminated = True

        # ---- 4) phase 4：抬起 ----
        else:
            lifted = max(0.0, float(self.box_pos[2] - self.cube_z0))
            # 增量奖励：全程累计 = 1000 × 最终高度（5 cm -> +50），不再每步重复给
            reward += 1000.0 * max(0.0, lifted - self._prev_lift)
            self._prev_lift = max(self._prev_lift, lifted)
            reward += 0.2 * min(f_min, 1.0)
            if f_min < self._f_hold():
                reward -= 5.0
            if lifted >= self.LIFT_TARGET and f_min >= self._f_hold():
                reward += 50.0
                info["success"] = True
                info["final_phase"] = 5
                terminated = True

        truncated = self.steps >= self.max_steps
        return self._get_obs(), reward, terminated, truncated, info

    def _set_grasp_stage(self, bias, dxy_tol, dz_tol, angle1, angle2, still, f_min,
                         spawn_x=None):
        """课程用：IK 偏差、dxy、dz、angle1、angle2、still、f_min、出生范围。

        spawn_x : (x0, x1) 方块出生 x 范围；None = 保持当前（默认整条带）
        """
        if spawn_x is not None:
            self.spawn_x = (float(spawn_x[0]), float(spawn_x[1]))
        self._set_ik_bias(float(bias), random=True)
        self.dxy_tol = float(dxy_tol)
        self.dz_tol = float(dz_tol)
        self.angle1_min = float(angle1)
        self.angle2_min = float(angle2)
        self.still_need = int(still)
        self.f_min = float(f_min)

    # ---------------- 自检 ----------------
    def scripted_rollout(self, verbose=False):
        """零残差跑一遍，验证 下压 -> 自动闭合 -> 抬起 的链路。"""
        obs, _ = self.reset()
        ok, info = False, {}
        for k in range(self.max_steps):
            obs, r, te, tr, info = self.step(np.zeros(6))
            if verbose and k % 20 == 0:
                print(f"  step {k:3d} phase {self.phase} pad {self.pad_bottom:.3f} "
                      f"still {self.still_count} closing {self.closing} "
                      f"F {self.force_l:.2f}/{self.force_r:.2f} cube_z {self.box_pos[2]:.3f}")
            if te or tr:
                ok = bool(info.get("success"))
                break
        return ok, info
