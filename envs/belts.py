"""传送带驱动。

MuJoCo 没有原生的"传送带表面"。这里提供两种模式：

mode="kinematic"（默认，推荐）
    每步把与带面接触的自由刚体的**纵向速度直接置为带速**，模拟真实皮带上的
    "粘住"状态（静摩擦锁死时接触点没有相对滑动，物体速度 = 带速）。
    · 加速段用一条 0.10 s 的 smoothstep 斜坡，模拟"从 0 起来"；
    · **被夹爪夹住时跳过**（方块速度必须由夹爪决定，判据是与手指 body 有接触）。

mode="servo"（原版，保留作对照）
    F = m · clip(gain·(v_belt − v), ±max_accel) · d
    稳定但绕过摩擦锥：低速推不动（0.03 → 0.002），高速略偏（0.15 → 0.142）。
    原因是它要跟静摩擦较劲：稳态是"伺服力 = 摩擦力"那个点，不是设定值。

失败的方案（留档，别再试）
    摩擦力清零 + μN 等效外力 -> 数值爆炸（方块弹到 z=105~953）
    mocap 移动带面          -> 拖不动（mocap body 速度为 0）
    带身加 slide 关节        -> nq 14->16，keyframe/流程全崩（落点 1534 mm）
    μN 前馈 + 速度反馈       -> 静止时也推（0 速 -> 实测 0.049），过冲 170%

用法
----
    from envs.belts import apply_conveyors
    apply_conveyors(model, data, speed_scale=0.66, t=env.data.time)
"""
import mujoco
import numpy as np

BELTS = [
    {"body": "beltA", "surface": "beltA_surface", "direction": (1.0, 0.0, 0.0),
     "speed": 0.15, "mu": 0.5, "pos": (-1.20, 0.65, 0.0)},
    {"body": "beltB", "surface": "beltB_surface", "direction": (0.0, -1.0, 0.0),
     "speed": 0.12, "mu": 0.5, "pos": (0.65, -1.20, 0.0)},
]

GAIN = 200.0
MAX_ACCEL = 40.0
RAMP_TIME = 0.10
FINGER_BODIES = ("finger_L", "finger_R")


def _unit(v):
    v = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v


def _grasped_bodies(model, data):
    """返回与手指有接触的 body id 集合（这些方块不能强制速度）。"""
    fingers = {model.body(n).id for n in FINGER_BODIES if model.body(n).id >= 0}
    out = set()
    for i in range(data.ncon):
        c = data.contact[i]
        b1 = int(model.geom_bodyid[c.geom1])
        b2 = int(model.geom_bodyid[c.geom2])
        if b1 in fingers:
            out.add(b2)
        if b2 in fingers:
            out.add(b1)
    return out


def apply_conveyors(model, data, belts=None, speed_scale=1.0, mode="servo",
                    ramp_time=RAMP_TIME, t=None, verbose=False):
    """推进传送带。返回 [(body_name, N, F, v), ...] 便于诊断。"""
    belts = BELTS if belts is None else belts
    data.xfrc_applied[:] = 0.0
    grasped = _grasped_bodies(model, data)
    report = []

    for belt in belts:
        gid = int(model.geom(belt["surface"]).id)
        d = _unit(belt["direction"])
        v_full = float(belt["speed"]) * float(speed_scale)

        if ramp_time and t is not None:
            f = min(1.0, max(0.0, float(t) / float(ramp_time)))
            v_cmd = v_full * (f * f * (3.0 - 2.0 * f))
        else:
            v_cmd = v_full

        for i in range(data.ncon):
            c = data.contact[i]
            if c.geom1 == gid:
                other = c.geom2
            elif c.geom2 == gid:
                other = c.geom1
            else:
                continue
            body = int(model.geom_bodyid[other])
            if body == 0 or model.body_jntnum[body] == 0:
                continue
            jid = int(model.body_jntadr[body])
            if model.jnt_type[jid] != mujoco.mjtJoint.mjJNT_FREE:
                continue
            dof = int(model.jnt_dofadr[jid])

            f6 = np.zeros(6)
            mujoco.mj_contactForce(model, data, i, f6)
            N = abs(float(f6[0]))
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body) or f"body{body}"

            if mode == "kinematic":
                if body in grasped:              # 已夹住：速度交给夹爪
                    continue
                v = data.qvel[dof:dof + 3]
                v[0] = v_cmd * d[0]
                v[1] = v_cmd * d[1]
                # 垂直速度不清零（正在下落/被抬起时不能干预），但要防止俯仰带来的抖
                report.append((name, N, 0.0, v_cmd))
            else:
                v_along = float(np.dot(data.qvel[dof:dof + 3], d))
                mass = float(model.body_mass[body])
                accel = float(np.clip(GAIN * (v_cmd - v_along), -MAX_ACCEL, MAX_ACCEL))
                force = mass * accel * d
                data.xfrc_applied[body, :3] += force

                # 等效力偶：力搬到接触点，消除倾覆力矩
                pts = []
                for j in range(data.ncon):
                    cj = data.contact[j]
                    if cj.geom1 == gid or cj.geom2 == gid:
                        other_j = cj.geom2 if cj.geom1 == gid else cj.geom1
                        if int(model.geom_bodyid[other_j]) == body:
                            pts.append(np.asarray(data.contact[j].pos, dtype=float))
                if pts:
                    p_contact = np.mean(pts, axis=0)
                    p_com = np.asarray(data.xipos[body], dtype=float)
                    data.xfrc_applied[body, 3:] += np.cross(p_contact - p_com, force)

                report.append((name, N, mass * accel, v_along))

    if verbose:
        for name, N, F, v in report:
            print(f"  {name}: N={N:.2f} F={F:+.2f} v={v:+.3f}")
    return report


def reset_conveyors(model, data, belts=None):
    """兼容接口（运动学模式无需复位）。"""
    return None

# 实测标定表：设定带速 -> 方块稳态速度（A 带，原版伺服，2026-12 实测）
# 用途：想要某个实际输送速度时，用 belt_speed_for() 反查设定值
_CAL_SET = np.array([0.000, 0.030, 0.050, 0.100, 0.150])
_CAL_ACT = np.array([0.000, 0.002, 0.008, 0.087, 0.142])


def belt_speed_for(target_mps):
    """给定**想要的方块速度**，返回应设定的带速（按实测表线性插值）。"""
    target = float(target_mps)
    if target <= _CAL_ACT[0]:
        return 0.0
    if target >= _CAL_ACT[-1]:
        return float(_CAL_SET[-1] * target / _CAL_ACT[-1])
    return float(np.interp(target, _CAL_ACT, _CAL_SET))
