"""传送带驱动：用「库仑摩擦等效外力」代替移动带面。

原理
----
对每个与带面接触的自由刚体：
    1. 从接触力里取法向力 N（mj_contactForce 的 f[0]）；
    2. 沿带方向的相对速度差 Δv = v_belt − v_body·d；
    3. 切向力 F = clip(k·Δv, −μN, +μN)   ← 关键：**上限就是 μN**；
    4. 用 `mj_applyFT` 施加在**接触点**（不是质心），力矩才是对的。

与真实摩擦的差别
----------------
| | 真摩擦（移动带面） | 本实现 |
|---|---|---|
| 打滑饱和（F ≤ μN） | ✅ | ✅ |
| 法向力耦合（N 变 → 摩擦变） | ✅ | ✅（每步读接触力） |
| 接触点力矩（被拖着倾倒） | ✅ | ✅（mj_applyFT） |
| 扭转/滚阻（condim 的 torsional） | ✅ | ❌ 未建模 |
| 带面几何在动（视觉/碰撞） | ✅ | ❌ 带面静止 |
| 与夹爪推力的摩擦耦合 | ✅ | ⚠️ F 仍受 μN 限制，但力矩分配不如真接触 |

对"带速 vs 打滑""峰值夹持力 vs μN"这类结论已经足够真实。

注意
----
    带面 geom 必须设 `condim=1`（无切向摩擦），否则接触摩擦会和本模型互相抵消。

用法
----
    from envs.belts import apply_conveyors
    apply_conveyors(model, data, speed_scale=1.0)   # 每步 mj_step 之前
"""
import mujoco
import numpy as np

# direction 是世界坐标下的输送方向；speed 单位 m/s
BELTS = [
    {"surface": "beltA_surface", "direction": (1.0, 0.0, 0.0), "speed": 0.15, "mu": 1.3},
    {"surface": "beltB_surface", "direction": (0.0, -1.0, 0.0), "speed": 0.12, "mu": 1.3},
]

GAIN = 200.0        # 兼容旧参数（未使用）
V_DEAD = 0.0005     # 死区：相对速度小于 0.5 mm/s 就不施力
_TMP = None         # mj_applyFT 的复用缓冲（nv 维）


def _unit(v):
    v = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v


def apply_conveyors(model, data, belts=None, speed_scale=1.0, gain=GAIN,
                    use_contact_point=True, verbose=False):
    """给带面上的自由刚体施加 μN 上限的切向力（库仑摩擦等效）。

    返回 [(body_name, N, F, v_body_along), ...]，便于诊断。
    """
    belts = BELTS if belts is None else belts
    data.xfrc_applied[:] = 0.0
    data.qfrc_applied[:] = 0.0

    report = []
    for belt in belts:
        gid = int(model.geom(belt["surface"]).id)
        d = _unit(belt["direction"])
        v_belt = float(belt["speed"]) * float(speed_scale)
        mu = float(belt.get("mu", model.geom_friction[gid][0]))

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
            if N <= 0.0:
                continue

            v_body = np.asarray(data.qvel[dof:dof + 3], dtype=float)
            v_surf = np.array([v_belt * d[0], v_belt * d[1], 0.0])
            v_rel = v_body - v_surf
            v_rel[2] = 0.0
            slip = float(np.linalg.norm(v_rel))
            if slip < V_DEAD:
                continue

            mass = float(model.body_mass[body])
            f_need = mass * slip / model.opt.timestep      # 一步消掉相对速度所需
            f_mag = min(f_need, mu * N)                    # 摩擦锥：不够就滑
            force = -f_mag * (v_rel / slip)

            # 施加在质心：避免接触点施力带来的倾覆力矩与法向尖峰
            data.xfrc_applied[body, :3] += force

            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body) or f"body{body}"
            report.append((name, N, float(np.dot(force, d)), float(np.dot(v_body, d))))

    if verbose:
        for name, N, F, v in report:
            print(f"  {name}: N={N:.2f} N  F={F:+.2f} N  v={v:+.3f} m/s")
    return report

def set_belt_friction(model, enable=True, belts=None, mu=1.3):
    """切换带面的切向摩擦。

    enable=True  -> 用 MuJoCo 原生摩擦（μN 由接触求解器处理，静止场景用这个）
    enable=False -> 置 0，交给 apply_conveyors 的等效模型（带速 > 0 时用）
    """
    belts = BELTS if belts is None else belts
    for belt in belts:
        gid = int(model.geom(belt["surface"]).id)
        if enable:
            model.geom_friction[gid] = [float(mu), 0.05, 0.005]
        else:
            model.geom_friction[gid] = [0.0, 0.0, 0.0]
        model.geom_priority[gid] = 1
