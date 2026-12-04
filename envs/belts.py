# 传送带驱动（外力速度伺服）—— MuJoCo 没有原生传送带表面。
#
# 已知限制（多轮实验结论）：
#   本实现是外力伺服 F = m*clip(gain*(v_belt-v), ±40)，**绕过摩擦锥**：
#     · 稳定，不会把方块弹飞；
#     · 但低速时力小于静摩擦推不动（设定 0.03 m/s -> 实测 0.002）；
#     · 高速时略超（设定 0.15 -> 实测 0.142）。
#
# 试过但失败的方案：
#   摩擦力清零 + μN 等效外力 -> 数值爆炸（方块弹到 z=105~953）
#   mocap 移动带面          -> 拖不动（mocap body 速度为 0）
#   带身加 slide 关节        -> nq 14->16，keyframe/流程全崩
#   μN 前馈 + 速度反馈       -> 静止时也推，过冲 170%
#
# 物理正确的做法是让带面真的动（带驱动关节），但需要重做 keyframe
# （nq 从 14 变 16）并重新验证所有流程，属于独立的场景重构任务。
"""传送带驱动。

MuJoCo 没有原生的"传送带表面"。这里的做法是：
检测与带面 geom 接触的自由刚体，沿皮带运动方向做一个速度伺服
（等价于皮带对物块的摩擦力），并限制加速度，避免把物块弹飞。

用法：
    from belts import apply_conveyors
    apply_conveyors(model, data)
    mujoco.mj_step(model, data)
"""

import numpy as np
import mujoco

# 与 scene.xml 中的带面 geom 对应；direction 是世界坐标下的输送方向
BELTS = [
    {"surface": "beltA_surface", "direction": (1.0, 0.0, 0.0), "speed": 0.15},
    {"surface": "beltB_surface", "direction": (0.0, -1.0, 0.0), "speed": 0.12},
]


def apply_conveyors(model, data, belts=None, gain=200.0, max_accel=40.0):
    """给传送带上的自由刚体施加沿带方向的驱动力。"""
    belts = BELTS if belts is None else belts
    data.xfrc_applied[:] = 0.0

    for belt in belts:
        gid = model.geom(belt["surface"]).id
        direction = np.asarray(belt["direction"], dtype=float)
        direction /= np.linalg.norm(direction)
        speed = float(belt["speed"])

        driven = set()
        for i in range(data.ncon):
            contact = data.contact[i]
            if contact.geom1 == gid:
                other = contact.geom2
            elif contact.geom2 == gid:
                other = contact.geom1
            else:
                continue

            body = int(model.geom_bodyid[other])
            if body == 0 or body in driven:
                continue
            if model.body_jntnum[body] == 0:
                continue
            joint = int(model.body_jntadr[body])
            if model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
                continue

            driven.add(body)
            dof = int(model.jnt_dofadr[joint])
            v_along = float(np.dot(data.qvel[dof:dof + 3], direction))
            accel = float(np.clip(gain * (speed - v_along), -max_accel, max_accel))
            data.xfrc_applied[body, :3] += model.body_mass[body] * accel * direction
