# CHANGELOG

按"阶段"记录，每条都能对应到一次可复现的实验。数字都是在 `arm/` 下实测的。

## v0.3 — 2026-12（当前阶段）

**新增**

- `demo.py`：连续抓取演示。每轮随机方块位置/落点，抓取→搬运→放置→回位后**换位置继续**，
  输出成功率 / 落点误差 / 耗时。实测 10/10，落点 1.7 mm。
- `vision_locator.py`：视觉定位。`birdeye` 离屏渲染 → 颜色检测 → 单应映射到世界坐标。
  单帧定位中位 **1.09 mm**；`demo.py --vision` 视觉引导抓取 5/5，落点 2.2 mm。
- `ProbeBestGuard`（`probe_guard.py`）：固定种子探针创新高才保存，避免"越练越差还覆盖"。
- `probe_points.py`：均匀网格采样；课程探针改为 **(位置 × 偏差) 网格**，完全可复现。

**修复**

- MuJoCo 正则化摩擦导致搬运中匀速蠕滑（0.44 mm/cm 抬升）：指垫/方块接触调到
  `solref="0.004 1" solimp="0.95 0.99 0.001"` 后消失。依据 [MuJoCo #3328]。
- 夹爪碰带面从"硬判失败 + 固定 −5/步"改为**按撞击力度罚**（`BELT_K/BELT_F_CAP/BELT_HARD_N`）。
- 搬运轨迹：先竖直抬升 → 走"两带之间 45°" → 转移高度 ≥0.50 m → 夹住后冻结 `tool_roll`。
- `show.py` 动作改按"距离/速度"定时长，去掉每段 4 s 的"到位收敛"停顿。
- 奖励量级：−1113 → +243 → **+28**（抬升改增量奖励、跟踪惩罚封顶）。
- 探针日志因 `nan != nan` 每步写一行（3 万行）：已修。

**重训**

- `PAD_TARGET` 修回 0.356（离带面 6 mm）后，课程第一次跑通 5 档：
  档 2-3 **100%**、档 4 **89%**、档 5 **62%**（位置 × 偏差网格评测）。

## v0.2 — 2026-11

**新增**

- `envs/arm_grasp.py`：phase 3-4（下压 / 慢速闭合 / 抬起），含指垫高度闭环、
  自动闭合（`still_count`）、接触力判据、`grasp_metrics` 快照。
- `train_grasp.py` + `GraspCurriculum`（5 档，含出生范围维度）、`stage_curriculum.py` 通用课程基类。
- `scripted_grasp.py` / `scripted_place.py`：脚本版 phase 3-4、5-6。
- `show.py`：全流程演示（关闭左右 UI 面板，支持 `--no-window`）。

**关键结论**

- IK 是解析解（0 次迭代，误差 0.02~0.16 mm），重力前馈不可省（0.33 vs 37.4 mm）。
- 残差尺度从 `3×bias` 提到 `6×bias`：+1% 偏差侧的补偿从"动作打满"回到中段，0% → 88%。
- 偏差采样：50% 难侧 + 50% 全范围（纯随机会让策略学成"不动"）。
- 指垫 8 cm vs 方块 5 cm：夹持中心在重心上方 1.6~2.1 cm（带面挡住的几何约束）。

## v0.1 — 2026-11

**新增**

- `envs/arm_env.py`：4 关节 + tool_roll + 平行夹爪（23 维观测 / 6 维动作），
  `ctrl[:5] = q_IK + qfrc_bias/kp + action × ik_scale`。
- `train_phase12.py` + `Phase2Curriculum`：phase 1-2（悬停 + 对准），100%。
- `envs/arm_fine.py` + `train_fine.py` + `FineCurriculum`：phase 2 精调（mm 级）。
- `vision/`：从磁吸项目迁入并重新标定（往返 0.56 mm、定位 0.94 mm）。

[MuJoCo #3328]: https://github.com/google-deepmind/mujoco/issues/3328
