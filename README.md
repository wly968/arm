# 🤖 双传送带机械臂抓取系统（MuJoCo + PPO）

> **阶段状态 v0.3（2026-12）**：全流程打通并可复现
>
> | 能力 | 状态 |
> |---|---|
> | phase 1-2 悬停 + 对准（RL） | ✅ 100% |
> | phase 3-4 下压 + 闭合 + 抬起（RL） | ✅ 档 2-3 100%、档 4 89%、档 5 62% |
> | phase 5-6 搬运 + 放置 + 回位（脚本） | ✅ 14/14，落点 1.2~2.0 mm |
> | 连续抓取演示（两个 RL 模型接力） | ✅ 10/10，落点 1.6 mm，10.1 s/轮 |
> | 视觉定位接入（birdeye + 颜色检测） | ✅ 定位 1.09 mm，视觉抓取 5/5 |

L 型双传送带场景下，4 自由度机械臂 + 平行夹爪完成 **抓取 → 抬起 → 搬运 → 放置 → 回位**。

- **phase 1-2（悬停 / 对准）**：强化学习（PPO），观测 23 维、动作 6 维
- **phase 3-4（下压 / 自动闭合 / 抬起）**：强化学习（接触密集，最需要学）
- **phase 5-6（搬运 / 放置 / 回位）**：**解析轨迹**（纯运动学，脚本即可，落点误差 1.2~2.0 mm）

> 设计判断：学习负责"接触"，规划负责"几何"。
> 搬运/放置是已知模型的轨迹生成问题，用 IK 直接解比 RL 试错划算得多。

---

## 📊 当前实测指标

| 环节 | 实现 | 指标 |
|---|---|---|
| phase 1-2 到达 + 对准 | RL | 成功率 **100%**，平均 12 步收敛 |
| phase 3-4 抓取（第 2-3 档，bias ±0.4~0.6%） | RL | 成功率 **100%**（位置 × 偏差网格评测） |
| phase 3-4 抓取（第 4 档，bias ±0.8%、dxy 4 mm） | RL | 成功率 **89%** |
| phase 3-4 抓取（第 5 档，bias ±1%、dxy 3 mm、整条带） | RL | 成功率 **62%** |
| 抓取（脚本 IK，零偏差） | 脚本 | **100%** |
| 全流程 抓→搬→放→回 | 脚本 | **14/14 组合成功，落点误差 1.2~2.0 mm，全程 12~20 s** |
| 连续抓取（10 轮，两模型 + 脚本搬运） | RL+脚本 | **10/10，平均落点 1.6 mm，平均 10.1 s** |
| 连续抓取（纯脚本 IK，10 轮） | 脚本 | 10/10，平均落点 1.7 mm，平均 15.1 s |
| 视觉定位（birdeye + 颜色检测） | 视觉 | 中位 **1.09 mm**，最大 1.84 mm |
| 视觉引导抓取（5 轮） | 视觉+脚本 | **5/5，落点 2.2 mm** |
| 回位残差 | 脚本 | **19~20 mrad** |
| **动态跟随（0.20 m/s）** | RL（7 维动作，含学习 lead） | **5/5，窗口内误差中位 10 mm，学到 lead 6.8 mm** |
| **拦截抓取（0.10/0.20/0.30 m/s）** | 脚本拦截 | **4/4 / 4/4 / 4/4** |

---

## 📁 目录结构

```
arm/
├─ envs/                     # 环境（被所有脚本 import）
│  ├─ arm_env.py             # phase 1-2：IK 基准 + RL 残差，23/25 维观测、6/7 维动作
│  ├─ arm_grasp.py           # phase 3-4：下压 / 闭合 / 抬起（含指垫高度闭环）
│  └─ belts.py               # 传送带驱动（速度伺服 / 运动学两种模式）
├─ assets/models/            # 场景 XML（训练场景 + 视觉场景）
├─ vision/                   # 标定 / 颜色检测 / 卡尔曼 / 采集线程
├─ lib/                      # 库模块（脚本 import 用，不直接运行）
│  ├─ callbacks.py           # Phase2Curriculum（9 档）+ PhaseDiag
│  ├─ stage_curriculum.py    # 通用课程基类（探针 / 门槛 / 平台期）
│  ├─ fine_curriculum.py     # FineCurriculum（12 档精调，legacy 用）
│  ├─ probe_points.py        # 均匀网格采样
│  ├─ probe_guard.py         # ProbeBestGuard：只在探针创新高时保存
│  ├─ logging_utils.py       # CSVLogger / ProbeCSV
│  ├─ belt_track.py          # 匀速目标卡尔曼跟踪 + 到达时间预测
│  └─ vision_locator.py      # birdeye 渲染 -> 颜色检测 -> 世界坐标
├─ legacy/                   # 历史脚本（保留可复现，不再是主路径）
│  ├─ train_fine.py / test_fine.py
│  ├─ scripted_grasp.py / scripted_place.py
│  └─ eval_window.py / eval_lead30.py
├─ train_phase12.py          # 训练：phase 1-2（model1.zip）
├─ train_grasp.py            # 训练：phase 3-4（model2.zip）
├─ train_follow.py           # 训练：动态跟随（follow_best.zip，7 维动作含学习 lead）
├─ show.py                   # 脚本版全流程（单次）
├─ demo.py                   # 静态快照流水线：model1 -> model2 -> 脚本搬运
├─ follow_demo.py            # 动态跟随演示（方块在带上移动）
├─ test.py / eval_follow.py / eval_lead.py
├─ saves/                    # 模型：model1 / model2 / follow_best（其余在 saves/_old）
└─ logs/                     # 训练日志 csv
```

运行约定：所有入口脚本都从 **arm/** 目录下运行（`envs/`、`lib/`、`vision/` 靠工作目录解析）。

---

## 🚀 快速开始

```powershell
cd D:\programming\python\mujoco_xml\arm
```

### 1. 看完整流程（推荐先跑这个）

```powershell
python show.py                      # 默认方块 (-0.45, 0.62)，落点 (0.65, -0.45)
python show.py -x -0.6 -y 0.7       # 换方块位置
python show.py --drop 0.6 -0.5      # 换落点
python show.py --speed 0.5          # 窗口回放慢放
python show.py --no-window          # 不开窗口，只打印（能看到每段的力/指垫高/耗时）
```

控制台会逐段输出：

```
[4 抬起] 抬起 60 mm   ee=[-0.448 0.618 0.433] pad=0.392 力=1.94/1.93 N 方块偏移=[ 0. -0.001 -0.016] | t=+ 3.8s
[5 搬运] 中途         ee=[0.516 0.559 0.489] pad=0.449 力=1.93/1.94 N 方块偏移=[-0.001 -0. -0.025] | t=+ 8.3s
[7 释放] 方块落点 [ 0.649 -0.449  0.375] | 落点误差 1.7 mm
[8 回位] 关节残差 19 mrad
```

### 2. 连续抓取演示（两个 RL 模型 + 脚本搬运）

```powershell
python demo.py                          # 开窗口，默认 20 轮
python demo.py --no-window --cycles 10 --seed 4   # 无窗口，出统计
python demo.py --vision                 # 方块位置改用相机检测
python demo.py --scripted               # 退化为纯脚本 IK（不加载模型，可用更宽的方块范围）
python demo.py --stage 3                # 抓取环境用第几档课程设定（默认 3：bias ±0.6%）
```

每个循环：

| 步骤 | 谁来做 |
|---|---|
| 悬停 + 对准 + 张开夹爪 | **`saves/model1.zip`**（phase 1-2 策略） |
| 下压 + 自动闭合 + 抬起 | **`saves/model2.zip`**（phase 3-4 策略） |
| 搬运 + 放置 + 回位 | 脚本 IK（`show.transfer_and_place` / `return_home`） |
| 回位后 | 重新随机方块位置，进入下一轮 |

两个环境的交接是把 `ArmEnv` 的 `qpos/qvel` 直接复制给 `ArmGraspEnv`（同一份 model），
再把 `z_start / z_cmd / ramp_t / phase` 等字段重置到"刚进入 phase 3"的状态。

实测（seed=4，10 轮）：

```
成功 10/10（100%） | 抓取失败 0 次 | 平均落点误差 1.6 mm（最大 3.4） | 平均耗时 10.1 s
```

**注意方块随机范围**：RL 只在训练覆盖的 `x ∈ (−0.475, 0.225)`、`y ∈ (0.475, 0.825)` 内可靠，
demo 默认用这个范围；`--scripted` 模式才用更宽的 `x ∈ (−0.75, −0.25)`。

### 2.5 动态跟随演示（方块在传送带上移动）

```powershell
python follow_demo.py                      # 默认 0.20 m/s，开窗口
python follow_demo.py --speed 0.12         # 换带速
python follow_demo.py --headless --episodes 10   # 只统计
```

策略是 **7 维动作**：前 6 维是关节残差 + 夹爪，第 7 维是它自己学出来的
**提前量 lead**（米，裁剪 ±60 mm），直接加到 IK 目标上。

实测（0.20 m/s，5 局）：

| 指标 | 数值 |
|---|---|
| 成功率（窗口内 dxy<15 mm 保持 0.1 s） | **5/5** |
| 窗口内跟踪误差中位 | **10.0 mm**（5.8~12.7） |
| 策略学到的 lead | **6.8 mm**（解析参考 0.3 s×v = 60 mm） |

### 3. 训练

```powershell
python train_phase12.py --steps 2000000      # phase 1-2
python legacy/train_fine.py --steps 1000000         # phase 2 精调
python train_grasp.py --steps 800000         # phase 3-4（从 START_STAGE 指定的档位开始）
```

训练脚本里的 `START_STAGE` 决定从第几档课程开始（当前 `train_grasp.py:START_STAGE = 3`）。

### 4. 测试

```powershell
python test.py --headless 40                 # phase 1-2 成功率
python legacy/test_fine.py --headless 20            # phase 2 精调
```

---

## 🔬 关键设计与踩坑记录

### 1. IK 是解析解，0 次迭代

`ArmEnv._ik_target_q` 用余弦定理直接解两连杆 + 腕部补偿 + roll 一次测量修正：

| 指标 | 数值 |
|---|---|
| 静态位置误差 | **0.02~0.16 mm** |
| 加重力前馈 vs 不加 | **0.33 mm vs 37.4 mm** |
| 全带可达性（8×4 网格） | 位置误差 0 mm、`angle1`=1.000、关节余量 ≥0.45 rad |

所以 `ctrl[:5] = q_IK + qfrc_bias/kp + action × ik_scale`：IK 负责"到哪"，RL 只学 **±几毫米**的残差。

### 2. 残差尺度 `ik_scale` 必须给够

`_residual_scale_for(bias) = clip(6×bias, 0.02, 0.07)`。

穷举实验：bias ±1% 时需要的补偿，在 `3×bias`（0.03）下会落在动作**边界**（wrist 动作 −1.0 打满），策略几乎学不会；
放大到 `6×bias`（0.06）后，补偿落在动作中段（−0.5），固定偏差训练成功率 **0% → 88%**。

### 3. 训练偏差要"偏难采样"，但不能全难

- 纯 `uniform(-b, +b)`：一半以上是简单样本 → 策略学成"别动" → **+1% 那一侧永远 0%**；
- 只采 `[0.5b, b]`：难侧会了，但 **bias≈0 时过度修正**（第 1 档 0 偏差处只有 55%）；
- **现在：50% 难侧 + 50% 全范围**（`bias_hard_frac=0.5`），实测 |bias| 均值 0.61%，<0.5% 占 26%。

### 4. 探针必须"均匀铺点 + 覆盖偏差"，不能用随机种子

- 随机 reset 每次抽到的位置/偏差都不同，同一策略两次探针能差 **±4%**，课程判据被噪声主导；
- 现在用 **位置 × 偏差 网格**（`probe_cases`）：20 个均匀位置 × 5 档偏差 = 100 局，**完全可复现**；
- 训练时的出生点也用 **10×10 网格轮询 + ±1/4 格抖动**（`use_grid_spawn`），保证远端/边角被采到。

> 这个改动暴露了真相：某模型第 5 档"随机探针 74%"，网格评测只有 **60%**——随机抽样漏掉了困难区域。

### 5. MuJoCo 正则化摩擦会"蠕滑"（本项目最重要的发现）

**现象**：夹住后抬升，方块会匀速往下滑，每抬 1 cm 滑 0.44 mm；抬超过 10 cm 就掉。

**不是**"抬得越高夹力越小"——接触法向力全程 1.2 N、方向纯水平（法向 z 分量 = 0），
**夹力下降是方块滑出去之后接触面积变小的结果**。

**根因**：MuJoCo 的摩擦是**正则化的软约束**——每步要先产生滑移才能建立摩擦力，所以"受力就必然缓慢滑动"。
文献里明确记录：

- [MuJoCo Issue #3328](https://github.com/google-deepmind/mujoco/issues/3328)：*Regularized friction never sticks*，被夹物体在 20~95 倍库仑裕度下仍以 50~2300 µm/s 穿出夹爪；
- [alloy `cloth-friction-creep`](https://github.com/argonrobotics-ai/alloy/blob/2dd548c9bcbac5b42f0783c1352ccef47faa096d/docs/known_gaps/cloth-friction-creep.md)：蠕滑速度随载荷比增大（1.34→6.82 mm/s），**与步长无关**。

**实测对照**（抬升 12 cm 期间的下滑量）：

| 接触 `solref` | 每 cm 抬升下滑 | 夹持力 |
|---|---|---|
| 0.02（默认，软） | **0.44 mm/cm** | 1.53 → 0.87 N（滑出后衰减） |
| **0.004（本项目采用）** | **−0.05 mm/cm** | 1.63 → 1.62 N（稳定） |
| 0.002（过硬） | 6.66 mm/cm | 闭合过程失稳，方块弹飞 |

所以 `assets/models/train_scene.xml` 里指垫与方块统一设成：

```xml
solref="0.004 1" solimp="0.95 0.99 0.001"
```

**真实世界会不会这样**：刚性接触在 μN 裕度内不会滑；橡胶指垫有粘弹性蠕变，但量级是 µm/min。工业上靠**力控 + 滑移检测**，不靠"夹死"。

### 6. 夹爪碰带面：按力度罚，不再当失败

真实工况里夹爪贴到带面很常见（带面不平、方块矮、下压到位），没必要视为失败。
`envs/arm_grasp.py` 现在：

| 参数 | 值 | 含义 |
|---|---|---|
| `BELT_K` | 0.05 | 每牛顿 −0.05/步 |
| `BELT_F_CAP` | 20 N | 力度罚封顶（−1.0/步） |
| `BELT_HARD_N` | 6 N | 超过算"大力撞击" |
| `BELT_HARD_PEN` | 1.0 | 大力撞击额外扣 1.0 |
| `belt_blocks_depth` | False | True = 恢复"碰带面就不算到位"的旧行为 |

实测（人为把目标压到带面以下）：`belt_force` 115 N 时每步约 −2.0（封顶），
而 1 N 轻触几乎不罚。`info` 里也带 `belt_force`，可统计撞击强度分布。

### 7. 闭合时机与夹持力

| 参数 | 值 | 原因 |
|---|---|---|
| `CLOSE_RATE` | 0.0012/步 | 太快会把方块**推走**（峰值力 > 带面摩擦 1.18 N） |
| `F_MIN`（判定已接触） | 0.20 N | 只用来确认两侧都碰到 |
| `F_CARRY`（抬升前） | **1.20 N** | 实测 0.2 N 时搬运 17% 就脱手，1.2 N 全程不掉 |
| 闭合期间指垫高度 | 闭环维持 0.358 | 否则臂下沉 7 mm，指垫下缘把方块"撬"起来，抬起后又落下（视觉上就是"下移 1/3 方块"） |

### 8. 指垫长度决定了夹持位置

| 量 | 数值 |
|---|---|
| 指垫 | **8 cm（竖直）× 2 cm（厚）× 4 cm（宽）** |
| 方块 | 5 cm，底面贴带面（z=0.350） |
| 指垫能到的最低 | 0.351（再低撞带面） |
| 于是夹持中心 | 0.391 |
| 方块重心 | 0.375 → **力臂 1.6~2.1 cm** |

`ee_site` 在**指垫中心**（不是下缘）。这就是"为什么夹不住得更深"的几何约束：
想要夹在重心高度，得让指垫下缘到 0.335，会穿过带面。真正解法是**换更高的物体**（5×5×10）或给指垫加托边。

### 9. 搬运轨迹

| 规则 | 原因 |
|---|---|
| 先竖直抬升，再横移 | 低空直线会擦到带面（实测 17% 进度处就蹭 `beltA_surface`） |
| 转移高度 ≥ 0.50 m | 保证**方块底面**离带面 > 4 cm，否则横移时方块被带面刮掉 |
| 中间点走"两带之间的 45°"方向 | 走最短角度会在起止方位接近 180° 时绕到手臂后方，方块被甩飞（实测飞到 (8,−6) m） |
| 夹住后 **冻结 tool_roll** | roll 对齐会持续"搓"方块侧面，把它带下去 |
| 运动时长 = 距离 / 0.28 m/s | 原来写死秒数 + 4 s"到位收敛"，看起来一顿一顿 |

### 10. 奖励量级三次调整

| 版本 | 整局回报 | 问题 |
|---|---|---|
| 初版 | **−1113** | 稠密惩罚 `-2.0/mm` × 150 步 ≈ −2400 |
| 第二版 | **+243** | 抬升奖励每步按绝对高度给分（30 步 × +10） |
| **现在** | **+28**（−50~+80） | 抬升改**增量**奖励、成功 +50、跟踪惩罚 1 cm 封顶 |

### 11. 探针日志曾每步写一行

`last_probe_rate` 初始为 `nan`，而 `nan != nan` 恒真 → 第一次探针前**每步都写一行**（3 万行）。
现在跳过 `nan`，只在探针结果或档位变化时写。

---

## 👁️ 视觉定位（`vision_locator.py`）

把"上帝视角的方块真值"换成"相机看到的方块位置"：

```powershell
python lib/vision_locator.py               # 自检：5 个已知位置的定位误差
python demo.py --no-window --cycles 5 --vision   # 用视觉定位做抓取
python demo.py --vision --frames 5       # 多帧中位数（真机才有用）
```

实现：`mujoco.Renderer` 用 `birdeye` 相机离屏渲染 → `vision.ColorDetector`（HSV 阈值 + 连通域）
→ 单应矩阵映射到世界坐标（`vision/calib.npz`）。

| 指标 | 实测 |
|---|---|
| 单帧定位误差 | 中位 **1.09 mm**，最大 1.84 mm |
| 视觉引导抓取的落点误差 | **2.2 mm**（纯真值引导是 1.7 mm） |
| 视觉引导成功率 | **5/5** |

两个坑：

1. **场景里有一块 ~2100 px 的红色区域**，方块只有 ~450 px。不过滤会稳定误检到那个假目标
   （定位误差 800+ mm），现在按面积区间 `[150, 1200]` 过滤；
2. **仿真里多帧平均没用**：渲染是确定性的，同一状态渲染 5 帧完全一样（实测 1 帧与 5 帧中位数差 0.0000 mm）。
   多帧中位数是给真实相机抗遮挡/反光用的（`--frames`），仿真里误差主要来自单应标定的系统偏差。

`assets/models/train_scene.xml` 已补上 `birdeye` 相机（与 `assets/models/vision_scene.xml` 一致），所以训练/演示场景都能出图。

## 🔁 复现清单（每条命令对应上面的一个数字）

在 `arm/` 目录下执行：

| 想复现 | 命令 | 预期 |
|---|---|---|
| 单次全流程 | `python show.py --no-window` | 落点误差 ~1.7 mm，回位 19 mrad |
| 连续抓取 10 轮（RL） | `python demo.py --no-window --cycles 10 --seed 4` | 10/10，平均 1.6 mm，10.1 s |
| 连续抓取 + 视觉 | `python demo.py --no-window --cycles 5 --vision` | 5/5，定位 ~0.4 mm（偶发 8 mm 离群） |
| 视觉定位自检 | `python lib/vision_locator.py` | 中位误差 1.09 mm |
| 抓取能力表 | `python ../tools/arm_tools/arm_capability.py saves/phase3_best.zip` | 档 2-3 100%、档 4 89%、档 5 62% |
| 全流程稳健性 | `python ../tools/arm_tools/arm_robust_sweep.py` | 14/14 |
| 夹持蠕滑 | `python ../tools/arm_tools/arm_creep_test.py` | 默认 0.44 mm/cm，调硬后 ~0 |

训练（从零）：

```powershell
python train_phase12.py --steps 2000000
python train_grasp.py   --steps 900000     # START_STAGE = 0 时跑完整 5 档课程
```

## 🏃 动态抓取（跟随 + 拦截）

### 结论

| 模式 | 可用带速 | 窗口内误差 | 说明 |
|---|---|---|---|
| 纯 IK 跟随（零残差） | 0.10 | 20.6 mm | 伺服滞后 τ·v |
| 纯 IK 跟随 | 0.15 | 31.6 mm | 超出指垫窗口 |
| **RL 跟随（7 维，学 lead）** | **0.20** | **10 mm** | 5/5 成功 |
| **拦截抓取（脚本）** | **0.10~0.30** | 4/4 | 方块自己飞进夹爪 |

### 拦截抓取修掉的三处根因（0.2 m/s 能不能抓，全看这三条）

| # | 问题 | 现象 | 修法 |
|---|---|---|---|
| 1 | 带面摩擦 μ=1.3 > 1 | 方块被带面**掀翻**（z 从 0.375 抬到 0.385，接触点 4→2） | μ 改 **0.5**（真实纸箱/塑料带 0.4~0.6） |
| 2 | 夹爪沿**输送方向**开合 | 方块迎面撞在指垫上（首次接触就是 `finger_R`） | 腕部 roll +90°，开口横跨输送方向 |
| 3 | 指垫开口只有 40 mm | 比 50 mm 方块还窄 | 指关节行程 0.03 → **0.045**，开口 130 mm |

另外两条判据陷阱：

* **回合长度**必须按带速算：`max_steps = 0.25/v + 2 s`，否则方块还没到抓取窗口回合就结束了；
* **判据与目标分离**：控制目标可以带前馈 lead，但成功判据必须对**方块真实位置**，
  否则 lead 越大判据越难满足。

### 训练脚本

```powershell
python train_follow.py --steps 1500000 --envs 16   # 带速课程 0.05->0.20，按成功率升档
python eval_follow.py                             # 各带速成功率
python eval_lead.py                               # 看学到的 lead 值
```

训练中的两个坑：

* **灾难性遗忘**：最后一档曾从 100% 掉到 0%。修法 = 按探针**保存最优模型**
  （`saves/follow_best.zip`）+ 升到末档时学习率 3e-4 → 1e-4；
* **成功判据不能只有 dxy**：方块总会从臂端下方路过，空策略也能 100%。
  必须加**抓取窗口**（|cube_x − pick_x| < 0.10）与 **dwell**（连续 10 帧）。

### 已知限制

「跟随 → 直接下压夹取」的端到端串联还没打通：腕部转 90° 后指垫长边沿 y，
合拢时内表面几乎贴着方块，闭合被接触拖慢（实测指垫 15 mm 走了 1.3 s），
0.2 m/s 下方块会在合拢前通过。可行的两条路是「跟随」与「拦截」分开做，
中间用「手臂提前 0.25 m 到位」过渡——这是下一步工作。

## 🛒 传送带与卡尔曼跟踪

### 现状：外力速度伺服（有已知偏差）

`envs/belts.py` 用的是社区通行做法——对接触的自由刚体施加外力：

```
F = m · clip(gain·(v_belt − v), ±40) · d
```

### 为什么设定速度 ≠ 实际速度

因为伺服只有**力**，而方块脚下有**静摩擦**（μN = 1.3 × 1.18 ≈ 1.53 N）：

| 设定带速 | 伺服力（v=0 时） | 结果 |
|---|---|---|
| 0.03 | 0.72 N < μN | **推不动**（实测 0.002） |
| 0.05 | 1.20 N < μN | 几乎不动（实测 0.008） |
| 0.10 | 2.40 N > μN | 能动，但稳态是"伺服力 = 摩擦力"的点（实测 0.087） |
| 0.15 | 3.60 N > μN | 实测 0.142 |

也就是说：**低速时推不过静摩擦，高速时停在力平衡点**，两个都不是设定值。
这是"用外力模拟皮带"的固有缺陷，不是参数没调好。

### 试过的两种"强制"方案（都失败，留档）

| 方案 | 结果 |
|---|---|
| **保留摩擦 + 每步把方块速度重置为带速** | 每步被摩擦吃掉 25 mm/s（`μg·dt = 12.75×0.002`），实测仍偏低：0.03→0.020、0.05→0.035 |
| 同上但预补偿 `+μg·dt` | 反过来过冲：0.03→0.039、0.05→0.068 |
| **光滑带面 + 每步赋速 / 给初速** | 速度确实精确，但方块被弹飞：z 冲到 3~958 m（对外部改写速度的无摩擦接触，求解器会注入能量） |

### 实用折中：查表标定

既然偏差与设定速度强相关，直接用实测表反查：

```python
from envs.belts import belt_speed_for
env.set_belt_speed(belt_speed_for(0.10))     # 想要方块 0.10 m/s
```

实测残差约 **7%**（想要 0.10 → 实测 0.107；想要 0.14 → 0.145），比直接设定好得多。

### 立方体速度：卡尔曼跟踪（`belt_track.py`）

无论带面用哪种驱动，**估速都应该用滤波器而不是名义值**：

```python
trk = BeltTracker()                 # 复用 vision/tracker.py 的 4 状态 KF
trk.update(xy_measured, t)          # 视觉每帧
xy = trk.predict(t + 0.05)          # 遮挡时纯预测
t_arr = trk.arrive_time(x_pick, t)  # 预测何时进入抓取区
```

实测（匀速 0.10 m/s、30 Hz、2 mm 测量噪声）：

| 指标 | 结果 |
|---|---|
| vx 收敛到 ±5 mm/s | **0.40 s** |
| 到达时间预测误差（稳定后） | **±10~30 ms**（0.10 m/s 下约 ±3 mm） |
| 遮挡 0.2 s 的纯预测误差 | **−0.94 mm** |

加速段本身很短（μ=1.3 时 a≈12.7 m/s²，0→0.15 m/s 只需 **14 ms / 1.3 mm**），
对卡尔曼来说不足一帧，可以直接用 `v=v_belt` 初始化。

## 🎛️ 动作 / 观测

| 维度 | 动作含义 | 说明 |
|---|---|---|
| 0 | yaw 底座 | `ctrl = q_IK + action × ik_scale` |
| 1 | shoulder | 同上 |
| 2 | elbow | 同上 |
| 3 | wrist | 同上 |
| 4 | **tool_roll** | 让指垫与方块棱边平行 |
| 5 | **夹爪开合** | `ctrl[5]=+grip`、`ctrl[6]=-grip`（7 个执行器） |

观测 23 维：4 关节角/速度、roll、两指位置、指尖位置、目标相对位置、夹爪朝向向量等。

---

## 📦 模型产物约定

| 文件 | 来源 | 说明 |
|---|---|---|
| **`saves/model1.zip`** | `train_phase12.py` | **phase 1-2 策略**（demo 第 1 个模型，悬停+对准+张开） |
| **`saves/model2.zip`** | `ProbeBestGuard`（`train_grasp.py`） | **phase 3-4 最佳策略**（demo 第 2 个模型，下压+闭合+抬起） |
| `saves/model2_last.zip` | `train_grasp.py --save` | 本轮最后一版（通常劣于 best，不入库） |

两个模型都**入库**（`saves/` 其余内容被 `.gitignore` 排除）。

`ProbeBestGuard` 是必须的：实测把 70% 的模型放在第 5 档续训 30 万步会掉到 43%，
无条件覆盖保存会永久丢掉好模型。

---|---|---|
| `saves/model1.zip` | `train_phase12.py` | phase 1-2 |
| `saves/phase2_fine_newest.zip` | `legacy/train_fine.py` | phase 2 精调 |
| `saves/phase3_run.zip` | `train_grasp.py --save` | 本轮训练产物（每次覆盖） |
| `saves/model2.zip` | `ProbeBestGuard` | **只在固定种子探针创新高时保存** |

`ProbeBestGuard` 是必须的：实测把 70% 的模型放在第 5 档续训 30 万步会掉到 43%，
无条件覆盖保存会永久丢掉好模型。

---

## 🧪 诊断工具（`../tools/arm_tools/`）

| 工具 | 用途 |
|---|---|
| `../tools/arm_tools/arm_capability.py` | 分档 × 偏差的能力表 |
| `../tools/arm_tools/arm_robust_sweep.py` | 14 组位置/落点的全流程稳健性扫描 |
| `../tools/arm_tools/arm_creep_test.py` | 静止夹持蠕滑量化（对比接触刚度） |
| `../tools/arm_tools/arm_diag_transfer.py` | 抬升下沉量 vs 闭合阈值、转移途中的外来接触 |
| `../tools/arm_tools/arm_reach_scan.py` | 全带 IK 可达性扫描（位置误差/工具竖直/关节余量） |
| `../tools/arm_tools/arm_probe100.py` | 100 局复现课程探针并细分失败原因 |
| `../tools/arm_tools/arm_stage3_metrics2.py` | 单档各判据的达到程度（中位/P90/最大/通过率） |

---

## ❗ 已知问题 / TODO

| 项 | 状态 |
|---|---|
| phase 5-6 用 RL | **不做**：无接触、解析可得，落点已 1.2~2.0 mm |
| 抓取第 5 档（bias ±1%、dxy 3 mm、整条带） | 实测 **62%**，+1% 偏差侧最弱 |
| 指垫 8 cm vs 方块 5 cm 的力臂 | 未解决（结构化限制），建议换 5×5×10 物体验证 |
| 滑移检测 + 重夹 | 未做（下一步优先，属真正的接触研究点） |
| 扰动鲁棒性（初始偏移/偏转/带面震动） | 未测 |
| 多物体泛化（圆柱、不同质量） | 未做 |
| 视觉闭环 | 标定已完成（0.56 mm 往返、0.94 mm 定位），YOLO 权重未训 |

---

## 📚 参考

- MuJoCo 文档：接触参数 `solref` / `solimp`（软约束）
- [MuJoCo Issue #3328](https://github.com/google-deepmind/mujoco/issues/3328)：正则化摩擦导致蠕滑
- [alloy known_gaps/cloth-friction-creep](https://github.com/argonrobotics-ai/alloy/blob/2dd548c9bcbac5b42f0783c1352ccef47faa096d/docs/known_gaps/cloth-friction-creep.md)：蠕滑速度随载荷比变化
