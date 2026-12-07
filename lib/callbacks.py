"""训练回调：phase 1-2 的性能门控课程 + 阶段统计。

包含两个回调
------------
Phase2Curriculum
    确定性探针测当前档成功率；**连续 2 次 >= 80%** 才收紧判据。
    **最后一档**额外有两个收尾条件：
      * 成功率 >= target_rate（默认 99%）-> 保存模型并停止训练；
      * 成功率连续 plateau_window 次落在 plateau_tol 的窄带内
        （卡住了，再练也难提升）-> 同样保存并停止。
    每次升档还会删除上一档的 `best_model.zip`，因为 EvalCallback 的
    `best_mean_reward` 会跨档比较，而不同档位的奖励不可比。

PhaseDiag
    只打印**本窗口**的阶段分布（累计比例没有意义，看不出最近好坏）。

EvalCallback 的说明
-------------------
EvalCallback 没有"清空目录"的选项，所以由 Phase2Curriculum 在升档时
删掉 `saves/best_models/best_model.zip`，实现"每档重新评最佳"。
"""
import os
import time

from stable_baselines3.common.callbacks import BaseCallback


class Phase2Curriculum(BaseCallback):
    """按确定性成功率升档：连续达标才收紧 phase 1/2 的判据。

    stages 每档是 (dist, angle1, angle2)：
        dist   : 末端到「方块上方 15 cm」的距离阈值（米）
        angle1 : 末端前向与竖直方向的余弦相似度
        angle2 : 夹爪 y 轴与方块棱边的平行度（|cos|）
    """

    # 9 档，每档只推进一个指标、步长尽量小
    #   dist   : 50 → 30 mm，每档 2~3 mm
    #   angle1 : 0.900 → 0.975，分 4 段
    #   angle2 : 0.800 → 0.960，分 5 段
    SCHEDULE = [
        (0.050, 0.900, 0.800),
        (0.047, 0.900, 0.800),
        (0.044, 0.925, 0.800),
        (0.041, 0.945, 0.800),
        (0.038, 0.960, 0.800),
        (0.035, 0.970, 0.820),
        (0.033, 0.975, 0.870),
        (0.031, 0.975, 0.910),
        (0.030, 0.975, 0.960),
    ]

    def __init__(self, probe_env_fn, target_phase=2, min_steps=200_000,
                 success_threshold=0.80, probe_episodes=100, probe_every=100_000,
                 confirm_passes=2, start_idx=0, probe_seed=10_000,
                 target_rate=0.99, plateau_window=8, plateau_tol=0.03,
                 save_path=os.path.join("saves", "phase2_newest.zip"),
                 clear_best_on_advance=True,
                 best_model_path=os.path.join("saves", "best_models", "best_model.zip"),
                 verbose=1):
        """参数
        ----
        success_threshold : 升档门槛（默认 0.80 = 80%）
        probe_episodes    : 每次探针跑多少局（默认 100）
        target_rate       : 最后一档的"收工"成功率（默认 0.99）
        plateau_window    : 判断"卡住"需要连续多少次探针（默认 8）
        plateau_tol       : 这些探针之间 max-min 的容差（默认 0.03 = 3 个百分点）
        save_path         : 达标/卡住时模型存到哪
        clear_best_on_advance : 升档时删掉上一档的 best_model.zip
        """
        super().__init__(verbose=verbose)
        self.probe_env_fn = probe_env_fn
        self.target_phase = int(target_phase)
        self.min_steps = int(min_steps)
        self.success_threshold = float(success_threshold)
        self.probe_episodes = int(probe_episodes)
        self.probe_every = int(probe_every)
        self.confirm_passes = int(confirm_passes)
        self.probe_seed = int(probe_seed)
        self.target_rate = float(target_rate)
        self.plateau_window = int(plateau_window)
        self.plateau_tol = float(plateau_tol)
        self.save_path = save_path
        self.clear_best_on_advance = bool(clear_best_on_advance)
        self.best_model_path = best_model_path

        self.idx = int(start_idx)
        self.stage_start = 0
        self._last_probe = -10 ** 18
        self._pass_streak = 0
        self._probe_env = None
        self.last_probe_rate = float("nan")
        self._rates = []          # 最后一档的历史探针成功率
        self._started = False
        self.finished_reason = ""

    # ---------- 内部 ----------
    def _stages(self):
        return [tuple(s) for s in self.SCHEDULE]

    def _apply(self, stage):
        dist, angle1, angle2 = stage
        self.training_env.env_method("_set_dist", dist)
        self.training_env.env_method("_set_angle1", angle1)
        self.training_env.env_method("_set_angle2", angle2)
        if self.verbose:
            print(f"[curriculum] 第 {self.idx + 1}/{len(self._stages())} 档 | "
                  f"dist {dist:.3f} angle1 {angle1:.3f} angle2 {angle2:.3f}")

    def _probe(self, stage):
        """用确定性策略跑 probe_episodes 局，返回到达 target_phase 的比例。"""
        if self._probe_env is None:
            self._probe_env = self.probe_env_fn()
        e = self._probe_env
        e._set_dist(stage[0])
        e._set_angle1(stage[1])
        e._set_angle2(stage[2])
        ok = 0
        for i in range(self.probe_episodes):
            obs, _ = e.reset(seed=self.probe_seed + i)
            success = False
            for _ in range(e.max_steps + 10):
                action, _ = self.model.predict(obs, deterministic=True)
                obs, _, term, trunc, info = e.step(action)
                if term or trunc:
                    success = bool(info.get("success"))
                    break
            ok += int(success)
        return ok / max(1, self.probe_episodes)

    def _plateau(self):
        """最后一档的成功率是否已长时间卡在窄带内。"""
        if len(self._rates) < self.plateau_window:
            return False
        recent = self._rates[-self.plateau_window:]
        return (max(recent) - min(recent)) <= self.plateau_tol

    def _clear_best(self):
        """删除上一档的 best_model（EvalCallback 会跨档比较奖励）。"""
        path = os.path.abspath(self.best_model_path)
        if os.path.exists(path):
            try:
                os.remove(path)
                if self.verbose:
                    print(f"[curriculum] 已删除上一档 best_model：{os.path.relpath(path)}")
            except OSError as exc:
                print(f"[curriculum] 删除 best_model 失败：{exc}")

    def _finish(self, reason):
        """保存模型并请求结束训练。"""
        path = os.path.abspath(self.save_path)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.model.save(path)
        self.finished_reason = reason
        print(f"[curriculum] 最后一档 {reason}（成功率 {self.last_probe_rate:.1%}），"
              f"已保存 {os.path.relpath(path)}，停止训练")
        return False

    # ---------- 主循环 ----------
    def _on_step(self) -> bool:
        if not self._started:
            self._apply(self._stages()[self.idx])
            self.stage_start = self.num_timesteps
            self._started = True

        stages = self._stages()
        last = len(stages) - 1
        elapsed = self.num_timesteps - self.stage_start
        if (elapsed >= self.min_steps
                and self.num_timesteps - self._last_probe >= self.probe_every):
            self._last_probe = self.num_timesteps
            rate = self._probe(stages[self.idx])
            self.last_probe_rate = rate
            ok = rate >= self.success_threshold
            self._pass_streak = self._pass_streak + 1 if ok else 0
            if self.verbose:
                print(f"[curriculum] 第 {self.idx + 1} 档探测：确定性成功率 {rate:.0%}"
                      f"（门槛 {self.success_threshold:.0%}，连续 {self._pass_streak}/"
                      f"{self.confirm_passes}）")

            if self.idx == last:
                # 最后一档：达标 或 卡住，就保存并收工
                self._rates.append(rate)
                if rate >= self.target_rate:
                    return self._finish("达标")
                if self._plateau():
                    return self._finish("卡住")
                self._pass_streak = 0
            elif self._pass_streak >= self.confirm_passes:
                self.idx += 1
                self._apply(stages[self.idx])
                self.stage_start = self.num_timesteps
                self._pass_streak = 0
                self._rates = []
                if self.verbose:
                    print("[curriculum] 升档成功")
                if self.clear_best_on_advance:
                    self._clear_best()
        return True


class PhaseDiag(BaseCallback):
    """阶段分布诊断：只打印**本窗口**的分布（累计比例没有参考价值）。

    参数
    ----
    print_every_steps : 至少每多少训练步打印一次（默认 50000）
    min_interval_s    : 墙钟最短间隔（默认 10 s）
    """

    def __init__(self, print_every_steps=50_000, min_interval_s=10.0, verbose=1):
        super().__init__(verbose=verbose)
        self.print_every_steps = int(print_every_steps)
        self.min_interval_s = float(min_interval_s)
        self.window = {1: 0, 2: 0, 3: 0}
        self._last_steps = 0
        self._last_ts = time.time()

    def _on_step(self) -> bool:
        dones = self.locals.get("dones", None)
        infos = self.locals.get("infos", [])
        if dones is None:
            return True
        for done, info in zip(dones, infos):
            if not done:
                continue
            ph = int(info.get("final_phase", 1))
            self.window[ph] = self.window.get(ph, 0) + 1

        if (self.num_timesteps - self._last_steps >= self.print_every_steps
                and time.time() - self._last_ts >= self.min_interval_s):
            self._last_steps = self.num_timesteps
            self._last_ts = time.time()
            tot = sum(self.window.values())
            if tot == 0:
                return True
            print(f"[diag] 步 {self.num_timesteps // 1000}k | 本窗口 {tot} 局: "
                  f"phase1 {self.window[1] / tot:.0%} phase2 {self.window[2] / tot:.0%}")
            self.window = {1: 0, 2: 0, 3: 0}
        return True
