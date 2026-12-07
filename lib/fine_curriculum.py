"""给 callbacks.py 增加 FineCurriculum（精调课程，逐项收紧四个判据 + IK 偏差）。

阶梯设计：每档只动**一个**标准，bias 作为背景难度小幅递增。

    档  bitmap: (bias, dist, angle1, angle2, still)      本档动的是
    1          (0.004, 0.010, 0.990, 0.980, 0)   起步，纯 IK 就能过
    2          (0.006, 0.006, 0.990, 0.980, 0)   dist
    3          (0.008, 0.006, 0.995, 0.980, 0)   angle1
    4          (0.010, 0.006, 0.995, 0.992, 0)   angle2
    5          (0.012, 0.006, 0.995, 0.992, 2)   still（dwell 2 帧）
    6          (0.015, 0.004, 0.995, 0.995, 2)   dist + angle2 收紧
    7          (0.020, 0.002, 0.997, 0.997, 4)   抓取级收尾
"""
import os

from stable_baselines3.common.callbacks import BaseCallback


class FineCurriculum(BaseCallback):
    """精调课程：连续两次探针 >= 80% 才进入下一档。

    与 Phase2Curriculum 同一套门控逻辑，区别只在：
      * 判据是四元组 (dist, angle1, angle2, still) + IK 偏差 bias；
      * 通过 `_set_fine_stage` 一次性写入环境。
    """

    # (bias, dist, angle1, angle2, still)；12 档，每档只推进一小步
    #   bias   : ±0.4% → ±2.0%，每档 0.1~0.2 个百分点
    #   dist   : 10 → 2.5 mm，每档 0.5~1 mm
    #   angle1 : 0.990 → 0.997
    #   angle2 : 0.980 → 0.997
    #   still  : 0 → 5 帧（phase 2 只负责对准，稳交给 phase 3）
    SCHEDULE = [
        (0.001, 0.0100, 0.990, 0.980, 0),
        (0.002, 0.0090, 0.990, 0.980, 0),
        (0.003, 0.0080, 0.991, 0.980, 0),
        (0.004, 0.0070, 0.992, 0.980, 0),
        (0.005, 0.0060, 0.993, 0.982, 2),
        (0.006, 0.0055, 0.994, 0.985, 2),
        (0.007, 0.0050, 0.995, 0.988, 3),
        (0.008, 0.0045, 0.995, 0.991, 3),
        (0.0085, 0.0040, 0.996, 0.993, 4),
        (0.009, 0.0035, 0.996, 0.995, 4),
        (0.0095, 0.0030, 0.997, 0.996, 5),
        (0.010, 0.0025, 0.997, 0.997, 5),
    ]

    def __init__(self, probe_env_fn, success_threshold=0.80, probe_episodes=100,
                 min_steps=100_000, probe_every=100_000, confirm_passes=2,
                 target_rate=0.99, plateau_window=8, plateau_tol=0.03,
                 save_path=os.path.join("saves", "phase2_fine_newest.zip"),
                 clear_best_on_advance=True,
                 best_model_path=os.path.join("saves", "best_model.zip"),
                 start_idx=0, probe_seed=10_000, verbose=1):
        super().__init__(verbose=verbose)
        self.probe_env_fn = probe_env_fn
        self.success_threshold = float(success_threshold)
        self.probe_episodes = int(probe_episodes)
        self.min_steps = int(min_steps)
        self.probe_every = int(probe_every)
        self.confirm_passes = int(confirm_passes)
        self.target_rate = float(target_rate)
        self.plateau_window = int(plateau_window)
        self.plateau_tol = float(plateau_tol)
        self.probe_seed = int(probe_seed)
        self.save_path = save_path
        self.clear_best_on_advance = bool(clear_best_on_advance)
        self.best_model_path = best_model_path

        self.idx = int(start_idx)
        self.stage_start = 0
        self._last_probe = -10 ** 18
        self._pass_streak = 0
        self._probe_env = None
        self.last_probe_rate = float("nan")
        self._rates = []
        self._started = False
        self.finished_reason = ""

    # ---------- 内部 ----------
    def _stages(self):
        return [tuple(s) for s in self.SCHEDULE]

    def _apply(self, stage):
        bias, dist, a1, a2, still = stage
        self.training_env.env_method("_set_fine_stage", bias, dist, a1, a2, still, 1)
        if self.verbose:
            print(f"[fine-cur] 第 {self.idx + 1}/{len(self._stages())} 档 | "
                  f"bias ±{bias:.1%} dist {dist * 1000:.0f} mm "
                  f"angle1 {a1:.3f} angle2 {a2:.3f} still {still} 帧"
                  f" | 残差尺度 {min(0.04, max(0.02, 3.0 * bias)):.3f} rad")

    def _probe(self, stage):
        if self._probe_env is None:
            self._probe_env = self.probe_env_fn()
        e = self._probe_env
        e._set_fine_stage(*stage, 1)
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
        if len(self._rates) < self.plateau_window:
            return False
        recent = self._rates[-self.plateau_window:]
        return (max(recent) - min(recent)) <= self.plateau_tol

    def _clear_best(self):
        path = os.path.abspath(self.best_model_path)
        if os.path.exists(path):
            try:
                os.remove(path)
                if self.verbose:
                    print(f"[fine-cur] 已删除上一档 best_model")
            except OSError:
                pass

    def _finish(self, reason):
        path = os.path.abspath(self.save_path)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.model.save(path)
        self.finished_reason = reason
        print(f"[fine-cur] 最后一档 {reason}（成功率 {self.last_probe_rate:.1%}），"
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
        if (self.num_timesteps - self.stage_start >= self.min_steps
                and self.num_timesteps - self._last_probe >= self.probe_every):
            self._last_probe = self.num_timesteps
            rate = self._probe(stages[self.idx])
            self.last_probe_rate = rate
            ok = rate >= self.success_threshold
            self._pass_streak = self._pass_streak + 1 if ok else 0
            if self.verbose:
                print(f"[fine-cur] 第 {self.idx + 1} 档探测：成功率 {rate:.0%}"
                      f"（门槛 {self.success_threshold:.0%}，连续 {self._pass_streak}/"
                      f"{self.confirm_passes}）")
            if self.idx == last:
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
                print("[fine-cur] 升档")
                if self.clear_best_on_advance:
                    self._clear_best()
        return True
