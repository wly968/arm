"""精调/抓取课程的通用控制器：按确定性探针成功率升档。

设计（与 Phase2Curriculum 一致）
    - 每档至少练 min_steps 步，且距上次探针 >= probe_every 步才允许再考；
    - 探针用确定性策略跑 probe_episodes 局，成功率 >= success_threshold 记一次达标；
    - 连续 confirm_passes 次达标才升档；
    - 最后一档：成功率 >= target_rate 或连续 plateau_window 次落在 plateau_tol 带内 -> 保存并停止。

差别只在 `_apply_stage(stage)`：由子类决定把 stage 写到环境哪里。
"""
import os

from stable_baselines3.common.callbacks import BaseCallback


class StageCurriculum(BaseCallback):
    """通用「按成功率升档」课程基类。

    子类必须实现
    ------------
    STAGES : list[tuple]      —— 每档参数
    _apply_stage(stage)       —— 训练环境批量写入（用 self.training_env.env_method）
    _apply_probe(env, stage)  —— 探针环境写入（直接调 env 方法）
    """

    STAGES = []

    def __init__(self, probe_env_fn, success_threshold=0.80, probe_episodes=100,
                 min_steps=100_000, probe_every=100_000, confirm_passes=2,
                 target_rate=0.99, plateau_window=8, plateau_tol=0.03,
                 probe_seed=10_000,
                 save_path="saves/model.zip", clear_best_on_advance=True,
                 best_model_path="saves/best_model.zip", start_idx=0, verbose=1):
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
        self._rates = []
        self._started = False
        self.last_probe_rate = float("nan")
        self.finished_reason = ""

    # ---------- 子类接口 ----------
    def _apply_stage(self, stage):
        raise NotImplementedError

    def _apply_probe(self, env, stage):
        raise NotImplementedError

    # ---------- 内部 ----------
    def _stages(self):
        return [tuple(s) for s in self.STAGES]

    def _apply(self, stage):
        self._apply_stage(stage)
        if self.verbose:
            print(f"[{self.__class__.__name__}] 第 {self.idx + 1}/{len(self._stages())} 档 | {stage}")

    def _probe(self, stage):
        if self._probe_env is None:
            self._probe_env = self.probe_env_fn()
        e = self._probe_env
        self._apply_probe(e, stage)
        ok = 0
        # 位置 × 偏差 的固定网格：同一档位对所有模型完全一致，可复现
        cases = e.probe_cases(self.probe_episodes) if hasattr(e, "probe_cases") else None
        for i in range(self.probe_episodes):
            opt = cases[i] if cases is not None else None
            obs, _ = e.reset(option=opt)
            for _ in range(e.max_steps + 10):
                action, _ = self.model.predict(obs, deterministic=True)
                obs, _, term, trunc, info = e.step(action)
                if term or trunc:
                    ok += int(bool(info.get("success")))
                    break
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
                    print(f"[{self.__class__.__name__}] 已删除上一档 best_model")
            except OSError:
                pass

    def _finish(self, reason):
        path = os.path.abspath(self.save_path)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.model.save(path)
        self.finished_reason = reason
        print(f"[{self.__class__.__name__}] 最后一档 {reason}"
              f"（成功率 {self.last_probe_rate:.1%}），已保存 {os.path.relpath(path)}，停止训练")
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
            self._pass_streak = self._pass_streak + 1 if rate >= self.success_threshold else 0
            if self.verbose:
                print(f"[{self.__class__.__name__}] 第 {self.idx + 1} 档探测：成功率 {rate:.0%}"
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
                print(f"[{self.__class__.__name__}] 升档")
                if self.clear_best_on_advance:
                    self._clear_best()
        return True
