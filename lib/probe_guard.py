"""护栏回调：用固定种子探针定期评测，只在**变好**时保存。

为什么需要
    训练并不单调：我们实测把 70% 的模型放在第 5 档续训 300k 步后掉到 50%，
    而 `model.save()` 是无条件覆盖，于是好模型被坏模型顶掉、无法回滚。
    这个回调让"保存"变成"只在探针成功率创新高时保存"。

用法
    guard = ProbeBestGuard(
        probe_env_fn=lambda: ArmGraspEnv(seed=999),
        stage_getter=lambda: curriculum.STAGES[curriculum.idx],
        episodes=40, every_steps=50_000,
        path="saves/model2.zip",
    )
    model.learn(..., callback=[curriculum, guard, ...])
"""
import os

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


class ProbeBestGuard(BaseCallback):
    """固定种子探针评测 + 只在提升时保存。"""

    def __init__(self, probe_env_fn, stage_getter, episodes=40,
                 every_steps=50_000, path="saves/best_by_probe.zip",
                 seed_base=10_000, verbose=1):
        super().__init__(verbose=verbose)
        self.probe_env_fn = probe_env_fn
        self.stage_getter = stage_getter
        self.episodes = int(episodes)
        self.every_steps = int(every_steps)
        self.path = path
        self.seed_base = int(seed_base)
        self.best_rate = -1.0
        self._env = None
        self._last = -10 ** 18

    def _evaluate(self):
        if self._env is None:
            self._env = self.probe_env_fn()
        e = self._env
        stage = self.stage_getter()
        e._set_grasp_stage(*stage)
        ok = 0
        for i in range(self.episodes):
            obs, _ = e.reset(seed=self.seed_base + i)
            for _ in range(e.max_steps + 10):
                action, _ = self.model.predict(obs, deterministic=True)
                obs, _, term, trunc, info = e.step(action)
                if term or trunc:
                    ok += int(bool(info.get("success")))
                    break
        return ok / max(1, self.episodes)

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last < self.every_steps:
            return True
        self._last = self.num_timesteps
        rate = self._evaluate()
        improved = rate > self.best_rate + 1e-9
        if self.verbose:
            print(f"[guard] 步 {self.num_timesteps // 1000}k | 固定种子探针 {rate:.0%}"
                  f"（历史最佳 {max(self.best_rate, 0):.0%}）"
                  f"{' -> 保存' if improved else ''}")
        if improved:
            self.best_rate = rate
            path = os.path.abspath(self.path)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            self.model.save(path)
        return True
