"""训练日志落盘：逐回合 CSV + 课程探针记录。

为什么需要
    SB3 只把 `ep_len_mean/ep_rew_mean` 打到 stdout，且不保留历史；
    自定义回调（成功率、dxy、探针）也只在控制台一闪而过。
    排"难以收敛"这类问题必须看曲线，所以写两个文件：

        logs/<tag>_episodes.csv   每回合一行：步数、回报、成功、dxy、力...
        logs/<tag>_probes.csv     每次探针一行：档位、成功率、是否升档

用法
----
    from logging_utils import CSVLogger
    callback=[..., CSVLogger("grasp", keys=("dxy_mm", "force_l", "force_r"))]
"""
import csv
import os
import time

import numpy as np

from stable_baselines3.common.callbacks import BaseCallback


class CSVLogger(BaseCallback):
    """把每回合结束时的 info 字段写成 CSV。"""

    def __init__(self, tag, keys=("dxy_mm",), out_dir="logs", verbose=0):
        super().__init__(verbose=verbose)
        self.tag = tag
        self.keys = tuple(keys)
        self.out_dir = out_dir
        self.path = os.path.join(out_dir, f"{tag}_episodes.csv")
        self._fh = None
        self._writer = None
        self._t0 = time.time()

    def _on_training_start(self):
        os.makedirs(self.out_dir, exist_ok=True)
        new = not os.path.exists(self.path)
        self._fh = open(self.path, "a", newline="", encoding="utf-8")
        self._writer = csv.writer(self._fh)
        if new:
            self._writer.writerow(["timesteps", "episode", "length", "reward",
                                   "success", "final_phase", "wall_s", *self.keys])
            self._fh.flush()

    def _on_step(self) -> bool:
        dones = self.locals.get("dones", [])
        infos = self.locals.get("infos", [])
        for done, info in zip(dones, infos):
            if not done:
                continue
            ep = info.get("episode", {})
            row = [self.num_timesteps, self.n_calls,
                   ep.get("l", ""), ep.get("r", ""),
                   int(bool(info.get("success"))), info.get("final_phase", ""),
                   round(time.time() - self._t0, 1)]
            row += [info.get(k, "") for k in self.keys]
            self._writer.writerow(row)
        if self._fh is not None and len(dones) and bool(np.any(dones)):
            self._fh.flush()
        return True

    def _on_training_end(self):
        if self._fh is not None:
            self._fh.close()
            self._fh = None


class ProbeCSV(BaseCallback):
    """记录课程每次探针的结果（档位、成功率、是否连续达标）。"""

    def __init__(self, curriculum, tag, out_dir="logs", verbose=0):
        super().__init__(verbose=verbose)
        self.curriculum = curriculum
        self.path = os.path.join(out_dir, f"{tag}_probes.csv")
        self.last_seen = None
        self._last_idx = -1
        self._fh = None

    def _on_training_start(self):
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        new = not os.path.exists(self.path)
        self._fh = open(self.path, "a", newline="", encoding="utf-8")
        self._w = csv.writer(self._fh)
        if new:
            self._w.writerow(["timesteps", "stage", "rate"])
            self._fh.flush()

    def _on_step(self) -> bool:
        rate = getattr(self.curriculum, "last_probe_rate", None)
        if rate is None or (isinstance(rate, float) and rate != rate):   # None / nan
            return True
        cur_idx = int(getattr(self.curriculum, "idx", -1))
        if self.last_seen is None or rate != self.last_seen or cur_idx != self._last_idx:
            self.last_seen = rate
            self._last_idx = cur_idx
            self._w.writerow([self.num_timesteps, cur_idx, round(float(rate), 4)])
            self._fh.flush()
        return True

    def _on_training_end(self):
        if self._fh is not None:
            self._fh.close()
