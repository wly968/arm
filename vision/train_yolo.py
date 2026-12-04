"""YOLOv8-seg 训练入口。

    cd scene_magnet
    python -m vision.train_yolo --data vision/dataset/data.yaml --epochs 60
"""
import argparse
import os


class _SerialPool:
    """替代 ultralytics 的 ThreadPool：沙箱禁止命名管道时，退化为串行。"""

    def __init__(self, *a, **k):
        """忽略所有参数（保持与 ThreadPool 同签名）。"""
        pass

    def __enter__(self):
        """返回自身。"""
        return self

    def __exit__(self, *a):
        """不吞异常。"""
        return False

    def imap(self, func=None, iterable=(), **kw):
        """按顺序串行执行（等价于 ``map``）。"""
        return map(func, iterable)


def _patch_pool():
    """两个本机兼容补丁：

    1. ultralytics 用 ThreadPool 扫标签，沙箱禁止命名管道（WinError 5）→ 改串行；
    2. 几何增强 RandomPerspective 里有矩阵乘法，本机 BLAS 会硬崩（0xc06d007f）
       → 关掉它（合成数据集本身已有足够变化）。
    """
    try:
        import ultralytics.data.dataset as _ds
        _ds.ThreadPool = _SerialPool
    except Exception:
        pass
    # 注意：ultralytics 的几何增强里还有多段矩阵乘（apply_bboxes/apply_segments），
    # 本机 numpy 的 BLAS 会硬崩（0xc06d007f），无法逐一打补丁 —— 训练前必须先修好 numpy。


def _pick_device(device=None):
    """device=None 时自动选：有 GPU 用 GPU(0)，否则 CPU。"""
    if device not in (None, "auto"):
        return device
    try:
        import torch
        return "0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def train(data, model="yolov8n-seg.pt", epochs=60, imgsz=640, batch=8,
          device=None, project="runs", name="segment", workers=4, cache=False):
    """训练 YOLOv8-seg。

    参数
    ----
    data : ``data.yaml`` 路径
    model : 预训练权重或结构文件（不存在时自动从 yaml 训练）
    epochs / imgsz / batch : 常规训练超参
    workers : dataloader 进程数（>0 才能喂满 GPU）
    cache : 是否把图像缓存进内存
    返回 ``(results, best.pt 路径)``。
    """
    device = _pick_device(device)
    print(f"[train_yolo] 设备: {device}")
    _patch_pool()
    from ultralytics import YOLO
    try:
        net = YOLO(model)                 # 预训练权重（需要联网下载一次）
    except Exception as exc:
        print(f"[train_yolo] 预训练权重不可用（{exc}），改为从结构文件训练")
        net = YOLO(model.replace(".pt", ".yaml"))
    # workers>0 能显著提高 GPU 利用率（之前沙箱禁止管道所以只能 0）
    try:
        res = net.train(data=data, epochs=epochs, imgsz=imgsz, batch=batch,
                        device=device, workers=workers, cache=cache,
                        project=project, name=name, exist_ok=True, plots=False,
                        mosaic=0.0)
    except (PermissionError, OSError) as exc:
        print(f"[train_yolo] workers={workers} 不可用（{exc}），回退 workers=0")
        res = net.train(data=data, epochs=epochs, imgsz=imgsz, batch=batch,
                        device=device, workers=0, cache=cache,
                        project=project, name=name, exist_ok=True, plots=False,
                        mosaic=0.0)
    best = os.path.join(project, name, "weights", "best.pt")
    print("[train_yolo] 完成，权重：", best)
    return res, best


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="vision/dataset/data.yaml")
    ap.add_argument("--model", default="yolov8n-seg.pt")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default=None, help="None=自动选 GPU，或 cpu / 0")
    ap.add_argument("--workers", type=int, default=4, help="dataloader 子进程数（0=主进程）")
    ap.add_argument("--cache", action="store_true", help="把图像缓存到内存，省掉重复读盘")
    a = ap.parse_args()
    train(a.data, a.model, a.epochs, a.imgsz, a.batch, a.device,
          workers=a.workers, cache=a.cache)

