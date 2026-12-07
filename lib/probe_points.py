"""探针改为"在可能范围内均匀铺 100 个点"，而不是固定随机种子。

好处
    - 不依赖随机数序列：换机器、换 Numpy 版本结果一致；
    - 覆盖均匀：10×10 网格铺满当前出生范围，不会像随机抽样那样偶然聚堆；
    - 可比较：同一档位的 100 个点对不同模型完全相同，测出的成功率可直接对比。

用法
    env.set_spawn_range(("x0","x1")) ; pts = env.probe_grid(100)
    obs,_ = env.reset(option={"box_xy": pts[i]})
"""
import numpy as np


def make_grid(n=100, x_range=(-0.475, 0.225), y_range=(0.475, 0.825), inset=0.008):
    """在给定矩形内铺 n 个近似均匀的点（网格 + 内缩，避免贴边）。

    参数
    ----
    n      : 目标点数（取最近的 nx*ny 网格，实际可能略多于 n，会截断到 n）
    x_range, y_range : 覆盖范围
    inset  : 四周内缩量（米），避免采样恰好在边界上

    返回
    ----
    list[(x, y)]
    """
    x0, x1 = x_range
    y0, y1 = y_range
    x0, x1 = x0 + inset, x1 - inset
    y0, y1 = y0 + inset, y1 - inset
    ny = int(round(np.sqrt(n)))
    nx = int(np.ceil(n / max(1, ny)))
    xs = np.linspace(x0, x1, nx)
    ys = np.linspace(y0, y1, ny)
    pts = [(float(x), float(y)) for y in ys for x in xs]
    return pts[:n]
