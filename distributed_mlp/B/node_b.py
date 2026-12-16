# -*- coding: utf-8 -*-
"""
计算机 B —— 分布式 MLP 前段（第 1~n 层，运行点 B）

结构：x(4) -> Linear(4,128) -> tanh -> Linear(128,128) -> tanh  => h1(128)

数据流：
  P --x--> [B 前向] --h1--> C --grad_h1--> [B 反向更新] --> 完成回执给 P

每步缓存 (x, a1)，反向时更新本机参数。
"""
import json
import os
import sys
import time

import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "common"))
from proto import send_msg, recv_msg, listen, connect, Closed  # noqa: E402

IP_C = os.environ.get("IP_C", "192.168.52.12")

H1, H2 = 128, 128
LR = 1e-3
SEED = 11

rng = np.random.default_rng(SEED)
# 第 1~2 层（B 上的前 n 层），Xavier 初始化；输入 x=[ω,t,φ,θ] 归一化后 4 维
W1 = (rng.standard_normal((H1, 4)) * np.sqrt(2.0 / 4)).astype(np.float32)
b1 = np.zeros(H1, np.float32)
W2 = (rng.standard_normal((H2, H1)) * np.sqrt(2.0 / H1)).astype(np.float32)
b2 = np.zeros(H2, np.float32)

# Adam 状态
mW1 = np.zeros_like(W1); vW1 = np.zeros_like(W1)
mb1 = np.zeros_like(b1); vb1 = np.zeros_like(b1)
mW2 = np.zeros_like(W2); vW2 = np.zeros_like(W2)
mb2 = np.zeros_like(b2); vb2 = np.zeros_like(b2)
t_adam = 0

# 统计
stats = {"fwd_ms": 0.0, "bwd_ms": 0.0, "wait_x_ms": 0.0, "wait_grad_ms": 0.0,
         "steps": 0, "n_layers": 2}


def adam(grad, m, v):
    t = max(1, t_adam)
    m[:] = 0.9 * m + 0.1 * grad
    v[:] = 0.999 * v + 0.001 * grad * grad
    mh = m / (1 - 0.9 ** t)
    vh = v / (1 - 0.999 ** t)
    return -LR * mh / (np.sqrt(vh) + 1e-8)


def forward(x):
    z1 = W1 @ x + b1
    a1 = np.tanh(z1)
    z2 = W2 @ a1 + b2
    h1 = np.tanh(z2)
    return z1, a1, z2, h1


def backward(g_h1, x, a1, h1):
    """g_h1 = dL/dh1；返回更新并累计耗时"""
    global t_adam
    g_z2 = g_h1 * (1.0 - h1 * h1)              # dL/dz2
    g_W2 = np.outer(g_z2, a1)
    g_b2 = g_z2
    g_z1 = W2.T @ g_z2 * (1.0 - a1 * a1)       # dL/dz1
    g_W1 = np.outer(g_z1, x)
    g_b1 = g_z1
    t_adam += 1
    W2.__iadd__(adam(g_W2, mW2, vW2))
    b2.__iadd__(adam(g_b2, mb2, vb2))
    W1.__iadd__(adam(g_W1, mW1, vW1))
    b1.__iadd__(adam(g_b1, mb1, vb1))


def main():
    global t_adam
    srv = listen(6001)
    print("[B] waiting for P on :6001 ...", flush=True)
    conn_p, _ = srv.accept()
    print("[B] P connected; connecting C ...", flush=True)
    conn_c = connect(IP_C, 6002, retry=120)
    print("[B] C connected", flush=True)

    while True:
        t_wx = time.perf_counter()
        msg = recv_msg(conn_p)
        t_gx = time.perf_counter()
        mtype = msg["type"]
        if mtype == "x":
            x = np.asarray(msg["x"], np.float32)
            t0 = time.perf_counter()
            z1, a1, z2, h1 = forward(x)
            cache = (x, a1, h1)
            t1 = time.perf_counter()
            send_msg(conn_c, {"type": "h1", "h1": h1})
            t2 = time.perf_counter()
            gmsg = recv_msg(conn_c)                    # {"type":"grad_h1"}
            t3 = time.perf_counter()
            if gmsg.get("g") is not None:
                backward(np.asarray(gmsg["g"], np.float32), *cache)
            t4 = time.perf_counter()
            stats["steps"] += 1
            stats["fwd_ms"] += (t1 - t0) * 1e3
            stats["bwd_ms"] += (t4 - t3) * 1e3
            stats["wait_x_ms"] += (t_gx - t_wx) * 1e3
            stats["wait_grad_ms"] += (t3 - t2) * 1e3
            send_msg(conn_p, {"type": "bwd_done"})
        elif mtype == "get_stats":
            # 沿前向链转发请求给 C，在 grad_h1 回执槽位收到的就是汇总统计
            send_msg(conn_c, {"type": "get_stats"})
            down = recv_msg(conn_c)["stats"]           # {"C":..,"D":..}
            send_msg(conn_p, {"type": "stats",
                              "stats": {"B": _snapshot(), **down}})
        elif mtype == "shutdown":
            _dump()
            break


def _snapshot():
    s = dict(stats)
    for k in ("fwd_ms", "bwd_ms", "wait_x_ms", "wait_grad_ms"):
        s[k + "_avg"] = s[k] / max(1, stats["steps"])
    return s


def _dump():
    out = os.path.join(os.path.dirname(__file__), "..", "results")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "stats_B.json"), "w") as f:
        json.dump(_snapshot(), f, indent=1)
    print("[B] done, steps=%d" % stats["steps"], flush=True)


if __name__ == "__main__":
    try:
        main()
    except Closed:
        _dump()
    except Exception as e:
        print("[B] error: %r" % e, flush=True)
        _dump()
