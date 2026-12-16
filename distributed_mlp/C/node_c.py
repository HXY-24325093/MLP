# -*- coding: utf-8 -*-
"""
计算机 C —— 分布式 MLP 中段（中间层，运行点 C）

结构：h1(128) -> Linear(128,256) -> tanh -> Linear(256,128) -> tanh  => h2(128)

数据流：
  B --h1--> [C 前向] --h2--> D --grad_h2--> [C 反向更新] --grad_h1--> B
"""
import json
import os
import sys
import time

import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "common"))
from proto import send_msg, recv_msg, listen, connect, Closed  # noqa: E402

IP_D = os.environ.get("IP_D", "192.168.52.13")

MID1, MID2 = 256, 128
LR = 1e-3
SEED = 12

rng = np.random.default_rng(SEED)
# 中间层（C 上的中间 n 层）
W3 = (rng.standard_normal((MID1, 128)) * np.sqrt(2.0 / 128)).astype(np.float32)
b3 = np.zeros(MID1, np.float32)
W4 = (rng.standard_normal((MID2, MID1)) * np.sqrt(2.0 / MID1)).astype(np.float32)
b4 = np.zeros(MID2, np.float32)

mW3 = np.zeros_like(W3); vW3 = np.zeros_like(W3)
mb3 = np.zeros_like(b3); vb3 = np.zeros_like(b3)
mW4 = np.zeros_like(W4); vW4 = np.zeros_like(W4)
mb4 = np.zeros_like(b4); vb4 = np.zeros_like(b4)
t_adam = 0

stats = {"fwd_ms": 0.0, "bwd_ms": 0.0, "wait_h1_ms": 0.0, "wait_grad_ms": 0.0,
         "steps": 0, "n_layers": 2}


def adam(grad, m, v):
    t = max(1, t_adam)
    m[:] = 0.9 * m + 0.1 * grad
    v[:] = 0.999 * v + 0.001 * grad * grad
    mh = m / (1 - 0.9 ** t)
    vh = v / (1 - 0.999 ** t)
    return -LR * mh / (np.sqrt(vh) + 1e-8)


def forward(h1):
    z3 = W3 @ h1 + b3
    a3 = np.tanh(z3)
    z4 = W4 @ a3 + b4
    h2 = np.tanh(z4)
    return a3, h2


def backward(g_h2, h1, a3, h2):
    global t_adam
    g_z4 = g_h2 * (1.0 - h2 * h2)
    g_W4 = np.outer(g_z4, a3)
    g_b4 = g_z4
    g_z3 = W4.T @ g_z4 * (1.0 - a3 * a3)
    g_W3 = np.outer(g_z3, h1)
    g_b3 = g_z3
    t_adam += 1
    W4.__iadd__(adam(g_W4, mW4, vW4))
    b4.__iadd__(adam(g_b4, mb4, vb4))
    W3.__iadd__(adam(g_W3, mW3, vW3))
    b3.__iadd__(adam(g_b3, mb3, vb3))
    return W3.T @ g_z3          # dL/dh1 -> 传回 B


def main():
    srv = listen(6002)
    print("[C] waiting for B on :6002 ...", flush=True)
    conn_b, _ = srv.accept()
    print("[C] B connected; connecting D ...", flush=True)
    conn_d = connect(IP_D, 6003, retry=120)
    print("[C] D connected", flush=True)

    while True:
        t_wh = time.perf_counter()
        msg = recv_msg(conn_b)
        t_gh = time.perf_counter()
        mtype = msg["type"]
        if mtype == "h1":
            h1 = np.asarray(msg["h1"], np.float32)
            t0 = time.perf_counter()
            a3, h2 = forward(h1)
            t1 = time.perf_counter()
            send_msg(conn_d, {"type": "h2", "h2": h2})
            t2 = time.perf_counter()
            gmsg = recv_msg(conn_d)
            t3 = time.perf_counter()
            g_h1 = None
            if gmsg.get("g") is not None:
                g_h1 = backward(np.asarray(gmsg["g"], np.float32), h1, a3, h2)
            t4 = time.perf_counter()
            stats["steps"] += 1
            stats["fwd_ms"] += (t1 - t0) * 1e3
            stats["bwd_ms"] += (t4 - t3) * 1e3
            stats["wait_h1_ms"] += (t_gh - t_wh) * 1e3
            stats["wait_grad_ms"] += (t3 - t2) * 1e3
            send_msg(conn_b, {"type": "grad_h1",
                              "g": None if g_h1 is None else g_h1})
        elif mtype == "get_stats":
            # 沿前向链转发请求给 D，在 grad_h2 回执槽位收到的就是 D 的统计
            send_msg(conn_d, {"type": "get_stats"})
            down = recv_msg(conn_d)["stats"]           # {"D":..}
            send_msg(conn_b, {"type": "stats",
                              "stats": {"C": _snapshot(), **down}})
        elif mtype == "shutdown":
            _dump()
            break


def _snapshot():
    s = dict(stats)
    for k in ("fwd_ms", "bwd_ms", "wait_h1_ms", "wait_grad_ms"):
        s[k + "_avg"] = s[k] / max(1, stats["steps"])
    return s


def _dump():
    out = os.path.join(os.path.dirname(__file__), "..", "results")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "stats_C.json"), "w") as f:
        json.dump(_snapshot(), f, indent=1)
    print("[C] done, steps=%d" % stats["steps"], flush=True)


if __name__ == "__main__":
    try:
        main()
    except Closed:
        _dump()
    except Exception as e:
        print("[C] error: %r" % e, flush=True)
        _dump()
