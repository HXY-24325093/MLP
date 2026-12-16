# -*- coding: utf-8 -*-
"""
计算机 D —— 分布式 MLP 末端（末端层及输出层，运行点 D）

结构：h2(128) -> Linear(128,64) -> tanh -> Linear(64,1)  => ŷ

数据流：
  C --h2--> [D 前向] --ŷ--> P --grad_ŷ--> [D 反向更新] --grad_h2--> C
"""
import json
import os
import sys
import time

import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "common"))
from proto import send_msg, recv_msg, listen, connect, Closed  # noqa: E402

IP_P = os.environ.get("IP_P", "192.168.52.10")

HD, LOUT = 64, 1
LR = 1e-3
SEED = 13

rng = np.random.default_rng(SEED)
# 末端层 + 输出层（D 上）
W5 = (rng.standard_normal((HD, 128)) * np.sqrt(2.0 / 128)).astype(np.float32)
b5 = np.zeros(HD, np.float32)
W6 = (rng.standard_normal((LOUT, HD)) * np.sqrt(2.0 / HD)).astype(np.float32)
b6 = np.zeros(LOUT, np.float32)

mW5 = np.zeros_like(W5); vW5 = np.zeros_like(W5)
mb5 = np.zeros_like(b5); vb5 = np.zeros_like(b5)
mW6 = np.zeros_like(W6); vW6 = np.zeros_like(W6)
mb6 = np.zeros_like(b6); vb6 = np.zeros_like(b6)
t_adam = 0

stats = {"fwd_ms": 0.0, "bwd_ms": 0.0, "wait_h2_ms": 0.0, "wait_grad_ms": 0.0,
         "steps": 0, "n_layers": 2}


def adam(grad, m, v):
    t = max(1, t_adam)
    m[:] = 0.9 * m + 0.1 * grad
    v[:] = 0.999 * v + 0.001 * grad * grad
    mh = m / (1 - 0.9 ** t)
    vh = v / (1 - 0.999 ** t)
    return -LR * mh / (np.sqrt(vh) + 1e-8)


def forward(h2):
    z5 = W5 @ h2 + b5
    a5 = np.tanh(z5)
    yhat = float((W6 @ a5 + b6)[0])
    return a5, yhat


def backward(g_yhat, h2, a5, yhat):
    """g_yhat = dL/dŷ；返回 dL/dh2 传回 C"""
    global t_adam
    g_yhat = np.array([g_yhat], np.float32)
    g_z5 = W6.T @ g_yhat * (1.0 - a5 * a5)     # dL/dz5
    g_W6 = np.outer(g_yhat, a5)
    g_b6 = g_yhat
    t_adam += 1
    W6.__iadd__(adam(g_W6, mW6, vW6))
    b6.__iadd__(adam(g_b6, mb6, vb6))
    # 末端层 W5/b5 的梯度
    g_W5 = np.outer(g_z5, h2)
    g_b5 = g_z5
    W5.__iadd__(adam(g_W5, mW5, vW5))
    b5.__iadd__(adam(g_b5, mb5, vb5))
    return W5.T @ g_z5                         # dL/dh2


def main():
    srv = listen(6003)
    print("[D] waiting for C on :6003 ...", flush=True)
    conn_c, _ = srv.accept()
    print("[D] C connected; connecting P ...", flush=True)
    conn_p = connect(IP_P, 6004, retry=120)
    print("[D] P connected", flush=True)

    while True:
        t_wh = time.perf_counter()
        msg = recv_msg(conn_c)
        t_gh = time.perf_counter()
        mtype = msg["type"]
        if mtype == "h2":
            h2 = np.asarray(msg["h2"], np.float32)
            t0 = time.perf_counter()
            a5, yhat = forward(h2)
            t1 = time.perf_counter()
            send_msg(conn_p, {"type": "yhat", "yhat": yhat})
            t2 = time.perf_counter()
            gmsg = recv_msg(conn_p)
            t3 = time.perf_counter()
            g_h2 = None
            if gmsg.get("g") is not None:
                g_h2 = backward(np.float32(gmsg["g"]), h2, a5, yhat)
            t4 = time.perf_counter()
            stats["steps"] += 1
            stats["fwd_ms"] += (t1 - t0) * 1e3
            stats["bwd_ms"] += (t4 - t3) * 1e3
            stats["wait_h2_ms"] += (t_gh - t_wh) * 1e3
            stats["wait_grad_ms"] += (t3 - t2) * 1e3
            send_msg(conn_c, {"type": "grad_h2",
                              "g": None if g_h2 is None else g_h2})
        elif mtype == "get_stats":
            # 统计请求到达链路末端，沿反向链（grad_h2 槽位）回传给 C
            send_msg(conn_c, {"type": "stats", "stats": {"D": _snapshot()}})
        elif mtype == "shutdown":
            _dump()
            break


def _snapshot():
    s = dict(stats)
    for k in ("fwd_ms", "bwd_ms", "wait_h2_ms", "wait_grad_ms"):
        s[k + "_avg"] = s[k] / max(1, stats["steps"])
    return s


def _dump():
    out = os.path.join(os.path.dirname(__file__), "..", "results")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "stats_D.json"), "w") as f:
        json.dump(_snapshot(), f, indent=1)
    print("[D] done, steps=%d" % stats["steps"], flush=True)


if __name__ == "__main__":
    try:
        main()
    except Closed:
        _dump()
    except Exception as e:
        print("[D] error: %r" % e, flush=True)
        _dump()
