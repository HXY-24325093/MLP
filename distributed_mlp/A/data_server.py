# -*- coding: utf-8 -*-
"""
计算机 A —— 训练样本数据源（运行点 A）

职责：
  1. 监听 6000 端口，等待协同控制中心 P 建立连接；
  2. 按 P 的请求生成训练样本 (x=[ω,t,φ], y=sin(ωt+φ))；
  3. 训练结束后按请求生成验证集（固定 ω,φ 扫 t 的曲线样本 + 随机样本）。

输入归一化：x_raw=[ω,t,φ]，各维尺度差异大，统一做 z-score 归一化后发送。
"""
import json
import os
import socketserver
import sys
import time

import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "common"))
from proto import send_msg, recv_msg  # noqa: E402

# 与生成分布对应的归一化常数（μ/σ），P/B/C/D 无需知晓
# 第 4 维为相位特征 θ=ωt+φ（输入预处理：把乘法交互 ω·t 显式化，
# 否则 tanh 网络难以在逐样本 SGD 下学到高频振荡结构）
MU = np.array([1.25, 5.0, 1.5, 11.07])
SIGMA = np.array([0.43, 2.89, 0.87, 6.0])
RNG = np.random.default_rng(2026)


def sample_train(n):
    """随机训练样本：ω∈U[0.5,2], t∈U[0,10], φ∈U[0,π]"""
    omega = RNG.uniform(0.5, 2.0, n)
    t = RNG.uniform(0.0, 10.0, n)
    phi = RNG.uniform(0.0, np.pi, n)
    y = np.sin(omega * t + phi)
    theta = omega * t + phi
    x = np.stack([omega, t, phi, theta], axis=1)
    xn = (x - MU) / SIGMA
    return xn.astype(np.float32), y.astype(np.float32)


def sample_val_curve(k):
    """验证曲线：固定 ω=1.3, φ=0.7，t 均匀扫描，用于画拟合曲线"""
    omega = np.full(k, 1.3)
    phi = np.full(k, 0.7)
    t = np.linspace(0, 10, k)
    y = np.sin(omega * t + phi)
    theta = omega * t + phi
    x = np.stack([omega, t, phi, theta], axis=1)
    xn = (x - MU) / SIGMA
    return xn.astype(np.float32), y.astype(np.float32)


class Handler(socketserver.BaseRequestHandler):
    def handle(self):
        print("[A] %s connected" % str(self.client_address), flush=True)
        try:
            while True:
                msg = recv_msg(self.request)
                mtype = msg.get("type")
                if mtype == "req_train":
                    n = int(msg["n"])
                    xn, y = sample_train(n)
                    send_msg(self.request, {"type": "train_set", "x": xn, "y": y})
                    print("[A] sent %d train samples" % n, flush=True)
                elif mtype == "req_val":
                    xn, y = sample_val_curve(int(msg.get("k", 200)))
                    send_msg(self.request, {"type": "val_set", "x": xn, "y": y})
                    print("[A] sent val set", flush=True)
                elif mtype == "quit":
                    break
        except Exception as e:
            print("[A] connection closed: %r" % e, flush=True)


def main():
    srv = socketserver.ThreadingTCPServer(("0.0.0.0", 6000), Handler)
    srv.allow_reuse_address = True
    print("[A] data server listening on :6000", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
