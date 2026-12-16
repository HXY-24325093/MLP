# -*- coding: utf-8 -*-
"""
计算机 P —— 协同控制中心 / 训练服务器（运行点 P）

职责：
  1. 从 A（样本数据源）批量拉取训练样本 (x, y)；
  2. 逐条把输入 x 下发给 B（前向链 B -> C -> D 的起点）；
  3. 接收 D 回传的预测 ŷ，计算 loss=MSE(ŷ, y)，
     把梯度 dL/dŷ 反馈给 D（反向链 D -> C -> B）；
  4. 每个 epoch 记录平均 loss；训练结束发验证集走前向链，
     收集预测结果存盘；汇总各运行点上报的统计信息与逐步耗时。

监听端口 6004（等待 D 建立上行连接）。
"""
import json
import os
import sys
import time

import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "common"))
from proto import send_msg, recv_msg, listen, connect, Closed  # noqa: E402

# —— 拓扑地址（分布式子网静态寻址）——
IP_A = os.environ.get("IP_A", "192.168.199.100")   # A 在路由器 WAN 侧
IP_B = os.environ.get("IP_B", "192.168.52.11")     # B/C/D 在交换机 LAN 侧

EPOCHS = int(os.environ.get("EPOCHS", 4))
TRAIN_N = int(os.environ.get("TRAIN_N", 6000))


def pull_train_set():
    s = connect(IP_A, 6000, retry=120)
    send_msg(s, {"type": "req_train", "n": TRAIN_N})
    msg = recv_msg(s)
    send_msg(s, {"type": "quit"})
    s.close()
    assert msg["type"] == "train_set"
    return msg["x"], msg["y"]


def main():
    out_dir = os.path.join(os.path.dirname(__file__), "..", "results")
    os.makedirs(out_dir, exist_ok=True)

    print("[P] pulling train set from A ...", flush=True)
    X, Y = pull_train_set()
    print("[P] got %d samples" % X.shape[0], flush=True)

    srv = listen(6004)
    # 先连 B（前向起点），链路建立后 D 才会连回 P，避免循环等待
    conn_b = connect(IP_B, 6001, retry=120)
    print("[P] connected to B", flush=True)
    print("[P] waiting for D on :6004 ...", flush=True)
    conn_d, _ = srv.accept()
    print("[P] D connected", flush=True)

    timing = []          # 每步耗时分解
    epoch_loss = []
    step = 0
    t_all0 = time.perf_counter()

    for ep in range(EPOCHS):
        perm = np.random.permutation(X.shape[0])
        tot = 0.0
        for i in perm:
            x, y = X[i], float(Y[i])
            t0 = time.perf_counter()
            send_msg(conn_b, {"type": "x", "x": x, "step": step})
            t1 = time.perf_counter()
            m = recv_msg(conn_d)                     # {"type":"yhat","yhat":...}
            yhat = float(m["yhat"])
            t2 = time.perf_counter()
            loss = (yhat - y) ** 2.0
            grad = 2.0 * (yhat - y)                  # dL/dŷ, L=(ŷ-y)^2
            send_msg(conn_d, {"type": "grad_yhat", "g": grad})
            t3 = time.perf_counter()
            # 等反向链 D->C->B 传播完成（B 完成后回执）
            recv_msg(conn_b)                         # {"type":"bwd_done"}
            t4 = time.perf_counter()
            timing.append([step, (t1 - t0) * 1e3, (t2 - t1) * 1e3,
                           (t3 - t2) * 1e3, (t4 - t3) * 1e3, (t4 - t0) * 1e3])
            tot += loss
            step += 1
        avg = tot / len(perm)
        epoch_loss.append(avg)
        print("[P] epoch %d/%d  avg MSE = %.6f" % (ep + 1, EPOCHS, avg), flush=True)

    print("[P] training done in %.1fs" % (time.perf_counter() - t_all0), flush=True)

    # —— 验证：走一遍前向链（不反向） ——
    s_a = connect(IP_A, 6000, retry=60)
    send_msg(s_a, {"type": "req_val", "k": 200})
    val = recv_msg(s_a)
    send_msg(s_a, {"type": "quit"})
    s_a.close()
    Xv, Yv = val["x"], val["y"]
    preds = []
    for i in range(Xv.shape[0]):
        send_msg(conn_b, {"type": "x", "x": Xv[i], "step": -1})
        m = recv_msg(conn_d)
        send_msg(conn_d, {"type": "grad_yhat", "g": None})   # no_grad 标记
        preds.append(float(m["yhat"]))
        recv_msg(conn_b)                                     # bwd_done 回执

    with open(os.path.join(out_dir, "val_results.json"), "w") as f:
        json.dump({"t": (Xv[:, 1] * 2.89 + 5.0).tolist(),
                   "y_true": Yv.tolist(), "y_pred": preds}, f)

    # —— 收集 B/C/D 的运行统计：
    #     请求沿前向链 P->B->C->D 传递，统计沿反向链逐级汇总回 P ——
    try:
        send_msg(conn_b, {"type": "get_stats"})
        st = recv_msg(conn_b)              # {"type":"stats","stats":{"B":..,"C":..,"D":..}}
        for name in ("B", "C", "D"):
            with open(os.path.join(out_dir, "stats_%s.json" % name), "w") as f:
                json.dump(st["stats"][name], f)
    except Exception as e:
        print("[P] stats from B/C/D failed: %r" % e, flush=True)

    send_msg(conn_b, {"type": "shutdown"})
    conn_b.close()
    conn_d.close()
    srv.close()

    with open(os.path.join(out_dir, "p_timing.csv"), "w") as f:
        f.write("step,ms_send_x_to_B,ms_wait_yhat,ms_send_grad,ms_wait_bwd,ms_total\n")
        for row in timing:
            f.write(",".join("%.3f" % v for v in row) + "\n")
    with open(os.path.join(out_dir, "p_epoch_loss.json"), "w") as f:
        json.dump({"epoch_loss": epoch_loss}, f)
    print("[P] all done, results saved", flush=True)


if __name__ == "__main__":
    main()
