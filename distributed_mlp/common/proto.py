# -*- coding: utf-8 -*-
"""
common/proto.py  —  通信协议库（各运行点共用）

消息封装格式：4 字节大端长度前缀 + UTF-8 JSON 正文。
numpy 数组通过 __nd__ 字段编码（shape/dtype/base64 数据）。

信令类型约定：
  req_train / req_val    : P -> A    请求训练样本 / 验证样本
  train_set / val_set    : A -> P    批量样本数据
  x                      : P -> B    下发一条训练/验证输入
  h1                     : B -> C    B 前向输出（第 1~n 层）
  h2                     : C -> D    C 前向输出（中间层）
  yhat                   : D -> P    D 前向输出（末端层预测）
  grad_yhat              : P -> D    dL/dy_hat（训练）或 no_grad 标记（验证）
  grad_h2                : D -> C    dL/dh2
  grad_h1                : C -> B    dL/dh1
  epoch                  : P -> B/C/D（经由链路广播）epoch 边界通知
  stats                  : B/C/D ->（写本地文件）统计信息
"""
import base64
import json
import socket
import struct

import numpy as np

HEAD = struct.Struct(">I")


def _enc(obj):
    def hook(o):
        if isinstance(o, np.ndarray):
            return {
                "__nd__": [list(o.shape), str(o.dtype),
                           base64.b64encode(o.tobytes()).decode("ascii")],
            }
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        raise TypeError(repr(o))
    return json.dumps(obj, default=hook, separators=(",", ":")).encode("utf-8")


def _dec(raw):
    def hook(obj):
        if "__nd__" in obj:
            shape, dtype, b64 = obj["__nd__"]
            arr = np.frombuffer(base64.b64decode(b64), dtype=np.dtype(dtype))
            return arr.reshape(shape).copy()
        return obj
    return json.loads(raw.decode("utf-8"), object_hook=hook)


class Closed(Exception):
    pass


def send_msg(sock: socket.socket, obj) -> None:
    data = _enc(obj)
    sock.sendall(HEAD.pack(len(data)) + data)


def recv_msg(sock: socket.socket):
    head = _recv_n(sock, HEAD.size)
    (n,) = HEAD.unpack(head)
    if n <= 0 or n > 64 * 1024 * 1024:
        raise Closed("bad frame size %d" % n)
    return _dec(_recv_n(sock, n))


def _recv_n(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(min(65536, n - len(buf)))
        if not chunk:
            raise Closed("peer closed")
        buf.extend(chunk)
    return bytes(buf)


def listen(port, backlog=1):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("0.0.0.0", port))
    s.listen(backlog)
    return s


def connect(ip, port, timeout=None, retry=None):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    if retry is not None:
        import time
        deadline = time.time() + retry
        while True:
            try:
                s.connect((ip, port))
                return s
            except OSError:
                if time.time() > deadline:
                    raise
                time.sleep(0.5)
    s.connect((ip, port))
    return s
