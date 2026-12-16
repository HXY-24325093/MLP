# 分布式协同计算：6 节点分布式 MLP 训练系统

基于 6 台 VMware 虚拟机构建的分布式协同计算集群，各运行点通过 TCP 长连接协同完成一个 MLP 对正弦函数 `y = sin(ωt + φ)` 的拟合训练，并测量网络时延、拥塞、丢包、抖动对分布式训练的影响。

## 网络拓扑与运行点职责

| 运行点 | 主机名 | IP | 端口 | 职责 |
|---|---|---|---|---|
| A | 数据源 | 192.168.199.100 | 6000 | 生成训练/验证样本 `(x, y)`，响应 P 的批量拉取请求 |
| R | 路由器 | 192.168.52.2 | — | 连接两个子网（WAN 侧 199.x / LAN 侧 52.x），转发跨网段流量 |
| P | 控制中心 | 192.168.52.10 | 6004 | 拉取样本、下发输入 `x`、计算 loss 与梯度 `dL/dŷ`、汇总统计与结果 |
| B | 计算节点 | 192.168.52.11 | 6001 | MLP 前 2 层（输入→隐藏），前向链起点，反向链终点 |
| C | 计算节点 | 192.168.52.12 | 6002 | MLP 中间 2 层，前向/反向链中继 |
| D | 计算节点 | 192.168.52.13 | 6003 | MLP 后 2 层（隐藏→输出），前向链终点，反向链起点 |

- 拓扑：A 在路由器 WAN 侧（192.168.199.0/24），R/P/B/C/D 在 LAN 侧（192.168.52.0/24）。
- 模型：输入 4 维 `x = [ω, t, φ, ωt+φ]`，6 层网络 `4-128-128-256-128-64-1`（tanh），
  拆分后 B/C/D 各持 2 层；Adam，学习率 1e-3；loss = MSE。

## 协议设计

`common/proto.py` 实现自定义应用层协议：**JSON 消息 + 4 字节大端长度前缀**的 TCP 长连接帧格式。
消息类型：`req_train` / `train_set` / `req_val`、`x`、`yhat`、`grad_yhat`（含 `g=null` 的 no_grad 验证标记）、
`bwd_done`、`get_stats` / `stats`、`shutdown`。

一次训练步的数据流：

```
P --x--> B --h1--> C --h2--> D --ŷ--> P（算 loss、梯度）
P --grad--> D --反传--> C --反传--> B --bwd_done--> P（下一一步）
```

## 目录结构

```
distributed_mlp/
  A/data_server.py   # 运行点 A：样本数据服务
  B/node_b.py        # 运行点 B：前 2 层
  C/node_c.py        # 运行点 C：中间 2 层
  D/node_d.py        # 运行点 D：后 2 层
  P/controller.py    # 运行点 P：协同控制中心 / 训练服务器
  common/proto.py    # 通信协议（长度前缀 + JSON）
results/             # 主训练结果（图表与数据）
vm_setup/            # 虚拟机集群构建脚本（cloud-init seed 生成等）
```

## 运行方法

各 VM 均为 Ubuntu 24.04，Python 3 + numpy，无需其他依赖。

```bash
# 按顺序启动（各节点分别执行）
cd ~/distributed_mlp/A && nohup python3 data_server.py > run.log 2>&1 &
cd ~/distributed_mlp/D && nohup python3 node_d.py    > run.log 2>&1 &
cd ~/distributed_mlp/C && nohup python3 node_c.py    > run.log 2>&1 &
cd ~/distributed_mlp/B && nohup python3 node_b.py    > run.log 2>&1 &
cd ~/distributed_mlp/P && nohup python3 controller.py > run.log 2>&1 &

# 可调环境变量（P 节点）
# EPOCHS=20 TRAIN_N=6000
```

训练结果写入 `distributed_mlp/results/`（逐步耗时、epoch loss、验证集预测、B/C/D 统计）。

## 结果摘要

- 基线网络：P→B RTT ≈ 0.34 ms，iperf ≈ 6.0 Gbps；P→A RTT ≈ 0.50 ms，iperf ≈ 2.8 Gbps。
- 主训练（20 epochs × 6000 样本，约 470 s）：最终 epoch MSE ≈ 0.126，
  验证集 MSE ≈ 0.069（信号方差 0.504，解释约 86% 方差），预测与真值相关系数 ≈ 0.95。

| 主训练结果 | 图 |
|---|---|
| 拟合效果 | `results/fig_fit.png` |
| loss 收敛曲线 | `results/fig_loss.png` |
| 单步耗时分布 | `results/fig_timing.png` |

## 网络实验（tc netem）

通过在 P/B/C/D 四台节点的网卡出向注入 `tc netem`，量化网络质量对分布式训练的影响。
每步训练包含前向链 P→B→C→D→P 与反向链 D→C→B 的串行跨节点往返，因此对时延高度敏感。
每个场景运行 1 epoch × 3000 步，结果见 `results/netexp_summary.json` 与 `results/fig_netexp.png`。

| 场景 | 平均单步耗时 | p95 | 说明 |
|---|---:|---:|---|
| 基线 | 3.92 ms | 6.0 ms | VMnet 交换机直连，无注入 |
| 时延 +10ms | 89.8 ms | 94.0 ms | ~7 次串行往返，时延放大 ~23 倍 |
| 抖动 10±4ms | 90.0 ms | 109.1 ms | 均值近似，尾部明显恶化 |
| 丢包 1% | 22.7 ms | 212.5 ms | TCP 重传导致长尾（p95 >200ms） |
| 限速 2Mbps | 24.0 ms | 26.5 ms | 排队时延稳定增加 ~20ms |
