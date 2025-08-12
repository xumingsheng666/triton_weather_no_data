# Triton 模型并行训练指南

## 概述

本项目实现了Triton天气预测模型的Context Parallel（CP）和Tensor Parallel（TP）并行化，以支持减少降采样层数（从8层降到4层）来提升精度，同时通过并行化解决attention计算显存不足的问题。

## 主要改进

1. **num_spatial_layers**: 从8改为4，减少降采样提升精度
2. **Context Parallel**: 切分attention的序列维度，减少显存使用
3. **Tensor Parallel**: 切分attention的头维度，并行化计算
4. **多机多卡支持**: 支持跨节点的分布式训练

## 文件结构

```
models/
├── Triton.py              # 修改后的主模型，支持并行化
├── parallel_utils.py      # 并行化工具函数
└── parallel_attention.py  # 并行化的Attention模块

train_parallel.py          # 支持并行的训练脚本
train_parallel.sh          # 并行训练启动脚本
```

## 并行化策略

### 1. Context Parallel (CP)
- 将attention的序列维度切分到多个GPU
- 减少每个GPU上的token数量，降低显存使用
- 在前向和反向传播中进行必要的通信

### 2. Tensor Parallel (TP)  
- 将attention的头维度和MLP的隐藏维度切分
- Column parallel: 切分输出维度
- Row parallel: 切分输入维度
- 减少每个GPU的计算量和显存使用

### 3. 数据并行 (DP)
- 在模型并行的基础上，支持数据并行
- 总GPU数 = TP_size × CP_size × DP_size

## 使用方法

### 1. 基础配置

编辑 `train_parallel.sh` 中的并行配置：

```bash
TENSOR_PARALLEL_SIZE=2    # Tensor并行大小
CONTEXT_PARALLEL_SIZE=2   # Context并行大小  
GPUS_PER_NODE=4          # 每节点GPU数量
```

### 2. 启动训练

```bash
# 给脚本执行权限
chmod +x train_parallel.sh

# 启动并行训练
./train_parallel.sh
```

### 3. 多机训练

对于多机训练，需要设置以下环境变量：

```bash
export MASTER_ADDR="主节点IP"
export MASTER_PORT="12355"
export NODE_RANK=0  # 当前节点编号
export NNODES=2     # 总节点数
```

然后在每个节点上运行：

```bash
torchrun --nnodes=2 --node_rank=$NODE_RANK --master_addr=$MASTER_ADDR \
         --master_port=$MASTER_PORT --nproc_per_node=4 \
         train_parallel.py --use_parallel \
         --tensor_parallel_size=2 --context_parallel_size=2 \
         [其他参数...]
```

## 参数说明

### 并行化参数

- `--use_parallel`: 启用模型并行
- `--tensor_parallel_size`: Tensor并行大小
- `--context_parallel_size`: Context并行大小

### 模型参数

关键改动：
- `num_spatial_layers=4`: 降采样层数从8改为4
- `use_parallel=True`: 启用并行化attention

### 显存优化

由于减少降采样会增加token数量，建议：
- 减小batch_size（默认改为2）
- 使用gradient checkpointing
- 启用AMP混合精度训练

## 性能调优

### 1. 并行配置优化

```python
# 示例配置（4卡）
TP=2, CP=2, DP=1  # 推荐配置
TP=1, CP=4, DP=1  # 序列很长时
TP=4, CP=1, DP=1  # 模型很大时
```

### 2. 通信优化

- 使用NCCL后端进行GPU间通信
- 确保InfiniBand或高速网络连接
- 合理设置OMP_NUM_THREADS

### 3. 显存优化

```python
# 在模型初始化时
use_parallel=True
gradient_checkpointing=True
enable_amp=True
```

## 监控和调试

### 1. 日志查看

```bash
tail -f logs/Triton_triton_parallel_rank0_*.log
```

### 2. 显存监控

```bash
nvidia-smi -l 1
```

### 3. 性能分析

可以使用以下工具进行性能分析：
- NVIDIA Nsight Systems
- PyTorch Profiler
- NCCL Tests

## 故障排除

### 常见问题

1. **显存不足**
   - 减小batch_size
   - 增加并行度（增大TP或CP）
   - 启用gradient checkpointing

2. **通信超时**
   - 检查网络连接
   - 增加超时时间
   - 确保防火墙设置正确

3. **精度下降**
   - 检查并行化实现
   - 验证梯度同步
   - 调整学习率

### 兼容性

- PyTorch >= 1.11.0
- CUDA >= 11.0
- NCCL >= 2.10.0

## 实验结果

预期改进：
- **精度提升**: num_spatial_layers=4相比8层有更高精度
- **显存控制**: 并行化使得可以在有限显存下训练更大模型
- **训练速度**: 多GPU并行可能提升训练速度

## 注意事项

1. 确保所有GPU都能访问相同的数据
2. 并行度设置需要与GPU数量匹配
3. 首次运行建议使用小数据集测试
4. 定期保存checkpoint以防意外中断

## 进一步优化

可能的改进方向：
1. 实现Pipeline Parallel支持更大模型
2. 添加ZeRO优化器状态切分
3. 实现动态负载均衡
4. 添加自动调优功能
