#!/bin/bash

# 并行训练配置
export MASTER_ADDR="localhost"
export MASTER_PORT="12359"

export NCCL_DEBUG=INFO
export TORCH_DISTRIBUTED_DEBUG=DETAIL

# 模型并行配置
TENSOR_PARALLEL_SIZE=2  # Tensor Parallel大小
CONTEXT_PARALLEL_SIZE=2  # Context Parallel大小 
TOTAL_MODEL_PARALLEL_SIZE=$((TENSOR_PARALLEL_SIZE * CONTEXT_PARALLEL_SIZE))

# 数据并行配置  
GPUS_PER_NODE=4
WORLD_SIZE=$GPUS_PER_NODE

# 检查总GPU数量是否匹配
if [ $((WORLD_SIZE % TOTAL_MODEL_PARALLEL_SIZE)) -ne 0 ]; then
    echo "Error: World size ($WORLD_SIZE) must be divisible by total model parallel size ($TOTAL_MODEL_PARALLEL_SIZE)"
    exit 1
fi

DATA_PARALLEL_SIZE=$((WORLD_SIZE / TOTAL_MODEL_PARALLEL_SIZE))

echo "Training configuration:"
echo "- Tensor Parallel Size: $TENSOR_PARALLEL_SIZE"
echo "- Context Parallel Size: $CONTEXT_PARALLEL_SIZE" 
echo "- Data Parallel Size: $DATA_PARALLEL_SIZE"
echo "- Total GPUs: $WORLD_SIZE"

# 训练参数
wandb_group='triton_parallel'
yaml_config='config/Model.yaml'
config='Triton'
batch_size=2  # 由于显存限制，减小batch size
run_num=$(date "+%Y%m%d-%H%M%S")
multi_steps_finetune=1
finetune_max_epochs=0

# 启动并行训练
CUDA_VISIBLE_DEVICES=0,1,2,3 OMP_NUM_THREADS=16 torchrun \
    --nproc_per_node=$GPUS_PER_NODE \
    --master_port=22482 \
    train_parallel.py \
    --yaml_config=$yaml_config \
    --config=$config \
    --run_num=$run_num \
    --batch_size=$batch_size \
    --multi_steps_finetune=$multi_steps_finetune \
    --finetune_max_epochs=$finetune_max_epochs \
    --tensor_parallel_size=$TENSOR_PARALLEL_SIZE \
    --context_parallel_size=$CONTEXT_PARALLEL_SIZE \
    --use_parallel 
    # >> ./logs/${config}_${wandb_group}_rank0_${run_num}.log 2>&1 &

echo "Training started with run_num: $run_num"
echo "Log file: ./logs/${config}_${wandb_group}_rank0_${run_num}.log"
