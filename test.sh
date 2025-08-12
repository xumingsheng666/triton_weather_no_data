export NCCL_DEBUG=INFO
export CUDA_LAUNCH_BLOCKING=1
torchrun --standalone --nproc_per_node=4 test.py