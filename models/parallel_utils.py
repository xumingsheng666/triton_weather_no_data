"""
Parallel utilities for Context Parallel and Tensor Parallel in Triton model
支持context parallel和tensor parallel的并行工具
"""

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.distributed import ProcessGroup
from typing import Optional, Union, List
import math


# def initialize_model_parallel(
#     tensor_model_parallel_size: int = 1,
#     context_parallel_size: int = 1,
#     pipeline_model_parallel_size: int = 1,
#     backend: str = 'nccl'
# ) -> None:
#     """
#     Initialize model parallel groups.
    
#     Args:
#         tensor_model_parallel_size: Size of tensor model parallelism
#         context_parallel_size: Size of context parallelism  
#         pipeline_model_parallel_size: Size of pipeline model parallelism
#         backend: Backend for distributed communication
#     """
#     world_size = dist.get_world_size()
#     rank = dist.get_rank()
    
#     # Calculate total model parallel size
#     model_parallel_size = (
#         tensor_model_parallel_size * 
#         context_parallel_size * 
#         pipeline_model_parallel_size
#     )
    
#     assert world_size % model_parallel_size == 0, \
#         f"World size {world_size} is not divisible by model parallel size {model_parallel_size}"
    
#     data_parallel_size = world_size // model_parallel_size
    
#     # Create tensor model parallel group
#     global _TENSOR_MODEL_PARALLEL_GROUP
#     global _TENSOR_MODEL_PARALLEL_WORLD_SIZE
#     global _TENSOR_MODEL_PARALLEL_RANK
    
#     for i in range(data_parallel_size):
#         for j in range(context_parallel_size):
#             for k in range(pipeline_model_parallel_size):
#                 start_rank = i * model_parallel_size + j * pipeline_model_parallel_size * tensor_model_parallel_size + k * tensor_model_parallel_size
#                 end_rank = start_rank + tensor_model_parallel_size
#                 ranks = list(range(start_rank, end_rank))
#                 group = dist.new_group(ranks, backend=backend)
#                 if rank in ranks:
#                     _TENSOR_MODEL_PARALLEL_GROUP = group
#                     _TENSOR_MODEL_PARALLEL_WORLD_SIZE = tensor_model_parallel_size
#                     _TENSOR_MODEL_PARALLEL_RANK = rank - start_rank
    
#     # Create context parallel group
#     global _CONTEXT_PARALLEL_GROUP
#     global _CONTEXT_PARALLEL_WORLD_SIZE
#     global _CONTEXT_PARALLEL_RANK
    
#     for i in range(data_parallel_size):
#         for j in range(tensor_model_parallel_size):
#             for k in range(pipeline_model_parallel_size):
#                 start_rank = i * model_parallel_size + j + k * tensor_model_parallel_size * context_parallel_size
#                 ranks = []
#                 for cp_rank in range(context_parallel_size):
#                     ranks.append(start_rank + cp_rank * tensor_model_parallel_size)
#                 group = dist.new_group(ranks, backend=backend)
#                 if rank in ranks:
#                     _CONTEXT_PARALLEL_GROUP = group
#                     _CONTEXT_PARALLEL_WORLD_SIZE = context_parallel_size
#                     _CONTEXT_PARALLEL_RANK = ranks.index(rank)
def initialize_model_parallel(tp: int=1, cp: int=1, pp: int=1, backend='nccl'):
    world = dist.get_world_size()
    rank  = dist.get_rank()
    mp = tp * cp * pp
    assert world % mp == 0
    dp = world // mp

    def idx(dpi, cpi, ppi, tpi):
        # 线性映射: TP 最内层
        return (((dpi * cp + cpi) * pp + ppi) * tp + tpi)

    # TP 组：固定 (dp, cp, pp)，遍历 tpi
    global _TENSOR_MODEL_PARALLEL_GROUP, _TENSOR_MODEL_PARALLEL_WORLD_SIZE, _TENSOR_MODEL_PARALLEL_RANK
    for dpi in range(dp):
        for cpi in range(cp):
            for ppi in range(pp):
                ranks = [idx(dpi, cpi, ppi, tpi) for tpi in range(tp)]
                g = dist.new_group(ranks, backend=backend)
                if rank in ranks:
                    _TENSOR_MODEL_PARALLEL_GROUP = g
                    _TENSOR_MODEL_PARALLEL_WORLD_SIZE = tp
                    _TENSOR_MODEL_PARALLEL_RANK = ranks.index(rank)

    # CP 组：固定 (dp, ppi, tpi)，遍历 cpi（步长为 tp）
    global _CONTEXT_PARALLEL_GROUP, _CONTEXT_PARALLEL_WORLD_SIZE, _CONTEXT_PARALLEL_RANK
    for dpi in range(dp):
        for ppi in range(pp):
            for tpi in range(tp):
                ranks = [idx(dpi, cpi, ppi, tpi) for cpi in range(cp)]
                g = dist.new_group(ranks, backend=backend)
                if rank in ranks:
                    _CONTEXT_PARALLEL_GROUP = g
                    _CONTEXT_PARALLEL_WORLD_SIZE = cp
                    _CONTEXT_PARALLEL_RANK = ranks.index(rank)


# Global variables for model parallel groups
_TENSOR_MODEL_PARALLEL_GROUP = None
_TENSOR_MODEL_PARALLEL_WORLD_SIZE = None
_TENSOR_MODEL_PARALLEL_RANK = None

_CONTEXT_PARALLEL_GROUP = None
_CONTEXT_PARALLEL_WORLD_SIZE = None
_CONTEXT_PARALLEL_RANK = None


def get_tensor_model_parallel_group() -> ProcessGroup:
    """Get tensor model parallel group."""
    return _TENSOR_MODEL_PARALLEL_GROUP


def get_tensor_model_parallel_world_size() -> int:
    """Get tensor model parallel world size."""
    return _TENSOR_MODEL_PARALLEL_WORLD_SIZE


def get_tensor_model_parallel_rank() -> int:
    """Get tensor model parallel rank."""
    return _TENSOR_MODEL_PARALLEL_RANK


def get_context_parallel_group() -> ProcessGroup:
    """Get context parallel group."""
    return _CONTEXT_PARALLEL_GROUP


def get_context_parallel_world_size() -> int:
    """Get context parallel world size."""
    return _CONTEXT_PARALLEL_WORLD_SIZE


def get_context_parallel_rank() -> int:
    """Get context parallel rank."""
    return _CONTEXT_PARALLEL_RANK


class _SplitAlongDim(torch.autograd.Function):
    """Split tensor along specified dimension for tensor parallel."""
    
    @staticmethod
    def forward(ctx, input_tensor: torch.Tensor, dim: int, group: ProcessGroup):
        ctx.dim = dim
        ctx.group = group
        world_size = dist.get_world_size(group)
        
        # Split tensor along specified dimension
        split_size = input_tensor.size(dim) // world_size
        rank = dist.get_rank(group)
        
        split_tensors = torch.split(input_tensor, split_size, dim=dim)
        output = split_tensors[rank].contiguous()
        
        return output
    
    @staticmethod
    def backward(ctx, grad_output):
        # All-gather gradients
        world_size = dist.get_world_size(ctx.group)
        gathered_grads = [torch.zeros_like(grad_output) for _ in range(world_size)]
        dist.all_gather(gathered_grads, grad_output, group=ctx.group)
        
        # Concatenate along split dimension
        grad_input = torch.cat(gathered_grads, dim=ctx.dim)
        return grad_input, None, None


class _GatherFromSequenceDim(torch.autograd.Function):
    """Gather tensor along sequence dimension for tensor parallel."""
    
    @staticmethod
    def forward(ctx, input_tensor: torch.Tensor, dim: int, group: ProcessGroup):
        ctx.dim = dim
        ctx.group = group
        
        # All-gather tensors
        world_size = dist.get_world_size(group)
        gathered_tensors = [torch.zeros_like(input_tensor) for _ in range(world_size)]
        dist.all_gather(gathered_tensors, input_tensor, group=ctx.group)
        
        # Concatenate along specified dimension
        output = torch.cat(gathered_tensors, dim=dim)
        return output
    
    @staticmethod
    def backward(ctx, grad_output):
        # Split gradients
        world_size = dist.get_world_size(ctx.group)
        rank = dist.get_rank(ctx.group)
        
        split_size = grad_output.size(ctx.dim) // world_size
        split_grads = torch.split(grad_output, split_size, dim=ctx.dim)
        
        return split_grads[rank].contiguous(), None, None


def split_tensor_along_dim(tensor: torch.Tensor, dim: int, group: ProcessGroup = None) -> torch.Tensor:
    """Split tensor along specified dimension for tensor parallel."""
    if group is None:
        group = get_tensor_model_parallel_group()
    return _SplitAlongDim.apply(tensor, dim, group)


def gather_from_tensor_model_parallel_region(tensor: torch.Tensor, dim: int, group: ProcessGroup = None) -> torch.Tensor:
    """Gather tensor from tensor model parallel region."""
    if group is None:
        group = get_tensor_model_parallel_group()
    return _GatherFromSequenceDim.apply(tensor, dim, group)


class _SplitAlongSeqDim(torch.autograd.Function):
    """Split tensor along sequence dimension for context parallel."""
    
    @staticmethod
    def forward(ctx, input_tensor: torch.Tensor, group: ProcessGroup):
        ctx.group = group
        world_size = dist.get_world_size(group)
        rank = dist.get_rank(group)
        
        # Assume sequence dimension is 1 (B, N, C)
        seq_len = input_tensor.size(1)
        seq_chunk_size = seq_len // world_size
        
        start_idx = rank * seq_chunk_size
        end_idx = start_idx + seq_chunk_size
        
        output = input_tensor[:, start_idx:end_idx, ...].contiguous()
        
        return output
    
    @staticmethod
    def backward(ctx, grad_output):
        # All-gather gradients along sequence dimension
        world_size = dist.get_world_size(ctx.group)
        gathered_grads = [torch.zeros_like(grad_output) for _ in range(world_size)]
        dist.all_gather(gathered_grads, grad_output, group=ctx.group)
        
        # Concatenate along sequence dimension
        grad_input = torch.cat(gathered_grads, dim=1)
        return grad_input, None


class _GatherFromSeqDim(torch.autograd.Function):
    """Gather tensor along sequence dimension for context parallel."""
    
    @staticmethod
    def forward(ctx, input_tensor: torch.Tensor, group: ProcessGroup):
        ctx.group = group
        
        # All-gather along sequence dimension
        world_size = dist.get_world_size(group)
        gathered_tensors = [torch.zeros_like(input_tensor) for _ in range(world_size)]
        dist.all_gather(gathered_tensors, input_tensor, group=ctx.group)
        
        # Concatenate along sequence dimension (dim=1)
        output = torch.cat(gathered_tensors, dim=1)
        return output
    
    @staticmethod
    def backward(ctx, grad_output):
        # Split gradients along sequence dimension
        world_size = dist.get_world_size(ctx.group)
        rank = dist.get_rank(ctx.group)
        
        seq_len = grad_output.size(1)
        seq_chunk_size = seq_len // world_size
        
        start_idx = rank * seq_chunk_size
        end_idx = start_idx + seq_chunk_size
        
        grad_input = grad_output[:, start_idx:end_idx, ...].contiguous()
        return grad_input, None


def split_along_sequence_dim(tensor: torch.Tensor, group: ProcessGroup = None) -> torch.Tensor:
    """Split tensor along sequence dimension for context parallel."""
    if group is None:
        group = get_context_parallel_group()
    return _SplitAlongSeqDim.apply(tensor, group)


def gather_from_sequence_parallel_region(tensor: torch.Tensor, group: ProcessGroup = None) -> torch.Tensor:
    """Gather tensor from sequence parallel region."""
    if group is None:
        group = get_context_parallel_group()
    return _GatherFromSeqDim.apply(tensor, group)


def reduce_scatter_along_dim(input_tensor: torch.Tensor, dim: int, group: ProcessGroup = None) -> torch.Tensor:
    """Reduce-scatter tensor along specified dimension."""
    if group is None:
        group = get_tensor_model_parallel_group()
    
    world_size = dist.get_world_size(group)
    rank = dist.get_rank(group)
    
    # Split input tensor
    split_size = input_tensor.size(dim) // world_size
    split_tensors = torch.split(input_tensor, split_size, dim=dim)
    
    # Prepare output tensor
    output = torch.zeros_like(split_tensors[0])
    
    # Reduce-scatter
    dist.reduce_scatter(output, list(split_tensors), group=group)
    
    return output


def all_reduce(tensor: torch.Tensor, group: ProcessGroup = None, op=dist.ReduceOp.SUM) -> torch.Tensor:
    """All-reduce tensor across group."""
    if group is None:
        group = get_tensor_model_parallel_group()
    
    dist.all_reduce(tensor, op=op, group=group)
    return tensor
