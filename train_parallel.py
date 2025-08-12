import os, json, tarfile, time, shutil, datetime
import sys
import time, datetime
import torch
import gc
import logging
import argparse
import numpy as np
from icecream import ic
from shutil import copyfile
from collections import OrderedDict
import torch.nn as nn
import torch.cuda.amp as amp


import torch.utils.checkpoint as checkpoint


import torch.distributed as D
from torch.nn.parallel import DistributedDataParallel as DDP

from my_utils import logging_utils
logging_utils.config_logger()
from my_utils.YParams import YParams
from my_utils.data_loader import get_data_loader
from my_utils.darcy_loss import LossScaler, channel_wise_LpLoss

from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap as ruamelDict

# 导入并行模块
try:
    from models.parallel_utils import initialize_model_parallel
    PARALLEL_AVAILABLE = True
except ImportError:
    PARALLEL_AVAILABLE = False
    print("Warning: Parallel modules not available, falling back to standard training")



def is_main():
    return (not D.is_initialized()) or D.get_rank() == 0


# -------- helpers --------
def _get_src_global(group):
    if hasattr(D, "get_global_rank"):
        return D.get_global_rank(group, 0)
    # 低版本 PyTorch：初始化并行组时把 ranks 列表存起来并提供一个 accessor。
    raise RuntimeError("Need dist.get_global_rank(group, 0) or expose ranks list to pick leader.")

def _tensor_spec(t: torch.Tensor):
    return (str(t.dtype), t.dim(), tuple(t.size()))



def _consensus_state_keys_for_group(state, group):
    """
    返回在 group 内所有 rank 上 '存在且 (dtype, ndim, shape) 完全相同' 的 state_dict 键（排序后）。
    需要 PyTorch 支持 all_gather_object（1.10+）。
    """
    keys = sorted(k for k, v in state.items() if isinstance(v, torch.Tensor))
    local = {k: _tensor_spec(state[k]) for k in keys}
    world = D.get_world_size(group=group)
    gathered = [None for _ in range(world)]
    D.all_gather_object(gathered, local, group=group)

    ok = []
    for k in keys:
        spec0 = local[k]
        same = True
        for d in gathered:
            if k not in d or d[k] != spec0:
                same = False
                break
        if same:
            ok.append(k)
    return ok

# -------- broadcasting (CP/TP) --------
@torch.no_grad()
def _broadcast_params_once(model):
    """在 CP/TP 组各广播一次（仅对“组内一致”的张量）。"""
    try:
        from models.parallel_utils import (
            get_tensor_model_parallel_group, get_tensor_model_parallel_world_size,
            get_context_parallel_group, get_context_parallel_world_size
        )
        tp_group = get_tensor_model_parallel_group()
        tp_world = get_tensor_model_parallel_world_size() or 1
        cp_group = get_context_parallel_group()
        cp_world = get_context_parallel_world_size() or 1
    except Exception:
        tp_group, tp_world, cp_group, cp_world = None, 1, None, 1

    groups = []
    if cp_group is not None and cp_world > 1:
        groups.append(("cp", cp_group, cp_world))
    if tp_group is not None and tp_world > 1:
        groups.append(("tp", tp_group, tp_world))

    state = model.state_dict()  # OrderedDict：包含参数与 buffer

    for tag, group, gws in groups:
        # 子组 barrier，避免并发集体
        try:
            if hasattr(D, "monitored_barrier"):
                D.monitored_barrier(group=group, timeout=datetime.timedelta(seconds=600))
            else:
                D.barrier(group=group)
        except Exception:
            pass

        src_global = _get_src_global(group)
        keys = _consensus_state_keys_for_group(state, group)

        # 一致性计数断言（可快速暴露不一致）
        cnt = torch.tensor([len(keys)], device=torch.cuda.current_device())
        buf = [cnt.clone() for _ in range(D.get_world_size(group=group))]
        D.all_gather(buf, cnt, group=group)
        if not all(int(x.item()) == int(cnt.item()) for x in buf):
            raise RuntimeError(f"[{tag}] broadcast key count mismatch: {[int(x.item()) for x in buf]}")

        # 按稳定顺序逐键广播
        for k in keys:
            t = state[k]
            if not t.is_cuda:
                t = t.cuda(non_blocking=True)
                state[k] = t  # 确保引用回到 CUDA 张量
            D.broadcast(t, src=src_global, group=group)

        # 子组 barrier，确保完成
        try:
            if hasattr(D, "monitored_barrier"):
                D.monitored_barrier(group=group, timeout=datetime.timedelta(seconds=600))
            else:
                D.barrier(group=group)
        except Exception:
            pass

    # 将广播后的 state 回灌模型，避免非 src rank 上的潜在拷贝悬挂
    model.load_state_dict(state, strict=False)

# -------- gradient averaging --------
@torch.no_grad()
def _avg_grads_across_groups(model):
    """
    CP：对全部 requires_grad 参数平均。
    TP：仅对未被 TP 切分的参数平均；被切分参数用占位 all_reduce 保序。
    遍历顺序固定为名字排序，确保各 rank 序列一致。
    """
    try:
        from models.parallel_utils import (
            get_context_parallel_group, get_context_parallel_world_size,
            get_tensor_model_parallel_group, get_tensor_model_parallel_world_size
        )
        cp_group = get_context_parallel_group()
        cp_world = get_context_parallel_world_size() or 1
        tp_group = get_tensor_model_parallel_group()
        tp_world = get_tensor_model_parallel_world_size() or 1
    except Exception:
        cp_group, cp_world, tp_group, tp_world = None, 1, None, 1

    # 准备有序参数列表
    named_params = [(n, p) for n, p in model.named_parameters()]
    named_params.sort(key=lambda x: x[0])

    if cp_group is not None and cp_world > 1:
        for name, p in named_params:
            if not p.requires_grad:
                # 也做占位通信以完全对齐序列（用 param.data 的形状）
                buf = p.data.new_zeros(p.data.shape)
                D.all_reduce(buf, group=cp_group)
                continue
            if p.grad is None:
                buf = p.data.new_zeros(p.data.shape)
                D.all_reduce(buf, group=cp_group)
            else:
                D.all_reduce(p.grad, group=cp_group)
                p.grad.div_(cp_world)

    if tp_group is not None and tp_world > 1:
        for name, p in named_params:
            tp_sharded = getattr(p, "_tp_sharded", False)
            if not p.requires_grad:
                # 占位
                buf = p.data.new_zeros(p.data.shape)
                D.all_reduce(buf, group=tp_group)
                continue

            if tp_sharded:
                # 对被切分权重不做真正平均，但占位一次保持次数一致
                if p.grad is None:
                    buf = p.data.new_zeros(p.data.shape)
                    D.all_reduce(buf, group=tp_group)
                else:
                    buf = p.grad.new_zeros(p.grad.shape)
                    D.all_reduce(buf, group=tp_group)
            else:
                if p.grad is None:
                    buf = p.data.new_zeros(p.data.shape)
                    D.all_reduce(buf, group=tp_group)
                else:
                    D.all_reduce(p.grad, group=tp_group)
                    p.grad.div_(tp_world)



class ParallelTrainer():
    def count_parameters(self):
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad) 

    def __init__(self, params, world_rank, use_parallel=False, tensor_parallel_size=1, context_parallel_size=1):

        self.params = params
        self.world_rank = world_rank
        self.use_parallel = use_parallel
        self.tensor_parallel_size = tensor_parallel_size
        self.context_parallel_size = context_parallel_size
        self.device = torch.cuda.current_device() if torch.cuda.is_available() else 'cpu'

        # 初始化并行化
        if use_parallel and PARALLEL_AVAILABLE:
            logging.info(f"Initializing model parallel: TP={tensor_parallel_size}, CP={context_parallel_size}")
            try:
                initialize_model_parallel(
                    tp=tensor_parallel_size,
                    cp=context_parallel_size
                )
                logging.info("Model parallel initialization successful")
            except Exception as e:
                logging.warning(f"Failed to initialize model parallel: {e}, falling back to standard training")
                self.use_parallel = False

        # Init gpu
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        self.device = torch.device('cuda', local_rank)
        logging.info('device: %s' % self.device)
        script_dir = os.path.dirname(os.path.abspath(__file__))
        train_data_path = os.path.join(script_dir, params.train_data_path)
        valid_data_path = os.path.join(script_dir, params.valid_data_path)


        if params.loss_channel_wise:
            self.loss_obj = channel_wise_LpLoss(scale = params.loss_scale)

        # loss scaler
        self.mse_loss_scaler = LossScaler()

        logging.info('rank %d, data loader initialized' % world_rank)
    
        if params.nettype == 'Triton':
            from models.Triton import Triton as model
        else:
            raise Exception("not implemented")
            
        # 初始化模型并传递并行参数
        if self.use_parallel:
            self.model = model(
                params, 
                use_parallel=True,
                tensor_parallel_size=tensor_parallel_size,
                context_parallel_size=context_parallel_size
            ).to(self.device)
        else:
            self.model = model(params).to(self.device)
            
            
        if is_main():
            self.log_model_params_stats()

        if params.optimizer_type == 'FusedAdam':
            self.optimizer = torch.optim.Adam(self.model.parameters(), lr = params.lr)
       
        if D.is_initialized():
            D.barrier()  # 默认组
            _broadcast_params_once(self.model)  # 只做这一件事
            D.barrier()  # 默认组
            
        if params.enable_amp == True:
            self.gscaler = amp.GradScaler()

        # 对于模型并行，只有在data parallel group内使用DDP
        if D.is_initialized():
            if not self.use_parallel:  # 只有在不使用模型并行时才用DDP
                self.model = DDP(
                    self.model,
                    device_ids=[params.local_rank],
                    output_device=[params.local_rank],
                    find_unused_parameters=True
                )
                
        # Load data
        logging.info('rank %d, begin data loader init' % world_rank)
        self.train_data_loader, self.train_dataset, self.train_sampler = get_data_loader(
                params, 
                train_data_path,
                D.is_initialized(),
                train=True)
        self.valid_data_loader, self.valid_dataset, self.valid_sampler = get_data_loader(
                params, 
                valid_data_path,
                D.is_initialized(), 
                train=True)


        self.iters = 0
        self.startEpoch = 0

        if (params.multi_steps_finetune == 1) and (params.resuming):
            logging.info("Loading checkpoint %s" % params.checkpoint_path)
            self.restore_checkpoint(params.checkpoint_path)

        if params.multi_steps_finetune > 1:
            logging.info("Starting from pretrained one-step model at %s"%params.pretrained_ckpt_path)
            self.restore_checkpoint(params.pretrained_ckpt_path)
            self.iters = 0
            self.startEpoch = 0
            logging.info("Adding %d epochs specified in config file for refining pretrained model"%params.finetune_max_epochs)
            params['max_epochs'] = params.finetune_max_epochs

        self.epoch = self.startEpoch

        if params.scheduler == 'CosineAnnealingLR': 
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    self.optimizer, 
                    T_max=params.max_epochs,
                    last_epoch=self.startEpoch - 1
            )
        else:
            self.scheduler = None

        if params.log_to_screen:
            logging.info("Number of trainable model parameters: {}".format(self.count_parameters()))
            if self.use_parallel:
                logging.info(f"Using parallel training: TP={tensor_parallel_size}, CP={context_parallel_size}")


    def log_model_params_stats(self, prefix=""):
        """
        输出模型参数统计信息：
        - 参数名
        - 形状
        - dtype
        - mean / std / min / max
        - 总参数量
        """
        from torch import Tensor

        state_dict = self.model.module.state_dict() if isinstance(self.model, DDP) else self.model.state_dict()

        print(f"\n==== {prefix} Model Parameter Statistics (Rank {self.world_rank}) ====")
        total_params = 0
        for name, tensor in state_dict.items():
            if not isinstance(tensor, Tensor):
                continue
            arr = tensor.detach().float().cpu()
            mean_val = arr.mean().item()
            std_val = arr.std().item()
            min_val = arr.min().item()
            max_val = arr.max().item()
            numel_val = arr.numel()
            total_params += numel_val
            print(f"{name:60s} {str(tuple(arr.shape)):20s} {str(arr.dtype):8s} "
                  f"numel={numel_val:<10d} mean={mean_val:.6g} std={std_val:.6g} min={min_val:.6g} max={max_val:.6g}")
        print(f"Total parameters: {total_params:,d}")
        print(f"==== End of {prefix} Stats ====\n")

    def switch_off_grad(self, model):
        for param in model.parameters():
            param.requires_grad = False

    def train(self):
        if self.params.log_to_screen:
            logging.info("Starting Training Loop...")

        best_valid_loss = 1.e6
        for epoch in range(self.startEpoch, self.params.max_epochs):
            if D.is_initialized():
                self.train_sampler.set_epoch(epoch)
                self.valid_sampler.set_epoch(epoch)

            start = time.time()
            tr_time, data_time, step_time, train_logs = self.train_one_epoch() 
            valid_time, valid_logs = self.validate_one_epoch()

            if self.params.scheduler == 'CosineAnnealingLR':
                self.scheduler.step()
                if self.epoch >= self.params.max_epochs:
                    logging.info('Time taken for epoch {} is {} sec'.format(epoch + 1, time.time() - start))
                    logging.info('lr for epoch {} is {}'.format(epoch + 1, self.optimizer.param_groups[0]['lr']))
                    logging.info('train data time={}, train per epoch time={}, train per step time={}, valid time={}'.format(data_time, tr_time, step_time, valid_time))
                    logging.info('Train loss: {}. Valid loss: {}'.format(train_logs['train_loss'], valid_logs['valid_loss']))
                    logging.info("Terminating training after reaching params.max_epochs while LR scheduler is set to CosineAnnealingLR")
                    exit()

            # if self.world_rank == 0:
            #     if self.params.save_checkpoint:
            #         # checkpoint at the end of every epoch
            #         self.save_checkpoint(self.params.checkpoint_path)
            #         if valid_logs['valid_loss'] <= best_valid_loss:
            #             logging.info('Val loss improved from {} to {}'.format(best_valid_loss, valid_logs['valid_loss']))
            #             self.save_checkpoint(self.params.best_checkpoint_path)
            #             best_valid_loss = valid_logs['valid_loss']
            # 改成（所有 rank 都调用 save_checkpoint；是否打 tar/复制在 save_checkpoint 内部已处理）
            # if is_main():
            if self.params.save_checkpoint:
                self.save_checkpoint(self.params.checkpoint_path)

                # 最优 ckpt 只需要 rank0 判定一次，然后广播一个标志，让所有 rank 都各自保存“best”分片
                do_best = torch.tensor([0], device=self.device)
                if self.world_rank == 0 and valid_logs['valid_loss'] <= best_valid_loss:
                    best_old, best_new = best_valid_loss, valid_logs['valid_loss']
                    logging.info(f'Val loss improved from {best_old} to {best_new}')
                    best_valid_loss = best_new
                    do_best[0] = 1

                if D.is_initialized():
                    D.broadcast(do_best, src=0)

                if do_best.item() == 1:
                    self.save_checkpoint(self.params.best_checkpoint_path)

            if self.params.log_to_screen:
                logging.info('Time taken for epoch {} is {} sec'.format(epoch + 1, time.time() - start))
                logging.info('lr for epoch {} is {}'.format(epoch + 1, self.optimizer.param_groups[0]['lr']))
                logging.info('train data time={}, train per epoch time={}, train per step time={}, valid time={}'.format(data_time, tr_time, step_time, valid_time))
                logging.info('Train loss: {}. Valid loss: {}'.format(train_logs['train_loss'], valid_logs['valid_loss']))

            torch.cuda.empty_cache()
            gc.collect()

    def train_one_epoch(self):
        self.epoch += 1
        tr_time = 0
        data_time = 0
        self.model.train()

        steps_in_one_epoch = 0
        for i, data in enumerate(self.train_data_loader, 0):
            self.iters += 1
            steps_in_one_epoch += 1 

            data_start = time.time()
            (inp, tar) = data
            data_time += time.time() - data_start

            tr_start = time.time()
            self.model.zero_grad()

            num_steps = params.multi_steps_finetune

            with amp.autocast(self.params.enable_amp):
                gen_prev = None
                loss = 0.0
                cw_loss = 0.0

                for step_idx in range(num_steps):
                    if step_idx == 0:
                        inp_step_1 = inp.to(self.device, dtype = torch.float32)
                        if params.multi_steps_finetune == 1:
                            gen_cur = self.model(inp_step_1)
                        else:
                            gen_cur = checkpoint.checkpoint(self.model, inp_step_1, use_reentrant=False)
                    else:
                        gen_cur = checkpoint.checkpoint(self.model, gen_prev, use_reentrant=False)

                    if params.multi_steps_finetune == 1:
                        tar_step = tar[:, self.params.out_channels].to(self.device, dtype=torch.float)
                    else:
                        tar_step = tar[:, step_idx, self.params.out_channels].to(self.device, dtype=torch.float)
                        
                    if self.params.use_loss_scaler_from_metnet3:
                        gen_cur = self.mse_loss_scaler(gen_cur)

                    loss_step, cw_loss_step = self.loss_obj(gen_cur, tar_step)

                    loss += loss_step
                    cw_loss += cw_loss_step
                    if step_idx == 0:
                        del inp
                        mse1 = torch.mean((gen_cur - tar_step) ** 2).item()

                    gen_prev = gen_cur
                    del tar_step, gen_cur
                del gen_prev
                
            # 反向与优化
            if self.params.enable_amp:
                self.gscaler.scale(loss).backward()
                # unscale 后再做任何基于梯度的操作/通信
                self.gscaler.unscale_(self.optimizer)

                if D.is_initialized():
                    _avg_grads_across_groups(self.model)

                self.gscaler.step(self.optimizer)
                self.gscaler.update()
            else:
                loss.backward()

                if D.is_initialized():
                    _avg_grads_across_groups(self.model)

                self.optimizer.step()
            print('1_step_mse:', mse1, '1_step_mse:', mse1)
                
            if self.params.enable_amp:
                self.gscaler.update()

            break

            tr_time += time.time() - tr_start

        logs = {'train_loss': loss}

        for vi, v in enumerate(self.params.out_variables):
            logs[f'{v}_train_loss'] = cw_loss[vi]

        if D.is_initialized():
            for key in sorted(logs.keys()):
                D.all_reduce(logs[key].detach())
                logs[key] = float(logs[key] / D.get_world_size())

        # time of one step in epoch
        step_time = tr_time / steps_in_one_epoch

        return tr_time, data_time, step_time, logs

    def validate_one_epoch(self):
        logging.info('validating...')
        self.model.eval()

        valid_buff  = torch.zeros((3+self.params.N_out_channels), dtype=torch.float32, device=self.device)
        valid_loss  = valid_buff[0].view(-1) # 0
        valid_l1    = valid_buff[1].view(-1) # 0
        valid_steps = valid_buff[-1].view(-1) # 0

        valid_start = time.time()
        with torch.no_grad():
            for i, data in enumerate(self.valid_data_loader, 0):
                if i > 1:
                    break
                inp, tar = map(lambda x: x.to(self.device, dtype=torch.float), data)
                num_steps = params.multi_steps_finetune
                for step_idx in range(num_steps):
                    if step_idx == 0:
                        inp_step_1 = inp.to(self.device, dtype = torch.float32)
                        gen_cur = self.model(inp_step_1)
                    else:
                        gen_cur = self.model(gen_prev)
                        
                    if params.multi_steps_finetune == 1:
                        tar_step = tar[:, self.params.out_channels].to(self.device, dtype=torch.float)
                    else:
                        tar_step = tar[:, step_idx, self.params.out_channels].to(self.device, dtype=torch.float)
                    if step_idx == 0:
                        del inp_step_1
                    gen_prev = gen_cur

                    if step_idx == params.multi_steps_finetune - 1:
                        gen, tar = gen_cur, tar_step
                        
                    del tar_step, gen_cur
                del gen_prev
                    
                gen = gen.to(self.device, dtype=torch.float)

                _, cw_valid_loss = self.loss_obj(gen, tar)
                valid_loss_ = torch.mean((gen[:, :, :, :] - tar[:, :, :, :]) ** 2).item()
                valid_loss += valid_loss_
                valid_l1   += nn.functional.l1_loss(gen, tar)

                for vi, v in enumerate(self.params.out_variables):
                    valid_buff[vi+2] += cw_valid_loss[vi]

                valid_steps += 1.
                del inp, gen, tar

                # save fields for vis before log norm
                os.makedirs(params['experiment_dir'] + "/" + str(i), exist_ok =True)

        if D.is_initialized():
            D.all_reduce(valid_buff)

        # divide by number of steps
        valid_buff[0:-1] = valid_buff[0:-1] / valid_buff[-1] # loss/steps, l1/steps
        valid_buff_cpu = valid_buff.detach().cpu().numpy()

        valid_time = time.time() - valid_start
        
        logs = {'valid_loss': valid_buff_cpu[0],
                'valid_l1':   valid_buff_cpu[1]}
        for vi, v in enumerate(self.params.out_variables):
            logs[f'{v}_valid_loss'] = valid_buff_cpu[vi+2]

        return valid_time, logs

    # def save_checkpoint(self, checkpoint_path, model=None):
    #     """ We intentionally require a checkpoint_dir to be passed
    #         in order to allow Ray Tune to use this function """

    #     if not model:
    #         model = self.model

    #     torch.save({'iters': self.iters, 'epoch': self.epoch, 'model_state': model.state_dict(),
    #                 'optimizer_state_dict': self.optimizer.state_dict()}, checkpoint_path)
    
    def save_checkpoint(self, checkpoint_path, model=None):
        """
        多机多卡按卡切片保存（D = torch.distributed）：
        - 分片保存在 {ckpt_dir}/epXXXX/ 目录
        - 仅各 DP 组 leader 保存 optimizer
        - rank0 轮询等齐所有分片；可选打 tar 到 epXXXX/ 下
        - 兼容：rank0 仍把自己分片复制到 checkpoint_path
        - 额外：rank0 维护 {ckpt_dir}/latest -> epXXXX/ 的符号链接
        """


        def _r():
            return D.get_rank() if D.is_initialized() else 0

        def _w():
            return D.get_world_size() if D.is_initialized() else 1

        def _dbg(msg):
            print(f"[R{_r():05d}] {msg}", flush=True)

        def _try_get_tp_cp():
            try:
                from models.parallel_utils import (
                    get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size,
                    get_context_parallel_rank, get_context_parallel_world_size
                )
                return (get_tensor_model_parallel_rank(), get_tensor_model_parallel_world_size(),
                        get_context_parallel_rank(), get_context_parallel_world_size())
            except Exception:
                return None

        def _compute_ranks(tp_size, cp_size, world, grank):
            mp = max(1, tp_size * cp_size)
            dp_size = max(1, world // mp)
            dp_rank = grank // mp
            rem = grank % mp
            tp_rank = rem % tp_size
            cp_rank = (rem // tp_size) % cp_size
            dp_leader = (grank == dp_rank * mp)
            return dict(tp_size=tp_size, cp_size=cp_size, dp_size=dp_size,
                        tp_rank=tp_rank, cp_rank=cp_rank, dp_rank=dp_rank,
                        dp_leader=dp_leader)

        if model is None:
            model = self.model

        tpcp = _try_get_tp_cp()
        if tpcp is not None:
            tp_rank, tp_size, cp_rank, cp_size = tpcp
        else:
            tp_size = getattr(self, "tensor_parallel_size", 1)
            cp_size = getattr(self, "context_parallel_size", 1)

        world = _w()
        grank = _r()
        ranks = _compute_ranks(tp_size, cp_size, world, grank)

        # 原目录（通常 .../training_checkpoints/ckpt.tar）
        ckpt_dir = os.path.dirname(checkpoint_path)
        os.makedirs(ckpt_dir, exist_ok=True)

        # 本 epoch 子目录
        step_tag = f"ep{self.epoch:04d}"
        epoch_dir = os.path.join(ckpt_dir, step_tag)
        os.makedirs(epoch_dir, exist_ok=True)

        shard_name = f"mp_rank_{grank:05d}_tp{ranks['tp_rank']}_cp{ranks['cp_rank']}_{step_tag}.pt"
        shard_path = os.path.join(epoch_dir, shard_name)

        # state_dict
        state_dict = model.module.state_dict() if isinstance(model, DDP) else model.state_dict()
        payload = {
            "iters": self.iters,
            "epoch": self.epoch,
            "model_state": state_dict,
            "meta": {
                "global_rank": grank, "world_size": world,
                "tp_rank": ranks["tp_rank"], "tp_size": ranks["tp_size"],
                "cp_rank": ranks["cp_rank"], "cp_size": ranks["cp_size"],
                "dp_rank": ranks["dp_rank"], "dp_size": ranks["dp_size"],
            }
        }
        if ranks["dp_leader"] and hasattr(self, "optimizer") and self.optimizer is not None:
            payload["optimizer_state_dict"] = self.optimizer.state_dict()

        # 保存分片
        _dbg(f"save -> {shard_path}")
        try:
            torch.save(payload, shard_path)
        except Exception as e:
            _dbg(f"torch.save failed: {e}")
            try:
                if D.is_initialized():
                    D.abort(-1)
            finally:
                raise
        _dbg(f"done save -> {shard_path}")

        # 兼容老路径：rank0 的分片复制到 checkpoint_path（注意它仅是一片）
        if grank == 0:
            try:
                shutil.copyfile(shard_path, checkpoint_path)
                _dbg(f"copied rank0 shard -> {checkpoint_path}")
            except Exception as e:
                _dbg(f"copy rank0 shard to ckpt.tar failed: {e}")

        # rank0 轮询等待所有分片
        if grank == 0 and world > 1:
            expect = [f"mp_rank_{r:05d}_tp{(r % tp_size)}_cp{((r // tp_size) % cp_size)}_{step_tag}.pt"
                    for r in range(world)]
            t0, timeout_s = time.time(), 900
            while True:
                ok = True
                missing = []
                for fn in expect:
                    if not os.path.exists(os.path.join(epoch_dir, fn)):
                        ok = False
                        missing.append(fn)
                if ok:
                    _dbg(f"all shards ready ({len(expect)}) in {epoch_dir}")
                    break
                if time.time() - t0 > timeout_s:
                    raise RuntimeError(f"waiting shards timeout, missing: {missing}")
                time.sleep(1)

        # 轻量同步
        if D.is_initialized():
            try:
                if hasattr(D, "monitored_barrier"):
                    D.monitored_barrier(timeout=datetime.timedelta(seconds=600))
                else:
                    D.barrier()
            except Exception as e:
                _dbg(f"barrier warn: {e}")

        # rank0 打 tar 与 index 到 epoch_dir
        if grank == 0:
            try:
                index = {
                    "step_tag": step_tag,
                    "world_size": world,
                    "tp_size": tp_size,
                    "cp_size": cp_size,
                    "dp_size": ranks["dp_size"],
                    "files": [f"mp_rank_{r:05d}_tp{(r % tp_size)}_cp{((r // tp_size) % cp_size)}_{step_tag}.pt"
                            for r in range(world)]
                }
                index_path = os.path.join(epoch_dir, "index.json")
                with open(index_path, "w") as f:
                    json.dump(index, f, indent=2)

                tar_name = os.path.join(epoch_dir, f"{step_tag}_world{world}_tp{tp_size}_cp{cp_size}.tar")
                with tarfile.open(tar_name, "w") as tar:
                    for fn in index["files"]:
                        fp = os.path.join(epoch_dir, fn)
                        if os.path.isfile(fp):
                            tar.add(fp, arcname=os.path.basename(fp))
                    tar.add(index_path, arcname="index.json")
                _dbg(f"packed -> {tar_name}")
            except Exception as e:
                _dbg(f"pack tar failed: {e}")

            # 维护 latest 符号链接
            try:
                latest_link = os.path.join(ckpt_dir, "latest")
                if os.path.islink(latest_link) or os.path.exists(latest_link):
                    try:
                        os.remove(latest_link)
                    except Exception:
                        pass
                os.symlink(step_tag, latest_link)  # 相对链接，指向 epXXXX/
                _dbg(f"latest -> {step_tag}")
            except Exception as e:
                _dbg(f"set latest symlink failed: {e}")


    def restore_checkpoint(self, checkpoint_path):
        """ We intentionally require a checkpoint_dir to be passed
            in order to allow Ray Tune to use this function """
        checkpoint = torch.load(checkpoint_path, map_location='cuda:{}'.format(self.params.local_rank))
        try:
            self.model.load_state_dict(checkpoint['model_state'])
        except:
            new_state_dict = OrderedDict()
            for key, val in checkpoint['model_state'].items():
                name = key[7:]
                new_state_dict[name] = val
            self.model.load_state_dict(new_state_dict)
        self.iters = checkpoint['iters']
        self.startEpoch = checkpoint['epoch']
        if self.params.resuming:  
        # restore checkpoint is used for finetuning as well as resuming. 
        # If finetuning (i.e., not resuming), restore checkpoint does not load optimizer state, instead uses config specified lr.
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_num", default='00', type=str)
    parser.add_argument("--yaml_config", default='./config/Model.yaml', type=str)  
    parser.add_argument("--multi_steps_finetune", default=1, type=int)  
    parser.add_argument("--finetune_max_epochs", default=50, type=int)
    parser.add_argument("--batch_size", default=16, type=int)
    parser.add_argument("--config", default='AFNO', type=str)
    parser.add_argument("--enable_amp", action='store_true')
    parser.add_argument("--epsilon_factor", default=0, type=float)
    parser.add_argument("--local_rank", default=-1, type=int, help='node rank for distributed training')
    
    # 新增并行化参数
    parser.add_argument("--use_parallel", action='store_true', help='Enable model parallelism')
    parser.add_argument("--tensor_parallel_size", default=1, type=int, help='Tensor parallel size')
    parser.add_argument("--context_parallel_size", default=1, type=int, help='Context parallel size')
    
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    yaml_path = os.path.join(script_dir, args.yaml_config)
    params = YParams(os.path.abspath(yaml_path), args.config, True)
    params['epsilon_factor'] = args.epsilon_factor
    params['multi_steps_finetune'] = args.multi_steps_finetune
    params['finetune_max_epochs']  = args.finetune_max_epochs

    params['world_size'] = 1
    if 'WORLD_SIZE' in os.environ:
        params['world_size'] = int(os.environ['WORLD_SIZE']) # 进程组中的进程数
    print('world_size :', params['world_size'])

    print('Initialize distributed process group...')
    D.init_process_group(backend='nccl')
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    params['local_rank'] = local_rank  # GPU ID

    torch.backends.cudnn.benchmark = True
    world_rank = D.get_rank()

    params['global_batch_size'] = args.batch_size
    params['batch_size'] = int(args.batch_size // params['world_size'])  # batch size must be divisible by the number of gpu's
    params['enable_amp'] = args.enable_amp  # Automatic Mixed Precision Training

    if params['multi_steps_finetune'] > 1:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        exp_dir_path = os.path.join(script_dir, params.exp_dir)
        pretrained_expDir = os.path.join(exp_dir_path, args.config, str(args.run_num))
        multi_steps = params['multi_steps_finetune']
        if params['multi_steps_finetune'] > 2:
            params['pretrained_ckpt_path'] = os.path.join(pretrained_expDir, f'{multi_steps-1}_steps_finetune/training_checkpoints/best_ckpt.tar')
        else:
            params['pretrained_ckpt_path'] = os.path.join(pretrained_expDir, 'training_checkpoints/best_ckpt.tar')

        expDir = os.path.join(pretrained_expDir, f'{multi_steps}_steps_finetune')
        if world_rank == 0:
            os.makedirs(expDir, exist_ok=True)
            os.makedirs(os.path.join(expDir, 'training_checkpoints/'), exist_ok=True)

        params['experiment_dir'] = os.path.abspath(expDir)
        params['checkpoint_path'] = os.path.join(expDir, 'training_checkpoints/ckpt.tar') 
        params['best_checkpoint_path'] = os.path.join(expDir, 'training_checkpoints/best_ckpt.tar')

        params['resuming'] = True
    else:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        exp_dir_path = os.path.join(script_dir, params.exp_dir)
        expDir = os.path.join(exp_dir_path, args.config, str(args.run_num))
        if world_rank == 0:
            os.makedirs(expDir, exist_ok =True)
            os.makedirs(os.path.join(expDir, 'training_checkpoints/'), exist_ok =True)
            copyfile(os.path.abspath(args.yaml_config), os.path.join(expDir, 'config.yaml'))

        params['experiment_dir'] = os.path.abspath(expDir)
        params['checkpoint_path'] = os.path.join(expDir, 'training_checkpoints/ckpt.tar') 
        params['best_checkpoint_path'] = os.path.join(expDir, 'training_checkpoints/best_ckpt.tar')

        args.resuming = True if os.path.isfile(params.checkpoint_path) else False
        params['resuming'] = args.resuming
  
    if world_rank == 0:
        logging_utils.log_to_file(logger_name=None, log_filename=os.path.join(expDir, 'train.log'))
        logging_utils.log_versions()
        params.log()

    params['log_to_screen'] = (world_rank == 0) and params['log_to_screen']

    params['in_channels'] = np.array(params['in_channels'])
    params['out_channels'] = np.array(params['out_channels'])
    params['N_out_channels'] = len(params['out_channels'])
    params['N_in_channels'] = len(params['in_channels']) 

    if world_rank == 0:
        hparams = ruamelDict()
        yaml = YAML()
        for key, value in params.params.items():
            hparams[str(key)] = str(value)
        with open(os.path.join(expDir, 'hyperparams.yaml'), 'w') as hpfile:
            yaml.dump(hparams, hpfile)

    trainer = ParallelTrainer(
        params, 
        world_rank,
        use_parallel=args.use_parallel,
        tensor_parallel_size=args.tensor_parallel_size,
        context_parallel_size=args.context_parallel_size
    )
    trainer.train()
    logging.info('DONE ---- rank %d' % world_rank)
