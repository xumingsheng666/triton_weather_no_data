#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import time
import glob
import json
import h5py
import logging
import argparse
import numpy as np
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.distributed as dist

sys.path.append(os.path.dirname(os.path.realpath(__file__)) + '/../')
from my_utils.YParams import YParams
from my_utils.data_loader import get_data_loader
from my_utils import logging_utils
logging_utils.config_logger()

# --------------- 分布式工具 ---------------
def ddp_init():
    if dist.is_available() and not dist.is_initialized():
        backend = 'nccl' if torch.cuda.is_available() else 'gloo'
        dist.init_process_group(backend=backend, timeout=torch.distributed.timedelta(seconds=1800))
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(device)
    return rank, world, local_rank, device

def is_main():
    return (not dist.is_initialized()) or dist.get_rank() == 0

def barrier():
    if dist.is_initialized():
        dist.barrier()

# --------------- 模型与权重 ---------------
def load_model(model, checkpoint_file):
    ckpt = torch.load(checkpoint_file, map_location="cpu")
    # 兼容 {"model": state} 或 {"model_state": ...}
    state = ckpt.get("model_state", ckpt.get("model", ckpt))
    # 去常见前缀
    new_state = OrderedDict()
    for k, v in state.items():
        nk = k
        for pref in ("module.", "model."):
            if nk.startswith(pref):
                nk = nk[len(pref):]
        new_state[nk] = v
    missing, unexpected = model.load_state_dict(new_state, strict=False)
    if is_main():
        if missing:
            logging.info(f"[load] missing keys (show 8): {missing[:8]}")
        if unexpected:
            logging.info(f"[load] unexpected keys (show 8): {unexpected[:8]}")
    model.eval()
    return model

# --------------- 准备数据与模型 ---------------
def setup(params, device):
    # 仅用于获取图像尺寸等元信息
    valid_loader, valid_dataset = get_data_loader(params, params.test_data_path,
                                                  dist.is_initialized(), train=False)
    params.img_shape_x = int(valid_dataset.img_shape_x)
    params.img_shape_y = int(valid_dataset.img_shape_y)

    in_channels  = np.array(params.in_channels, dtype=int)
    out_channels = np.array(params.out_channels, dtype=int)
    params['N_in_channels']  = len(in_channels)
    params['N_out_channels'] = len(out_channels)

    if params.normalization == 'zscore':
        params.means = np.load(params.global_means_path)
        params.stds  = np.load(params.global_stds_path)

    if params.nettype == 'Triton':
        from models.Triton import Triton as Model
    else:
        raise NotImplementedError("only Triton is supported here")

    model = Model(params).to(device)
    ckpt_path = params['best_checkpoint_path']
    if is_main():
        logging.info(f'Loading model checkpoint from {ckpt_path}')
    model = load_model(model, ckpt_path)

    files_paths = sorted(glob.glob(os.path.join(params.test_data_path, "*.h5")))
    assert len(files_paths) > 0, f"No .h5 found in {params.test_data_path}"
    # 维持与你原脚本一致：选第一个文件
    if is_main():
        logging.info(f'Inference data from {files_paths[0]}')
    valid_data_full = h5py.File(files_paths[0], 'r')['fields']  # [T, C, H, W]

    return valid_data_full, model

# --------------- 自回归推理 ---------------
@torch.no_grad()
def autoregressive_inference(params, init_condition, valid_data_full, model, device):
    icd = int(init_condition)
    dt         = int(params.dt)
    pred_len   = int(params.prediction_length // dt)
    n_history  = int(params.n_history)
    H, W       = int(params.img_shape_x), int(params.img_shape_y)
    in_ch      = np.array(params.in_channels, dtype=int)
    out_ch     = np.array(params.out_channels, dtype=int)

    # 简化：要求自回归 feedback in==out。如果不等，需要显式映射，这里直接断言。
    assert np.array_equal(in_ch, out_ch), "in_channels must equal out_channels for autoregressive feedback."

    total_needed = n_history + 1 + pred_len
    frames = valid_data_full[icd : icd + total_needed * dt : dt]         # [T_sel, C_all, H_all, W_all]
    frames = frames[:, in_ch, :H, :W]                                    # [T_sel, C, H, W]
    frames = np.nan_to_num(frames, nan=0.0)

    if params.normalization == 'zscore':
        means = params.means[in_ch, ...]
        stds  = params.stds[in_ch,  ...]
        frames = (frames - means) / (stds + 1e-6)

    frames   = torch.as_tensor(frames, dtype=torch.float32, device=device)
    history  = frames[:n_history+1].contiguous()                          # [n_hist+1, C, H, W]
    gt_out   = frames[n_history+1 : n_history+1 + pred_len].contiguous()  # [T, C, H, W]
    seq_pred = torch.zeros((pred_len, len(out_ch), H, W),
                           dtype=torch.float32, device=device)

    for t in range(pred_len):
        # 模型接口：输入 [n_hist+1, C, H, W] -> 输出 [C, H, W]
        next_pred = model(history)
        seq_pred[t].copy_(next_pred)
        if n_history > 0:
            history = torch.cat([history[1:], next_pred.unsqueeze(0)], dim=0)
        else:
            history = next_pred.unsqueeze(0)

    if params.normalization == 'zscore':
        means_out = torch.as_tensor(params.means[out_ch, ...], dtype=torch.float32, device=device)
        stds_out  = torch.as_tensor(params.stds[out_ch,  ...], dtype=torch.float32, device=device)
        seq_pred = seq_pred * (stds_out + 1e-6) + means_out
        gt_out   = gt_out   * (stds_out + 1e-6) + means_out

    seq_real_np = gt_out.detach().cpu().numpy()[None, ...]   # [1, T, C, H, W]
    seq_pred_np = seq_pred.detach().cpu().numpy()[None, ...] # [1, T, C, H, W]
    return seq_real_np, seq_pred_np

# --------------- 主程序 ---------------
def shard_indices(all_ics, rank, world):
    # 均匀切分（保持原顺序）
    return all_ics[rank::world]

def save_rank_results(save_dir, rank, seq_real_list, seq_pred_list, ics_list):
    os.makedirs(save_dir, exist_ok=True)
    out_path = os.path.join(save_dir, f"results_rank{rank}.h5")
    with h5py.File(out_path, "w") as f:
        # 堆叠为 [N, T, C, H, W]
        real = np.concatenate(seq_real_list, axis=0) if len(seq_real_list) else np.zeros((0,))
        pred = np.concatenate(seq_pred_list, axis=0) if len(seq_pred_list) else np.zeros((0,))
        f.create_dataset("ground_truth", data=real, dtype=np.float32)
        f.create_dataset("predicted",    data=pred, dtype=np.float32)
        f.create_dataset("ics",          data=np.array(ics_list, dtype=np.int64))
    return out_path

def merge_results(save_dir, final_path, world):
    # 收集各 rank 文件，按 ics 升序合并
    parts = []
    for r in range(world):
        p = os.path.join(save_dir, f"results_rank{r}.h5")
        with h5py.File(p, "r") as f:
            gt  = f["ground_truth"][:]
            pr  = f["predicted"][:]
            ics = f["ics"][:]
            parts.append((ics, gt, pr))
    # 依据 ics 排序并拼接
    parts.sort(key=lambda x: x[0][0] if len(x[0]) else 0)
    ics_all  = np.concatenate([p[0] for p in parts], axis=0)
    gt_all   = np.concatenate([p[1] for p in parts], axis=0)
    pred_all = np.concatenate([p[2] for p in parts], axis=0)

    with h5py.File(final_path, "w") as f:
        f.create_dataset("ground_truth", data=gt_all,   maxshape=(None,)+gt_all.shape[1:],   dtype=np.float32)
        f.create_dataset("predicted",    data=pred_all, maxshape=(None,)+pred_all.shape[1:], dtype=np.float32)
        f.create_dataset("ics",          data=ics_all,  dtype=np.int64)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_dir", default='./exp', type=str)
    parser.add_argument("--config", default='OneForecast', type=str)
    parser.add_argument("--run_num", default='00', type=str)
    parser.add_argument("--prediction_length", default=41, type=int)
    parser.add_argument("--finetune_dir", default='', type=str)
    parser.add_argument("--ics_type", default='default', type=str)
    parser.add_argument("--year", default=2012, type=int)
    args = parser.parse_args()

    # 分布式初始化
    rank, world, local_rank, device = ddp_init()

    # 读取配置
    config_path = os.path.join(args.exp_dir, args.config, args.run_num, 'config.yaml')
    params = YParams(config_path, args.config)
    params['resuming']           = False
    params['interp']             = 0
    params['world_size']         = world
    params['local_rank']         = local_rank
    params['prediction_length']  = args.prediction_length
    params['year']               = args.year
    params['ics_type']           = args.ics_type
    params['multi_steps_finetune'] = 1

    torch.backends.cudnn.benchmark = True

    # 实验目录
    script_dir   = os.path.dirname(os.path.abspath(__file__))
    exp_dir_path = os.path.join(script_dir, params.exp_dir)
    if args.finetune_dir == '':
        expDir = os.path.join(exp_dir_path, args.config, str(args.run_num))
    else:
        expDir = os.path.join(exp_dir_path, args.config, str(args.run_num), args.finetune_dir)
    params['experiment_dir']       = expDir
    params['best_checkpoint_path'] = os.path.join(expDir, 'training_checkpoints/ep0004/full.pt')

    # 日志
    if is_main():
        logging.info(f'expDir: {expDir}')
        logging_utils.log_to_file(logger_name=None, log_filename=os.path.join(expDir, 'inference.log'))
        logging_utils.log_versions()
        params.log()

    # 初始条件列表
    if params["ics_type"] == 'default':
        all_ics = np.arange(0, 1300, 1, dtype=int)
    else:
        raise NotImplementedError
    local_ics = shard_indices(all_ics, rank, world)
    if is_main():
        logging.info(f"Total ICs: {len(all_ics)}; world={world}")
    logging.info(f"[rank {rank}] local ICs: {len(local_ics)}")

    # 准备数据与模型
    valid_data_full, model = setup(params, device)

    # 本 rank 推理并写临时结果
    seq_real_list, seq_pred_list, ics_done = [], [], []
    for i, ic_ in enumerate(local_ics):
        logging.info(f"[rank {rank}] IC {i+1}/{len(local_ics)} -> {ic_}")
        real, pred = autoregressive_inference(params, ic_, valid_data_full, model, device)
        seq_real_list.append(real)   # [1, T, C, H, W]
        seq_pred_list.append(pred)
        ics_done.append(ic_)

    tmp_save_dir = os.path.join(params['experiment_dir'], "_rank_parts")
    rank_out = save_rank_results(tmp_save_dir, rank, seq_real_list, seq_pred_list, ics_done)
    logging.info(f"[rank {rank}] wrote {rank_out}")

    barrier()

    # rank0 合并
    final_path = os.path.join(params['experiment_dir'], 'results.h5')
    if is_main():
        merge_results(tmp_save_dir, final_path, world)
        logging.info(f"[main] merged results -> {final_path}")

    barrier()

    # 清理可选：保留分片以便溯源，这里不删除

if __name__ == '__main__':
    main()
