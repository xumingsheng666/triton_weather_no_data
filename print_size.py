#!/usr/bin/env python3
import os, sys, io, tarfile
from collections import OrderedDict
import torch

def candidate_state_dict(obj):
    # 兼容常见保存格式：{'state_dict': ...}, {'model': {'model_state': ...}}, 直接 state_dict 等
    if isinstance(obj, dict):
        for k in ['state_dict', 'model_state', 'model_state_dict', 'model']:
            if k in obj and isinstance(obj[k], (dict, OrderedDict)):
                sd = obj[k]
                if isinstance(sd, dict) and 'model_state' in sd and isinstance(sd['model_state'], (dict, OrderedDict)):
                    sd = sd['model_state']
                return sd if isinstance(sd, (dict, OrderedDict)) else None
        # 可能直接就是 state_dict
        tensor_like = sum(hasattr(v, "shape") for v in obj.values())
        if tensor_like >= 5:
            return obj
    return None

def load_first_checkpoint_from_tar(tar_path):
    with tarfile.open(tar_path, "r") as tar:
        members = [m for m in tar.getmembers() if m.isfile()]
        members.sort(key=lambda m: m.size, reverse=True)  # 先试大的
        for m in members:
            f = tar.extractfile(m)
            if f is None:
                continue
            data = f.read()
            bio = io.BytesIO(data)
            try:
                ckpt = torch.load(bio, map_location="cpu")
            except Exception:
                continue
            sd = candidate_state_dict(ckpt)
            if sd is None and isinstance(ckpt, dict) and 'module' in ckpt:
                sd = candidate_state_dict(ckpt['module'])
            if sd is not None:
                return sd, m.name, [mm.name for mm in members]
    raise RuntimeError("未在 tar 中找到可加载的 torch checkpoint。")

def strip_prefix(sd):
    out = OrderedDict()
    for k, v in sd.items():
        nk = k
        for p in ("module.", "model."):
            if nk.startswith(p):
                nk = nk[len(p):]
        out[nk] = v
    return out

def sizeof_state_dict(sd):
    items = []
    total_params = 0
    total_bytes = 0
    for k, v in sd.items():
        if not hasattr(v, "shape"):
            continue  # 跳过非张量
        numel = v.numel()
        es = v.element_size()
        nbytes = numel * es
        items.append((k, tuple(v.shape), str(v.dtype), numel, es, nbytes))
        total_params += numel
        total_bytes += nbytes
    return items, total_params, total_bytes

def human_bytes(n):
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if n < 1024.0:
            return f"{n:.2f} {unit}"
        n /= 1024.0
    return f"{n:.2f} PB"

if __name__ == "__main__":
    tar_path = sys.argv[1] if len(sys.argv) > 1 else "../weather_0.25degree_cp_tp_huige_ori/exp/Triton/20250812-140720/training_checkpoints/ckpt.tar"
    sd, member_name, all_names = load_first_checkpoint_from_tar(tar_path)
    sd = strip_prefix(sd)
    items, total_params, total_bytes = sizeof_state_dict(sd)

    print(f"已加载成员: {member_name}")
    print(f"参数总数: {total_params:,}")
    print(f"权重总大小: {human_bytes(total_bytes)}  (按实际dtype字节数累计)")
    print("\n前20个最大张量：")
    items.sort(key=lambda x: x[-1], reverse=True)
    for k, shape, dtype, numel, es, nbytes in items[:20]:
        print(f"{k:60} {str(shape):>20} {dtype:>12}  numel={numel:,}  size={human_bytes(nbytes)}")
