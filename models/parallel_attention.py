#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import re
import json
import argparse
import torch
from collections import OrderedDict, defaultdict

# ========= 规则：名字 → 拼接维度 =========
# 来自并行约定：
# - Column-parallel：沿 dim=0 拼接（如 qkv.weight、mlp.fc1.weight/bias）
# - Row-parallel   ：沿 dim=1 拼接（如 proj.weight、mlp.fc2.weight）
NAME_RULES = [
    # Attention
    (r"\.qkv\.weight$",        0),
    (r"\.qkv\.bias$",          0),
    (r"\.proj\.weight$",       1),
    # MLP
    (r"\.mlp\.fc1\.weight$",   0),
    (r"\.mlp\.fc1\.bias$",     0),
    (r"\.mlp\.fc2\.weight$",   1),
    # 说明：row-parallel 的 bias（如 .mlp.fc2.bias）通常只在 tp_rank=0 出现，不拼接
]

# ========= 工具函数 =========

def pick_dim_by_name(name: str):
    for pat, dim in NAME_RULES:
        if re.search(pat, name):
            return dim
    return None

def infer_dim_by_shapes(parts):
    """若只有某一维不同，就沿该维拼；否则返回 None。"""
    shapes = [tuple(p.shape) for p in parts]
    ref = shapes[0]
    diffs = [d for d in range(len(ref)) if any(s[d] != ref[d] for s in shapes)]
    if len(diffs) == 1:
        return diffs[0]
    return None

def tensors_allclose(a, b, rtol=1e-5, atol=1e-7):
    if a.shape != b.shape:
        return False
    # dtype 对齐
    if a.dtype != b.dtype and b.dtype.is_floating_point:
        b = b.to(a.dtype)
    try:
        return torch.allclose(a, b, rtol=rtol, atol=atol)
    except Exception:
        return False

def parse_tp_cp(fname):
    """
    解析文件名中的 tp 与 cp。
    例子：.../mp_rank_00003_tp1_cp1_ep0001.pt
    """
    m = re.search(r"tp(\d+)_cp(\d+)_", os.path.basename(fname))
    if not m:
        raise ValueError(f"cannot parse tp/cp from filename: {fname}")
    return int(m.group(1)), int(m.group(2))

def load_index(epoch_dir):
    idx_path = os.path.join(epoch_dir, "index.json")
    with open(idx_path, "r") as f:
        return json.load(f)

def gather_tp_shards(epoch_dir, files, prefer_cp=0):
    """
    从指定 cp_rank（默认 0）挑出一套完整的 tp 分片路径，返回按 tp_rank 排序后的列表。
    """
    table = defaultdict(dict)  # tp -> {cp: path}
    for fn in files:
        if not fn.endswith(".pt"):
            continue
        tp, cp = parse_tp_cp(fn)
        table[tp][cp] = os.path.join(epoch_dir, fn)

    tp_ranks = sorted(table.keys())
    paths = []
    for tp in tp_ranks:
        cp_map = table[tp]
        if prefer_cp in cp_map:
            paths.append(cp_map[prefer_cp])
        else:
            # 若没有 prefer_cp，则取最小 cp 的那份
            paths.append(cp_map[sorted(cp_map.keys())[0]])
    return paths, tp_ranks

def check_cp_equal(epoch_dir, files, sample_keys=10):
    """
    粗略检查不同 cp_rank 的同名参数是否一致（CP 应当不切权重）。
    仅抽查一个 tp_rank 的若干键。
    """
    any_pt = next((fn for fn in files if fn.endswith(".pt")), None)
    if any_pt is None:
        return True
    tp0, _ = parse_tp_cp(any_pt)

    cp_paths = []
    for fn in files:
        if not fn.endswith(".pt"):
            continue
        tp, cp = parse_tp_cp(fn)
        if tp == tp0:
            cp_paths.append((cp, os.path.join(epoch_dir, fn)))
    cp_paths.sort(key=lambda x: x[0])
    if len(cp_paths) <= 1:
        return True

    states = []
    for _, p in cp_paths:
        ckpt = torch.load(p, map_location="cpu")
        if "model_state" in ckpt:
            states.append(ckpt["model_state"])
        elif "model" in ckpt:
            states.append(ckpt["model"])
        else:
            raise KeyError(f"{p} does not contain 'model_state' or 'model'")

    keys = list(states[0].keys())[:sample_keys]
    for k in keys:
        ref = states[0][k]
        for s in states[1:]:
            if not tensors_allclose(ref, s[k]):
                return False
    return True

# ========= 合并逻辑 =========

def merge_epoch(epoch_dir, prefer_cp=0, cast=None, strict_cp_equal=False):
    idx = load_index(epoch_dir)
    files = idx["files"]
    tp_size = int(idx["tp_size"])

    # 可选检查：CP 权重是否一致
    cp_ok = check_cp_equal(epoch_dir, files)
    if strict_cp_equal and not cp_ok:
        raise RuntimeError("Parameters differ across cp groups. "
                           "Default assumption (CP does not shard weights) may be wrong.")

    # 按 tp_rank 收集分片路径并加载
    shard_paths, tp_ranks = gather_tp_shards(epoch_dir, files, prefer_cp=prefer_cp)
    if len(tp_ranks) != tp_size:
        raise RuntimeError(f"found {len(tp_ranks)} tp shards, expect {tp_size}")

    shards = [torch.load(p, map_location="cpu") for p in shard_paths]
    # 兼容不同键名
    sd_list = []
    for s in shards:
        if "model_state" in s:
            sd_list.append(s["model_state"])
        elif "model" in s:
            sd_list.append(s["model"])
        else:
            raise KeyError(f"{s.keys()} does not contain 'model_state' or 'model'")

    # 键的并集（row-parallel 的 bias 只在 tp_rank=0 出现）
    key_union = sorted(set().union(*[set(sd.keys()) for sd in sd_list]))

    merged = OrderedDict()
    for k in key_union:
        parts = [sd[k] for sd in sd_list if k in sd]  # 有些分片没有该键（如 row-parallel 的 bias）
        if len(parts) == 1:
            merged[k] = parts[0].clone()
            continue

        # 先按命名规则
        dim = pick_dim_by_name(k)
        if dim is None:
            # 再按形状差异
            dim = infer_dim_by_shapes(parts)

        if dim is None:
            # 若全部内容相等，取一份；否则报错
            same = all(tensors_allclose(parts[0], p) for p in parts[1:])
            if same:
                merged[k] = parts[0].clone()
            else:
                shapes = [tuple(p.shape) for p in parts]
                raise RuntimeError(f"cannot decide concat dim for {k}, shapes={shapes}")
        else:
            merged[k] = torch.cat(parts, dim=dim)

    # 可选精度转换
    if cast in ("fp16", "bf16"):
        to = {"fp16": torch.float16, "bf16": torch.bfloat16}[cast]
        for name, t in list(merged.items()):
            if torch.is_tensor(t) and torch.is_floating_point(t):
                merged[name] = t.to(to)

    meta = {**idx, "prefer_cp": prefer_cp, "cast": cast or "fp32"}
    return merged, meta, sd_list

# ========= 报告与调试 =========

def total_elems(sd: OrderedDict):
    return sum(v.numel() for v in sd.values() if torch.is_tensor(v))

def report_merge(sd_list, merged):
    """
    打印哪些键发生了拼接，哪些键只是副本（形状相同且内容全等）。
    """
    keys = sorted(set().union(*[set(sd.keys()) for sd in sd_list]))
    merged_cat = []
    merged_copy = []
    for k in keys:
        parts = [sd[k] for sd in sd_list if k in sd]
        if len(parts) <= 1:
            continue
        shapes = [tuple(p.shape) for p in parts]
        if any(s != shapes[0] for s in shapes):
            merged_cat.append((k, shapes))
        else:
            # 形状一致，再看内容是否全等
            same = all(tensors_allclose(parts[0], p) for p in parts[1:])
            if same:
                merged_copy.append((k, shapes[0]))
            else:
                # 形状相同但内容不同，通常不该发生（可能是需要拼接却没有规则）
                merged_cat.append((k + " [SHAPE_EQ_CONTENT_DIFF]", shapes))

    print(f"[report] concatenated keys: {len(merged_cat)}")
    for k, shapes in merged_cat[:16]:
        print("  ", k, "shapes:", shapes)
    print(f"[report] copied-only keys: {len(merged_copy)} (show 16)")
    for k, shp in merged_copy[:16]:
        print("  ", k, "shape:", shp)

def debug_tp_cp_map(epoch_dir):
    idx = load_index(epoch_dir)
    files = idx["files"]
    tp_to_cps = defaultdict(set)
    for fn in files:
        if fn.endswith(".pt"):
            tp, cp = parse_tp_cp(fn)
            tp_to_cps[tp].add(cp)
    print("[debug] tp->cp map:", {k: sorted(list(v)) for k, v in tp_to_cps.items()})
    return idx, files

# ========= 主入口 =========

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epoch_dir", required=True, help=".../training_checkpoints/ep0001")
    ap.add_argument("--out", default=None, help="输出文件路径，不给则写到 epoch_dir/full_epXXXX.pt")
    ap.add_argument("--prefer_cp", type=int, default=0, help="选择哪个 cp_rank 的分片来合并（CP 默认不切权重）")
    ap.add_argument("--cast", choices=["fp16", "bf16"], default=None, help="合并后可选转换精度保存")
    ap.add_argument("--strict_cp_equal", action="store_true", help="若不同 cp 的权重不一致则报错")
    args = ap.parse_args()

    # 打印 TP/CP 分布
    idx, files = debug_tp_cp_map(args.epoch_dir)

    # 先加载“待合并”的一套 TP 分片用于统计
    shard_paths, tp_ranks = gather_tp_shards(args.epoch_dir, files, prefer_cp=args.prefer_cp)
    shards = [torch.load(p, map_location="cpu") for p in shard_paths]
    sd_list_pre = []
    for s in shards:
        if "model_state" in s:
            sd_list_pre.append(s["model_state"])
        elif "model" in s:
            sd_list_pre.append(s["model"])
        else:
            raise KeyError(f"{s.keys()} does not contain 'model_state' or 'model'")

    # 合并
    merged, meta, sd_list = merge_epoch(args.epoch_dir, prefer_cp=args.prefer_cp,
                                        cast=args.cast, strict_cp_equal=args.strict_cp_equal)

    # 统计与报表
    def _numel_list(_sds):
        return [total_elems(sd) for sd in _sds]

    print(f"[debug] tp_ranks: {tp_ranks} (len={len(tp_ranks)})  tp_size from index: {idx.get('tp_size')}")
    print("[debug] per-shard numel:", _numel_list(sd_list_pre))
    print("[debug] merged numel  :", total_elems(merged))
    report_merge(sd_list, merged)

    # 输出
    if args.out is None:
        step_tag = meta.get("step_tag", os.path.basename(os.path.normpath(args.epoch_dir)))
        args.out = os.path.join(args.epoch_dir, f"full_{step_tag}.pt")
    torch.save({"model": merged, "meta": meta}, args.out)
    print(f"[merge] wrote -> {args.out}")

if __name__ == "__main__":
    main()
