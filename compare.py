#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import re
import math
import torch

torch.set_grad_enabled(False)

def load_state_dict(path):
    obj = torch.load(path, map_location="cpu")
    if isinstance(obj, dict):
        # 兼容常见保存格式
        for k in ["state_dict", "model", "module", "model_state", "model_state_dict", "weights", "checkpoint", "state"]:
            if k in obj and isinstance(obj[k], dict):
                obj = obj[k]
                break
    if not isinstance(obj, dict):
        raise TypeError(f"{path}: 未能解析为 dict")
    sd = {}
    for k, v in obj.items():
        if isinstance(v, torch.Tensor):
            k2 = k[7:] if k.startswith("module.") else k
            sd[k2] = v.detach().cpu()
    return sd

def signature(sd):
    cnt = 0
    s = 0.0
    ss = 0.0
    for v in sd.values():
        if v.is_floating_point():
            x = v.double().view(-1)
            cnt += x.numel()
            s += x.sum().item()
            ss += (x * x).sum().item()
    mean = s / cnt if cnt else float("nan")
    var = ss / cnt - mean * mean if cnt else float("nan")
    std = math.sqrt(max(var, 0.0)) if cnt else float("nan")
    return cnt, mean, std

def compare_pair(name_a, sd_a, name_b, sd_b, rtol=1e-5, atol=1e-7, report_top=10):
    keys_a = set(sd_a.keys())
    keys_b = set(sd_b.keys())
    common = sorted(keys_a & keys_b)
    only_a = sorted(keys_a - keys_b)
    only_b = sorted(keys_b - keys_a)

    same_shape = []
    shape_mismatch = []
    for k in common:
        if sd_a[k].shape == sd_b[k].shape:
            same_shape.append(k)
        else:
            shape_mismatch.append((k, sd_a[k].shape, sd_b[k].shape))

    ok = 0
    bad = []
    for k in same_shape:
        ta = sd_a[k]
        tb = sd_b[k]
        if ta.dtype != tb.dtype:
            tb = tb.to(ta.dtype)
        close = torch.allclose(ta, tb, rtol=rtol, atol=atol)
        if close:
            ok += 1
        else:
            diff = (ta.double() - tb.double()).abs()
            maxd = diff.max().item()
            bad.append((k, maxd))

    total = len(same_shape)
    ratio = ok / total if total else 0.0

    print(f"\n=== 比较：{name_a}  vs  {name_b} ===")
    print(f"共有键：{len(common)}，形状一致：{total}，形状不一致：{len(shape_mismatch)}")
    print(f"缺失键：{len(only_a)}(仅A) / {len(only_b)}(仅B)")
    print(f"allclose 通过：{ok}/{total}，通过率：{ratio:.4f}  (rtol={rtol}, atol={atol})")

    if shape_mismatch:
        print(f"示例形状不一致：{shape_mismatch[:min(5, len(shape_mismatch))]}")
    if bad:
        bad.sort(key=lambda x: x[1], reverse=True)
        print(f"最大差异的 {min(report_top, len(bad))} 个张量：")
        for k, md in bad[:report_top]:
            print(f"  {k}: max|Δ|={md:.6g}")

def main():
    paths = [
        "exp/Triton/20250812-163733/training_checkpoints/ep0004/mp_rank_00000_tp0_cp0_ep0004.pt",
        "exp/Triton/20250812-163733/training_checkpoints/ep0004/mp_rank_00001_tp1_cp0_ep0004.pt",
        "exp/Triton/20250812-163733/training_checkpoints/ep0004/mp_rank_00002_tp0_cp1_ep0004.pt",
        "exp/Triton/20250812-163733/training_checkpoints/ep0004/mp_rank_00003_tp1_cp1_ep0004.pt",
    ]
    names = [os.path.basename(p) for p in paths]
    sds = []

    for p, n in zip(paths, names):
        print(f"加载 {n} ...")
        sd = load_state_dict(p)
        cnt, mean, std = signature(sd)
        print(f"参数统计：count={cnt}, mean={mean:.6g}, std={std:.6g}")
        sds.append(sd)

    # 逐个与第一个比
    for i in range(1, len(sds)):
        compare_pair(names[0], sds[0], names[i], sds[i])

    # 也可两两全比较
    for i in range(len(sds)):
        for j in range(i + 1, len(sds)):
            compare_pair(names[i], sds[i], names[j], sds[j])

if __name__ == "__main__":
    main()
