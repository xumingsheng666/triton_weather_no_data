# tools/debug_dist_single.py
import os, torch, torch.distributed as dist

def main():
    import datetime
    dist.init_process_group(backend="nccl", timeout=datetime.timedelta(seconds=300))
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)

    # allreduce 自检
    x = torch.ones(1, device="cuda") * (rank + 1)
    dist.all_reduce(x)  # sum
    if rank == 0:
        print(f"[R0] allreduce sum={x.item()} expect={world*(world+1)/2}")

    # broadcast 自检
    t = torch.tensor([rank], device="cuda")
    if rank == 0:
        t += 1000
    dist.broadcast(t, src=0)
    assert t.item() == 1000, f"broadcast failed at rank {rank}"

    dist.barrier()
    if rank == 0:
        print("[R0] barrier ok")

    dist.destroy_process_group()

if __name__ == "__main__":
    main()
