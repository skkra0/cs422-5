import torch.distributed as dist
import torch.multiprocessing as mp
import os
import time
import sys
from typing import Callable

import algorithms.allgather as allgather

KB = 1024
MB = 1024 * KB

def size_label(size):
    return f"{size // MB}MB" if size >= MB else f"{size // KB}KB"

def run_process(rank: int, nproc: int, size: int, fn: Callable[[int, int, int], None], precomputed = None):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29500"
    dist.init_process_group("gloo", rank=rank, world_size=nproc)
    fn(rank, nproc, size, precomputed)

def run_test(nproc = 2, size = 1000, fn: Callable[[int, int, int], None] = allgather.ring):
  if nproc < 2:
    print("nproc must be at least 2", file=sys.stderr)
    return
  if size < 1000:
    print("size must be at least 1000", file=sys.stderr)
    return

  if fn == allgather.recursive_double and nproc & (nproc - 1) != 0:
    print("nproc must be a power of 2 for allgather.recursive_double")
    return

  print(f"[*] Starting test: nproc = {nproc} size = {size_label(size)} fn = {fn}")
  start = time.perf_counter()
  processes = []
  for rank in range(nproc):
    if fn == allgather.swing:
      have_at = allgather.swing_schedule(nproc)
      p = mp.Process(target = run_process, args = (rank, nproc, size, fn, have_at))
    else:
      p = mp.Process(target = run_process, args = (rank, nproc, size, fn))
    p.start()
    processes.append(p)
  for p in processes:
    p.join()
  end = time.perf_counter()
  elapsed_ms = (end - start) * 1000
  print(f"[*] Done in {elapsed_ms:.2f} ms")
  return elapsed_ms
