import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import os
import socket
import time
from datetime import timedelta
import sys
from typing import Callable

import algorithms.allgather as allgather

KB = 1024
MB = 1024 * KB

def size_label(size):
    return f"{size // MB}MB" if size >= MB else f"{size // KB}KB"

def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]

def run_process(rank: int, nproc: int, size: int, fn: Callable[[int, int, int], None], times, port, precomputed = None):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    # a fresh port per run so a run never collides with sockets left over from the previous one
    os.environ["MASTER_PORT"] = str(port)
    # connect a pair of ranks on their first send/recv instead of connecting every pair up front.
    # only gloo's TCP transport (Linux) supports this; the UV transport used on macOS rejects it.
    if sys.platform.startswith("linux"):
        os.environ["TORCH_GLOO_LAZY_INIT"] = "1"
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=nproc, timeout=timedelta(seconds=60))

    # warm-up run so the timed run doesn't include setting up connections
    fn(rank, nproc, 4, precomputed)
    dist.barrier()

    start = time.perf_counter()
    fn(rank, nproc, size, precomputed)
    times[rank] = (time.perf_counter() - start) * 1000

    # don't exit while other ranks may still be connecting to or talking with this one
    dist.barrier()
    dist.destroy_process_group()

ATTEMPTS = 3

def _launch(nproc, size, fn, precomputed):
  # fork shares the parent's already-imported torch instead of re-importing it per rank
  ctx = mp.get_context("fork")
  times = ctx.Array("d", nproc, lock=False)
  port = free_port()
  processes = [ctx.Process(target = run_process, args = (rank, nproc, size, fn, times, port, precomputed))
               for rank in range(nproc)]
  for p in processes:
    p.start()

  # if one rank dies the others would block forever waiting for it, so kill them too
  while any(p.is_alive() for p in processes):
    if any(p.exitcode for p in processes):
      for p in processes:
        if p.is_alive():
          p.kill()
      break
    time.sleep(0.01)
  for p in processes:
    p.join()
  return times, [p.exitcode for p in processes]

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
  precomputed = allgather.swing_schedule(nproc) if fn == allgather.swing else None
  for attempt in range(1, ATTEMPTS + 1):
    times, exit_codes = _launch(nproc, size, fn, precomputed)
    if not any(exit_codes):
      break
    print(f"[!] attempt {attempt}/{ATTEMPTS} failed with exit codes {exit_codes}", file=sys.stderr)
  else:
    raise RuntimeError(f"rank(s) failed with exit codes {exit_codes} (-9 usually means killed by the OOM killer)")

  elapsed_ms = max(times)
  print(f"[*] Done in {elapsed_ms:.2f} ms")
  return elapsed_ms
