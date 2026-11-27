import torch.distributed as dist
import torch

def ring(rank: int, nproc: int, size_bytes: int, _):
    size = size_bytes // 4
    out = torch.empty(nproc, size, dtype=torch.int32)
    torch.arange(rank * size, (rank + 1) * size, dtype=torch.int32, out=out[rank])

    right = (rank + 1) % nproc
    left = (rank - 1) % nproc
    i = rank
    for _ in range(nproc - 1):
      last = (i - 1) % nproc

      # start both send and recv to avoid deadlocking
      pending = [
        dist.isend(out[i], right),
        dist.irecv(out[last], left)
      ]

      for r in pending:
        r.wait()

      # if rank == 0:
      #  print(out[last][0].item() // size)

      i = last

def recursive_double(rank: int, nproc: int, size_bytes: int, _):
  assert nproc & (nproc - 1) == 0, "recursive_double: nproc should be power of 2"
  size = size_bytes // 4
  out = torch.empty(nproc, size, dtype=torch.int32)
  torch.arange(rank * size, (rank + 1) * size, dtype=torch.int32, out=out[rank])

  mask = 1
  while mask < nproc:
    other = rank ^ mask

    start = rank & ~(mask - 1)
    send = out[start: start + mask]

    other_start = other & ~(mask - 1)
    recv = out[other_start: other_start + mask]

    pending = [
      dist.isend(send, other),
      dist.irecv(recv, other)
    ]

    for r in pending:
      r.wait()

    #if rank == 0:
    #  print(recv[0][0].item() // size)
    mask <<= 1

def rho(s):
  return (1 - (-2) ** (s + 1)) // 3

def swing_other(rank, step, nproc):
  p = rho(step)
  if rank & 1:
    return (rank - p) % nproc
  else:
    return (rank + p) % nproc

def swing_schedule(nproc):
  have_at = []
  have_now = [{r} for r in range(nproc)]
  for step in range(nproc.bit_length() - 1):
    have_at.append([sorted(h) for h in have_now])
    have_now = [have_now[r] | have_now[swing_other(r, step, nproc)] for r in range(nproc)]
  return have_at

def swing(rank: int, nproc: int, size_bytes: int, have_at):
  assert nproc & (nproc - 1) == 0, "swing: nproc should be power of 2"
  size = size_bytes // 4
  out = torch.empty(nproc, size, dtype=torch.int32)
  torch.arange(rank * size, (rank + 1) * size, dtype=torch.int32, out=out[rank])

  n_steps = nproc.bit_length() - 1 # = log_2 nproc

  for step, have in enumerate(have_at):
    other = swing_other(rank, step, nproc)
    my_ids = torch.tensor(have[rank])
    other_ids = torch.tensor(have[other])

    send = out.index_select(0, my_ids)
    recv = torch.empty(len(other_ids), size, dtype=torch.int32)

    pending = [
      dist.isend(send, other),
      dist.irecv(recv, other)
    ]

    for req in pending:
      req.wait()

    #if rank == 0:
    #  for i in range(len(recv)):
    #    print(recv[i][0].item() // size, " ", end="")
    #  print()
    out.index_copy_(0, other_ids, recv)
