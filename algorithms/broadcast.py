import torch
import torch.distributed as dist

ROOT = 0


def _make_buffer(rank: int, size_bytes: int) -> torch.Tensor:
    assert size_bytes >= 4 and size_bytes % 4 == 0, "size_bytes must be a positive multiple of 4"
    size = size_bytes // 4
    if rank == ROOT:
        return torch.arange(size, dtype=torch.int32)
    return torch.empty(size, dtype=torch.int32)


def _send_all(buf: torch.Tensor, dsts) -> None:
    # Post every send before waiting so children receive concurrently.
    reqs = [dist.isend(buf, d) for d in dsts]
    for req in reqs:
        req.wait()


def binary_tree(rank: int, nproc: int, size_bytes: int, _) -> torch.Tensor:
    buf = _make_buffer(rank, size_bytes)

    if rank != ROOT:
        dist.irecv(buf, (rank - 1) // 2).wait()

    children = [c for c in (2 * rank + 1, 2 * rank + 2) if c < nproc]
    _send_all(buf, children)
    return buf


def binomial_tree(rank: int, nproc: int, size_bytes: int, _) -> torch.Tensor:
    buf = _make_buffer(rank, size_bytes)

    # Receive phase: the lowest set bit of rank identifies the parent.
    mask = 1
    while mask < nproc:
        if rank & mask:
            dist.irecv(buf, rank - mask).wait()
            break
        mask <<= 1

    # Send phase: children are rank + m for every power of two m below that bit.
    children = []
    mask >>= 1
    while mask > 0:
        if rank + mask < nproc:
            children.append(rank + mask)
        mask >>= 1
    _send_all(buf, children)
    return buf
