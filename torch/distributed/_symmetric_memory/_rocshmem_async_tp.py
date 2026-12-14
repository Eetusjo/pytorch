"""Private rocSHMEM transport schedules for the existing AsyncTP operators.

The fused operators call into this module only when
``TORCH_SYMM_MEM_ENABLE_ROCSHMEM_ASYNC_TP=1`` is set on every rank. Each entry
point returns a falsy value when it cannot run, and the caller then takes the
default implementation.
"""

import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from threading import Lock

import torch
import torch.distributed.distributed_c10d as c10d


class _Workspace:
    def __init__(self, device: torch.device) -> None:
        self.stream = torch.cuda.Stream(device=device)
        self.buffer: torch.Tensor | None = None
        self.retired: list[torch.Tensor] = []
        self.growth_failed = False
        self.captured = False


_lock = Lock()
_workspaces: dict[tuple[c10d.ProcessGroup, torch.device], _Workspace] = {}
_PEER_TILE_BYTES = 16 << 20
_MAX_WORKSPACE_BYTES = 512 << 20
# Senders keep one completion cell per peer; see rocshmem_async_tp.cuh.
_MAX_PEERS = 8
_MAX_AG_SLOTS = 8


def _world(
    tensor: torch.Tensor, group_name: c10d.GroupName
) -> c10d.ProcessGroup | None:
    if torch.version.hip is None or tensor.device.type != "cuda" or group_name != "0":
        return None
    from torch.distributed._symmetric_memory import is_nvshmem_available

    world = c10d._get_default_group()
    if (
        world.group_name == group_name
        and 1 < world.size() <= _MAX_PEERS
        and is_nvshmem_available()
    ):
        return world
    return None


@contextmanager
def _workspace(
    like: torch.Tensor,
    size: int,
    group_name: c10d.GroupName,
    *,
    limit: int | None = None,
    min_size: int | None = None,
) -> Iterator[tuple[torch.Tensor, torch.cuda.Stream] | None]:
    # All launches for one invocation must be enqueued together. The
    # communication stream serializes eager use of the shared workspace, even
    # when callers switch streams. As with other symmetric collectives,
    # capture/replay must be ordered with eager use on every rank.
    with _lock, torch.cuda.device(like.device):
        limit = (
            _MAX_WORKSPACE_BYTES if limit is None else min(limit, _MAX_WORKSPACE_BYTES)
        )
        min_size = size if min_size is None else min_size
        if not 0 < min_size <= size <= limit:
            yield None
            return
        capturing = torch.cuda.is_current_stream_capturing()
        key = (c10d._get_default_group(), like.device)
        state = _workspaces.get(key)
        if state is None:
            if capturing:
                # Symmetric allocation is host-collective and cannot be captured.
                yield None
                return
            state = _workspaces[key] = _Workspace(like.device)
        # A graph holds the address picked at recording. The same request
        # must still pick it on a peer that did not record that graph.
        for old in state.retired:
            if old.numel() >= min_size:
                yield old, state.stream
                return
        buffer = state.buffer
        if buffer is None or buffer.numel() < min_size:
            if capturing or state.growth_failed:
                yield None
                return
            if buffer is not None:
                size = min(limit, max(size, 2 * buffer.numel()))
                # With a fixed ceiling geometric growth uses <2x the cap.
                # Allow a second clipped generation (pad-inclusive vs
                # payload-only cap), and bound nonstandard limit changes too.
                resident = sum(_align(old.numel()) for old in state.retired) + _align(
                    buffer.numel()
                )
                if (
                    len(state.retired) >= _MAX_WORKSPACE_BYTES.bit_length()
                    or resident + _align(size) > 3 * _MAX_WORKSPACE_BYTES
                ):
                    yield None
                    return
                state.stream.synchronize()
            retain = buffer is not None
            if buffer is not None:
                # This exchange is part of the existing collective growth,
                # under the same lock as capture recording and eager drain.
                next_buffer, retain = (
                    torch.ops.symm_mem._rocshmem_async_tp_workspace_grow(
                        like, size, group_name, buffer, state.captured
                    )
                )
            else:
                next_buffer = torch.ops.symm_mem._rocshmem_async_tp_workspace(
                    like, size, group_name
                )
            if next_buffer.numel() == 0:
                state.growth_failed = True
                yield None
                return
            if buffer is not None and retain:
                state.retired.append(buffer)
            state.buffer = buffer = next_buffer
            state.captured = False
        if capturing:
            state.captured = True
        try:
            yield buffer, state.stream
        except BaseException:
            # A caller that failed while enqueueing may not have joined
            # every auxiliary stream. Do not reclaim that generation.
            state.captured = True
            raise


def _nbytes(tensor: torch.Tensor) -> int:
    return tensor.numel() * tensor.element_size()


def _align(nbytes: int) -> int:
    return (nbytes + 15) // 16 * 16


def _tile_rows(rows: int, row_bytes: int) -> int:
    # Keep GEMMs large and wave boundaries aligned without padding tail rows.
    return min(rows, max(256, _PEER_TILE_BYTES // row_bytes // 256 * 256))


def _cap_push_tile_rows(
    rows: int, baseline: int, peers: int, row_bytes: tuple[int, ...], budget: int
) -> int | None:
    eight_wave_tile = (rows + 8 * 256 - 1) // (8 * 256) * 256
    desired = min(rows, max(baseline, eight_wave_tile))

    def workspace_bytes(tile: int) -> int:
        slots = 1 if tile == rows else 2
        return slots * sum(_align(peers * tile * width) for width in row_bytes)

    if workspace_bytes(desired) <= budget:
        return desired

    # A smaller tile needs two slots. At 256-row multiples the separate
    # 16-byte operand alignments introduce no additional padding.
    bounded = min(desired - 1, budget // (2 * peers * sum(row_bytes))) // 256 * 256
    if bounded >= baseline:
        return bounded
    # Never shrink the baseline tile to satisfy the cap. If even the baseline
    # exceeds this budget (which includes the pad), let the caller fall back.
    return baseline if workspace_bytes(baseline) <= budget else None


def _push_tile_and_limit(
    rows: int, baseline: int, peers: int, row_bytes: tuple[int, ...]
) -> tuple[int | None, int | None]:
    from torch.distributed._symmetric_memory import get_signal_pad_size

    # The allocator places a 128-byte-aligned signal pad before the inbox.
    limit = _MAX_WORKSPACE_BYTES - (get_signal_pad_size() + 127) // 128 * 128
    return _cap_push_tile_rows(rows, baseline, peers, row_bytes, limit), limit


def _row_slice(
    tensor: torch.Tensor, peers: int, start: int, count: int
) -> torch.Tensor:
    return tensor.unflatten(0, (peers, -1)).narrow(1, start, count)


def pack_rows(tensor: torch.Tensor, peers: int, start: int, count: int) -> torch.Tensor:
    return _row_slice(tensor, peers, start, count).contiguous().flatten(0, 1)


def bf16_bmm_eligible(a: torch.Tensor, weights: list[torch.Tensor]) -> bool:
    return (
        a.ndim == 2
        and a.dtype == torch.bfloat16
        and a.layout == torch.strided
        and a.is_contiguous()
        and bool(weights)
        and all(
            b.ndim == 2
            and b.dtype == a.dtype
            and b.device == a.device
            and b.layout == torch.strided
            and b.shape[0] == a.shape[1]
            and b.numel() > 0
            and (b.is_contiguous() or b.t().is_contiguous())
            for b in weights
        )
    )


def _view(
    buffer: torch.Tensor, offset: int, like: torch.Tensor, rows: int
) -> torch.Tensor:
    row_bytes = _nbytes(like) // like.shape[0]
    return (
        buffer.narrow(0, offset, rows * row_bytes)
        .view(like.dtype)
        .view(rows, *like.shape[1:])
    )


def _push_waves(
    work: tuple[torch.Tensor, torch.cuda.Stream],
    group_name: c10d.GroupName,
    rows: int,
    tile: int,
    slots: int,
    send: Callable[[int, int, int], None],
    consume: Callable[[int, int, int], None],
    produce: Callable[[int, int, int], None] | None = None,
    prologue: Callable[[], None] | None = None,
) -> None:
    workspace, comm = work
    compute = torch.cuda.current_stream()
    barrier = torch.ops.symm_mem._rocshmem_async_tp_barrier
    consumed = None
    produced = None
    comm.wait_stream(compute)
    if produce is not None:
        produce(0, 0, tile)
        produced = compute.record_event()
    for wave, start in enumerate(range(0, rows, tile)):
        count = min(tile, rows - start)
        slot = wave % slots
        with torch.cuda.stream(comm):
            if produced is not None:
                comm.wait_event(produced)
            send(slot, start, count)
            # PUTs for wave i may overlap local reads of i-1. Before
            # announcing i ready, every rank must retire i-1: this also
            # grants permission to PUT into that slot again for wave i+1.
            if consumed is not None:
                comm.wait_event(consumed)
            barrier(workspace, group_name)
            ready = comm.record_event()

        if prologue is not None and wave == 0:
            prologue()
        if produce is not None and start + tile < rows:
            # The previous PUT from this outgoing slot completed before the
            # preceding consume, including any local reads on compute.
            produce((wave + 1) % slots, start + tile, min(tile, rows - start - tile))
            produced = compute.record_event()
        compute.wait_event(ready)
        consume(slot, start, count)
        consumed = compute.record_event()

    # No later wave will retire the last slot. Quiesce the shared inbox
    # across ranks before another invocation (or graph replay) can write it.
    with torch.cuda.stream(comm):
        if consumed is not None:
            comm.wait_event(consumed)
        barrier(workspace, group_name)
    compute.wait_stream(comm)


def _ag_window_queue_progress() -> bool:
    # A waiter can occupy a shared hardware queue ahead of the sender on a
    # different stream. Reject an explicit single or unknown queue limit.
    limit = os.getenv("GPU_MAX_HW_QUEUES")
    if limit is None:
        return True
    limit = limit.strip().removeprefix("+")
    if not limit.isascii() or not limit.isdecimal():
        return False
    try:
        return 2 <= int(limit, 10) <= (1 << 31) - 1
    except ValueError:
        return False


def _ag_window_size(rows: int, tile: int, peers: int, slot_bytes: int, pad: int) -> int:
    """Number of all-gather slots issued ahead, or 0 for the two-slot schedule."""
    if not 1 < peers <= _MAX_PEERS or slot_bytes <= 0:
        return 0
    # Channel 0 drains an invocation, one channel per slot publishes ready,
    # and two more retire the banks.
    if pad // (4 * peers) < _MAX_AG_SLOTS + 3:
        return 0
    window = min(
        _MAX_AG_SLOTS, (rows + tile - 1) // tile, _MAX_WORKSPACE_BYTES // slot_bytes
    )
    return window if window > 1 else 0


def _push_ag_rolling(
    work: tuple[torch.Tensor, torch.cuda.Stream],
    shard: list[torch.Tensor],
    group_name: c10d.GroupName,
    rows: int,
    tile: int,
    slots: int,
    consume_ready: Callable[[int, int, int], None],
    *,
    prologue: Callable[[], None] | None = None,
) -> None:
    # The slots form two banks. While one bank is consumed, the other is
    # already in flight; a bank is reissued once its readers retire it.
    workspace, comm = work
    ops = torch.ops.symm_mem
    compute = torch.cuda.current_stream()
    sizes = ((slots + 1) // 2, slots // 2)
    offsets = (0, sizes[0])
    consumed: list[torch.cuda.Event | None] = [None, None]

    def banks() -> Iterator[tuple[int, int, int]]:
        start = bank = 0
        while start < rows:
            waves = min(sizes[bank], (rows - start + tile - 1) // tile)
            yield bank, start, waves
            start += waves * tile
            bank ^= 1

    def consume_bank(bank: int, start: int, waves: int) -> None:
        for wave in range(waves):
            wave_start = start + wave * tile
            consume_ready(
                offsets[bank] + wave, wave_start, min(tile, rows - wave_start)
            )

    # A captured call keeps both streams, so a replay overlaps transfers with
    # the GEMMs as an eager call does.
    comm.wait_stream(compute)
    # Serialize with retirement of preceding calls, not with this call's
    # sends. In particular this orders flag reuse across caller streams.
    compute.wait_stream(comm)

    def issue(bank: int, start: int, waves: int) -> None:
        with torch.cuda.stream(comm):
            previous = consumed[bank]
            if previous is not None:
                # All sends from both old banks have been issued by now.
                # Wait only for this bank's readers, never the other bank.
                comm.wait_event(previous)
                ops._rocshmem_async_tp_ag_retire_bank(workspace, group_name, bank)
            ops._rocshmem_async_tp_ag_send_bank(
                workspace, shard, group_name, start, tile, waves, offsets[bank]
            )

    schedule = banks()
    current: tuple[int, int, int] | None = next(schedule)
    issue(*current)
    if prologue is not None:
        prologue()
    while current is not None:
        upcoming = next(schedule, None)
        if upcoming is not None:
            issue(*upcoming)
        bank, start, waves = current
        consume_bank(bank, start, waves)
        if start + slots * tile < rows:
            consumed[bank] = compute.record_event()
        current = upcoming
    # Both banks are drained before sharing the workspace with the two-slot
    # schedule, graph replay, or any subsequent invocation on another stream.
    comm.wait_stream(compute)
    with torch.cuda.stream(comm):
        ops._rocshmem_async_tp_barrier(workspace, group_name)
    compute.wait_stream(comm)


def all_gather_and_consume(
    shard: list[torch.Tensor],
    consume: Callable[[list[torch.Tensor], int, int, list[torch.Tensor]], None],
    ag_out: list[torch.Tensor | None],
    outputs: list[torch.Tensor],
    group_name: c10d.GroupName,
    *,
    consume_direct: (
        Callable[[list[torch.Tensor], int, int, int, list[torch.Tensor]], None] | None
    ) = None,
    local_first: bool = False,
) -> bool:
    """Push row tiles of ``shard`` to every peer and consume them as they land.

    ``consume(packed, start, count, out)`` takes rank-major packed rows.
    ``consume_direct(landed, first, start, count, out)`` instead takes
    ``[senders, count, ...]`` views of the inbox and of ``outputs`` for the
    consecutive senders from rank ``first``. With ``local_first`` it is
    given this rank's own rows first, all at once, while the first wave is in
    flight, and then the peers' rows of each wave.
    """
    group = _world(shard[0], group_name)
    if group is None:
        return False
    peers, rank = group.size(), group.rank()
    rows = shard[0].shape[0]
    if any(
        not x.is_contiguous()
        or x.device != shard[0].device
        or not x.numel()
        or x.shape[0] != rows
        for x in shard
    ):
        return False

    from torch.distributed._symmetric_memory import get_signal_pad_size

    widths = tuple(_nbytes(x) // rows for x in shard)
    tile, limit = _push_tile_and_limit(rows, _tile_rows(rows, widths[0]), peers, widths)
    if tile is None:
        return False
    slots = min_slots = min(2, (rows + tile - 1) // tile)
    offsets = []
    slot_bytes = 0
    for row_bytes in widths:
        offsets.append(slot_bytes)
        slot_bytes += _align(row_bytes * peers * tile)
    window = 0
    if _ag_window_queue_progress() and len(shard) <= 2:
        window = _ag_window_size(rows, tile, peers, slot_bytes, get_signal_pad_size())
        if window:
            # The signal pad does not count against the payload budget here.
            slots, limit = window, _MAX_WORKSPACE_BYTES
    with _workspace(
        shard[0],
        slots * slot_bytes,
        group_name,
        limit=limit,
        min_size=min_slots * slot_bytes,
    ) as work:
        if work is None or not torch.ops.symm_mem._rocshmem_async_tp_push_available(
            work[0]
        ):
            return False
        workspace, _ = work
        if window:
            # Keep the original two-slot warmup sufficient. A window is
            # bound to the oldest generation that fits those slots, not
            # to a larger allocation that appeared after recording.
            window = min(window, workspace.numel() // slot_bytes)
        put = torch.ops.symm_mem._rocshmem_async_tp_put_peers
        runs_direct = consume_direct is not None or tile == rows
        products = (
            outputs
            if runs_direct
            else [y.new_empty((peers * tile, *y.shape[1:])) for y in outputs]
        )

        def inboxes(slot: int, count: int) -> list[torch.Tensor]:
            return [
                _view(
                    workspace, slot * slot_bytes + offset, x, peers * count
                ).unflatten(0, (peers, count))
                for offset, x in zip(offsets, shard)
            ]

        # The local rows need no transfer.
        local_first = local_first and consume_direct is not None
        senders = [(0, rank), (rank + 1, peers)] if local_first else [(0, peers)]

        def copy_self(slot: int, start: int, count: int) -> None:
            for x, dst in zip(shard, inboxes(slot, count)):
                dst[rank].copy_(x.narrow(0, start, count))

        def send(slot: int, start: int, count: int) -> None:
            for x, dst in zip(shard, inboxes(slot, count)):
                src = x.narrow(0, start, count)
                if not local_first:
                    dst[rank].copy_(src)
                put(dst, src, group_name)

        def consume_local() -> None:
            mine = [y.narrow(0, rank * rows, rows).unsqueeze(0) for y in outputs]
            consume_direct([x.unsqueeze(0) for x in shard], rank, 0, rows, mine)
            for x, y in zip(shard, ag_out):
                if y is not None:
                    y.narrow(0, rank * rows, rows).copy_(x)

        def gather_and_consume(slot: int, start: int, count: int) -> None:
            landed = inboxes(slot, count)
            if consume_direct is not None:
                out = [_row_slice(y, peers, start, count) for y in outputs]
                for lo, hi in senders:
                    if lo < hi:
                        batch = [t[lo:hi] for t in landed]
                        consume_direct(batch, lo, start, count, [y[lo:hi] for y in out])
            else:
                wave_out = [y.narrow(0, 0, peers * count) for y in products]
                consume([t.flatten(0, 1) for t in landed], start, count, wave_out)
                if not runs_direct:
                    for t, y in zip(wave_out, outputs):
                        _row_slice(y, peers, start, count).copy_(
                            t.unflatten(0, (peers, count))
                        )
            for t, y in zip(landed, ag_out):
                if y is not None:
                    for lo, hi in senders:
                        _row_slice(y, peers, start, count)[lo:hi].copy_(t[lo:hi])

        def consume_ready(slot: int, start: int, count: int) -> None:
            if not local_first:
                copy_self(slot, start, count)
            torch.ops.symm_mem._rocshmem_async_tp_ag_wait_wave(
                workspace, group_name, slot
            )
            gather_and_consume(slot, start, count)

        with torch.profiler.record_function("rocshmem_async_tp::all_gather"):
            if window > 1:
                _push_ag_rolling(
                    work,
                    shard,
                    group_name,
                    rows,
                    tile,
                    window,
                    consume_ready,
                    prologue=consume_local if local_first else None,
                )
            else:
                _push_waves(
                    work,
                    group_name,
                    rows,
                    tile,
                    slots,
                    send,
                    gather_and_consume,
                    prologue=consume_local if local_first else None,
                )
    return True


def push_reduce_scatter(
    produce: Callable[[int, int, torch.Tensor], None],
    like: torch.Tensor,
    n: int,
    output_dtype: torch.dtype,
    reduce_op: str,
    group_name: c10d.GroupName,
) -> torch.Tensor | None:
    if output_dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ):
        return None
    group = _world(like, group_name)
    if group is None:
        return None
    peers, rank = group.size(), group.rank()
    rows, remainder = divmod(like.shape[0], peers)
    if not rows or remainder or not n or not like.numel():
        return None
    from torch.distributed._symmetric_memory import (
        _triton_reduce_partials_available,
        reduce_partials,
        triton_reduce_partials_first_dim,
    )

    # The reduction then reads this rank's partial from where it was produced.
    direct_reduce = _triton_reduce_partials_available(
        like.device, output_dtype, output_dtype
    )

    row_bytes = n * output_dtype.itemsize
    tile, limit = _push_tile_and_limit(
        rows, _tile_rows(rows, row_bytes), peers, (row_bytes,)
    )
    if tile is None:
        return None
    slots = min(2, (rows + tile - 1) // tile)
    slot_bytes = _align(row_bytes * peers * tile)
    with _workspace(like, slots * slot_bytes, group_name, limit=limit) as work:
        if work is None or not torch.ops.symm_mem._rocshmem_async_tp_push_available(
            work[0]
        ):
            return None
        workspace, _ = work
        put = torch.ops.symm_mem._rocshmem_async_tp_put_peers
        output = like.new_empty((rows, n), dtype=output_dtype)
        outgoing = [output.new_empty((peers * tile, n)) for _ in range(slots)]

        def inbox(slot: int, count: int) -> torch.Tensor:
            return _view(workspace, slot * slot_bytes, output, peers * count).unflatten(
                0, (peers, count)
            )

        def produce_tile(slot: int, start: int, count: int) -> None:
            produce(start, count, outgoing[slot].narrow(0, 0, peers * count))

        def partials(slot: int, count: int) -> torch.Tensor:
            return (
                outgoing[slot].narrow(0, 0, peers * count).unflatten(0, (peers, count))
            )

        def send(slot: int, start: int, count: int) -> None:
            dst = inbox(slot, count)
            src = partials(slot, count)
            if not direct_reduce:
                dst[rank].copy_(src[rank])
            put(dst, src, group_name)

        def reduce_tile(slot: int, start: int, count: int) -> None:
            landed = inbox(slot, count)
            dst = output.narrow(0, start, count)
            if direct_reduce:
                local = partials(slot, count)[rank]
                reduced = triton_reduce_partials_first_dim(
                    landed,
                    reduce_op=reduce_op,
                    output_dtype=output_dtype,
                    group_size=peers,
                    local=local,
                    local_rank=rank,
                    out=dst,
                )
                if reduced is not None:
                    return
                # If an unexpected view is rejected, restore the local
                # contribution before taking the existing reduction path.
                landed[rank].copy_(local)
            dst.copy_(
                reduce_partials(
                    landed,
                    dim=0,
                    reduce_op=reduce_op,
                    output_dtype=output_dtype,
                    group_size=peers,
                )
            )

        with torch.profiler.record_function("rocshmem_async_tp::reduce_scatter"):
            _push_waves(
                work, group_name, rows, tile, slots, send, reduce_tile, produce_tile
            )
    return output
