"""Differentiable element-pair coefficient lookup with a fast scatter backward.

``table[type_i, type_j]`` gathers a small slice per edge. On CUDA the default
backward accumulates every edge into the coefficient table with atomics; with
few chemical species that serializes on a handful of rows. Sorting the edge
pair indices and reducing contiguous segments is deterministic-friendly and
avoids the heavy atomic contention.
"""

import torch


_CAPTURE_SAFE = False


def set_capture_safe(enabled: bool) -> None:
    """Force the fixed-shape atomic reduction, e.g. while recording a graph."""
    global _CAPTURE_SAFE
    _CAPTURE_SAFE = bool(enabled)


def _capturing() -> bool:
    if _CAPTURE_SAFE:
        return True
    if not torch.cuda.is_available():
        return False
    return torch.cuda.is_current_stream_capturing()


def _segment_sum(values, pair_index, n_pairs):
    """Sum rows of ``values`` by ``pair_index`` into fixed ``n_pairs`` rows.

    Outside CUDA graph capture the sorted segment reduction avoids the atomic
    contention of ``index_add_``. During capture ``segment_reduce`` and
    ``bincount`` are not capturable, so the fixed-shape atomic reduction is
    recorded instead; graph replay removes the launch overhead that motivated
    the segment path.
    """
    if values.shape[0] == 0:
        return values.new_zeros((n_pairs, values.shape[1]))
    segment_reduce = getattr(torch, "segment_reduce", None)
    if segment_reduce is not None and values.is_cuda and not _capturing():
        order = torch.argsort(pair_index, stable=True)
        counts = torch.bincount(pair_index[order], minlength=n_pairs)
        return segment_reduce(values[order], "sum", lengths=counts)
    reduced = values.new_zeros((n_pairs, values.shape[1]))
    reduced.index_add_(0, pair_index, values)
    return reduced


class PairTableLookup(torch.autograd.Function):
    @staticmethod
    def forward(ctx, table, pair_index):
        ctx.save_for_backward(pair_index)
        ctx.table_shape = tuple(table.shape)
        trailing = ctx.table_shape[2:]
        flat_table = table.reshape(ctx.table_shape[0] * ctx.table_shape[1], *trailing)
        ctx.n_pairs = flat_table.shape[0]
        return flat_table[pair_index]

    @staticmethod
    def backward(ctx, grad_output):
        (pair_index,) = ctx.saved_tensors
        trailing = ctx.table_shape[2:]
        flat_dim = 1
        for size in trailing:
            flat_dim *= size
        reduced = _segment_sum(
            grad_output.reshape(grad_output.shape[0], flat_dim),
            pair_index,
            ctx.n_pairs,
        )
        return reduced.reshape(ctx.table_shape), None


def pair_table_lookup(table, first, second):
    """Return ``table[first, second]`` with the segmented backward."""
    pair_index = first * table.shape[1] + second
    return PairTableLookup.apply(table, pair_index)
