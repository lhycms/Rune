"""Differentiable element-pair coefficient lookup with a fast scatter backward.

``table[type_i, type_j]`` gathers a small slice per edge. On CUDA the default
backward accumulates every edge into the coefficient table with atomics; with
few chemical species that serializes on a handful of rows. Sorting the edge
pair indices and reducing contiguous segments is deterministic-friendly and
avoids the heavy atomic contention.
"""

import torch


def _segment_sum(values, pair_index):
    """Sum rows of ``values`` sharing consecutive equal ``pair_index`` values."""
    if values.shape[0] == 0:
        empty = values.new_zeros((0, values.shape[1]))
        return pair_index.new_zeros((0,)), empty
    order = torch.argsort(pair_index, stable=True)
    sorted_pairs = pair_index[order]
    sorted_values = values[order]
    unique_pairs, counts = torch.unique_consecutive(
        sorted_pairs, return_counts=True
    )
    segment_reduce = getattr(torch, "segment_reduce", None)
    if segment_reduce is not None and values.is_cuda:
        reduced = segment_reduce(sorted_values, "sum", lengths=counts)
    else:
        inverse = torch.repeat_interleave(
            torch.arange(unique_pairs.numel(), device=values.device), counts
        )
        reduced = values.new_zeros((unique_pairs.numel(), values.shape[1]))
        reduced.index_add_(0, inverse, sorted_values)
    return unique_pairs, reduced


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
        table_grad = torch.zeros(
            (ctx.n_pairs, flat_dim),
            dtype=grad_output.dtype,
            device=grad_output.device,
        )
        if pair_index.numel():
            unique_pairs, reduced = _segment_sum(
                grad_output.reshape(pair_index.numel(), flat_dim), pair_index
            )
            table_grad[unique_pairs] = reduced
        return table_grad.reshape(ctx.table_shape), None


def pair_table_lookup(table, first, second):
    """Return ``table[first, second]`` with the segmented backward."""
    pair_index = first * table.shape[1] + second
    return PairTableLookup.apply(table, pair_index)
