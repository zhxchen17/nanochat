"""
[TP] Minimal Megatron-style tensor parallelism for nanochat (learning/experimental).

All ranks process the SAME (replicated) batch; each block's matmuls are sharded across
the process group, with two all-reduces per block keeping the residual stream replicated:
  - attention: column-parallel QKV (sharded heads) -> row-parallel c_proj -> all-reduce
  - mlp:       column-parallel c_fc  -> row-parallel c_proj -> all-reduce
Embeddings, lm_head, norms and scalars stay replicated (identical grads across ranks),
so the (single-rank) optimizer keeps them in sync with no extra communication.

This is a teaching implementation, NOT optimized. Revert with `git checkout`.
"""
import torch
import torch.distributed as dist

try:
    # functional collective is torch.compile-friendly
    from torch.distributed._functional_collectives import all_reduce as _funcol_all_reduce
    _HAS_FUNCOL = True
except Exception:
    _HAS_FUNCOL = False


def tp_world_size():
    return dist.get_world_size() if dist.is_initialized() else 1


def tp_rank():
    return dist.get_rank() if dist.is_initialized() else 0


def _all_reduce_sum(x):
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return x
    if _HAS_FUNCOL:
        y = _funcol_all_reduce(x, "sum", dist.group.WORLD)
        if hasattr(y, "wait"):  # materialize AsyncCollectiveTensor (no-op under compile)
            y = y.wait()
        return y
    x = x.contiguous()
    dist.all_reduce(x, op=dist.ReduceOp.SUM)
    return x


class _CopyToTP(torch.autograd.Function):
    """f: identity in forward, all-reduce(sum) the gradient in backward.
    Wrap the input to column-parallel layers so the grad flowing back into the
    replicated residual stream is summed across ranks."""
    @staticmethod
    def forward(ctx, x):
        return x

    @staticmethod
    def backward(ctx, grad):
        return _all_reduce_sum(grad)


class _ReduceFromTP(torch.autograd.Function):
    """g: all-reduce(sum) in forward, identity in backward.
    Wrap the output of row-parallel layers so partial sums become the full result."""
    @staticmethod
    def forward(ctx, x):
        return _all_reduce_sum(x)

    @staticmethod
    def backward(ctx, grad):
        return grad


def copy_to_tp(x):
    return _CopyToTP.apply(x)


def reduce_from_tp(x):
    return _ReduceFromTP.apply(x)
