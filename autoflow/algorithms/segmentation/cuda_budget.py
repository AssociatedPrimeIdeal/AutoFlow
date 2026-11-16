"""Process-local allocation budget for the isolated 4-D inference worker."""
_BUDGETS = {}
_LIMITS = {}
INFERENCE_ALLOCATOR_LIMIT_BYTES = 21 * 1024 ** 3


def configure_cuda_budget(torch, device, gpu_memory_limit_gb=None):
    if torch.device(device).type != 'cuda':
        return {}
    import os
    from .ram_budget import validate_memory_limits
    requested = os.environ.get('AUTOFLOW_SEGMENTATION_GPU_GB', '24') if gpu_memory_limit_gb is None else gpu_memory_limit_gb
    requested, _ = validate_memory_limits(requested)
    requested_bytes = int(requested * 1e9)
    with torch.cuda.device(device):
        selected = torch.device('cuda', torch.cuda.current_device())
        total = torch.cuda.get_device_properties(selected).total_memory
        # Preserve the validated 21 GiB allocator budget at the 24 GB default.
        # Context/library allocations remain outside PyTorch's allocator.
        limit = min(int(requested_bytes * (INFERENCE_ALLOCATOR_LIMIT_BYTES / 24e9)), int(total * .90))
        torch.cuda.set_per_process_memory_fraction(limit / total, selected)
        _BUDGETS[str(selected)] = limit
        _LIMITS[str(selected)] = requested_bytes
        torch.cuda.reset_peak_memory_stats(selected)
        return dict(device=str(selected),requested_limit_bytes=requested_bytes,allocator_limit_bytes=limit,device_total_bytes=total)


def available_cuda_memory(torch, device):
    free, _ = torch.cuda.mem_get_info(device)
    if not _BUDGETS:
        return free
    with torch.cuda.device(device):
        selected = torch.device('cuda',torch.cuda.current_device())
        limit = _BUDGETS.get(str(selected))
        if limit is None:
            return free
        allocated = torch.cuda.memory_allocated(selected)
        unused = max(0,torch.cuda.memory_reserved(selected)-allocated)
        return max(0,min(free+unused,limit-allocated))


def cuda_budget_info(torch, device):
    if torch.device(device).type != 'cuda':
        return {}
    with torch.cuda.device(device):
        selected = torch.device('cuda',torch.cuda.current_device())
        return dict(device=str(selected),requested_limit_bytes=_LIMITS.get(str(selected)),allocator_limit_bytes=_BUDGETS.get(str(selected)),
            peak_allocated_bytes=torch.cuda.max_memory_allocated(selected),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(selected))


def configure_predictor_cuda_budget():
    """Apply the same allocator quota to the isolated static predictor."""
    import functools
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    original = nnUNetPredictor.__init__
    if getattr(original, '_autoflow_memory_budget', False):
        return

    @functools.wraps(original)
    def initialize(self, *args, **kwargs):
        original(self, *args, **kwargs)
        configure_cuda_budget(torch, self.device)

    initialize._autoflow_memory_budget = True
    nnUNetPredictor.__init__ = initialize
