# Exact bounded_allclose function copied from the historical project adapter.
def bounded_allclose(evaluation, torch, limit=16_777_216):
    """Bound only the official comparator's temporaries using narrow tensor views.

    Each chunk uses the original allclose and unchanged arguments. Candidate
    imports still see the real torch module and its unchanged allclose.
    """
    if type(limit) is not int or limit <= 0:
        raise ValueError('allclose chunk limit must be a positive integer')
    original = torch.allclose
    stats = {'method': 'original_allclose_or_longest_axis_narrow_logical_and',
             'limit_numel': limit, 'chunkcalls': 0, 'bounded_comparisons': 0,
             'scope': 'kernelbench_eval_module_only; candidate_torch_unchanged'}

    def chunks(left, right, args, kwargs):
        if left.numel() <= limit:
            stats['chunkcalls'] += 1
            return original(left, right, *args, **kwargs)
        axis = max(range(left.ndim), key=lambda dim: left.shape[dim])
        width = left.shape[axis]
        step = max(1, limit // (left.numel() // width))
        for start in range(0, width, step):
            size = min(step, width - start)
            if not chunks(left.narrow(axis, start, size), right.narrow(axis, start, size), args, kwargs):
                return False
        return True

    def compare(left, right, *args, **kwargs):
        if (isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor)
                and left.shape == right.shape and left.numel() > limit):
            stats['bounded_comparisons'] += 1
            return chunks(left, right, args, kwargs)
        return original(left, right, *args, **kwargs)

    class EvaluatorTorch:
        allclose = staticmethod(compare)

        def __getattr__(self, name):
            return getattr(torch, name)

    evaluation.torch = EvaluatorTorch()
    return stats
