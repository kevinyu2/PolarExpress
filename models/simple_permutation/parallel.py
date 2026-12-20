"""Bound in-flight tasks while sharing read-only data between workers."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import islice


def batches(values, size):
    values = iter(values)
    while batch := tuple(islice(values, size)):
        yield batch


def ordered_map(function, values, executor, workers):
    if executor is None:
        yield from map(function, values)
        return

    values = iter(values)
    pending = deque(executor.submit(function, value) for value in islice(values, 2 * workers))
    for value in values:
        result = pending.popleft().result()
        pending.append(executor.submit(function, value))
        yield result
    while pending:
        yield pending.popleft().result()


def worker_pool(workers):
    """Use the same path in serial without allocating a thread pool."""
    from contextlib import nullcontext

    return ThreadPoolExecutor(max_workers=workers) if workers > 1 else nullcontext()
