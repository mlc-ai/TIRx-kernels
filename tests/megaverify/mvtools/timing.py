# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

import math
import statistics

import torch
from torch.profiler import ProfilerActivity, profile

SKIP = ("at::native", "memset", "memcpy", "Memset", "Memcpy")


def probe_us(fn):
    fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000.0


def calls_for(call_us, target_us, cap):
    return max(1, min(cap, math.ceil(target_us / max(call_us, 1e-3))))


def kernel_us(fn, n=50):
    for _ in range(min(5, n)):
        fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
    return (
        sum(e.device_time for e in prof.events() if e.device_type.name == "CUDA" and not any(s in e.name for s in SKIP))
        / n
    )


def timed(ours, original, measure, rounds, calls):
    a, b = [], []
    for i in range(rounds):
        for s in (0, 1):
            pair = [(a, ours[s]), (b, original[1 - s])]
            for out, fn in pair if (i + s) % 2 else pair[::-1]:
                out.append(measure(fn, calls))
    return a, b


ESTIMATOR = "equal_buffer_medians_v1"


def summarize(ours, original):
    """Compare identical input sets before averaging their latencies. ``timed`` appends ours[A], ours[B] and
    original[B], original[A] each round.

    Pooling both sets before taking a median is unstable if their latencies form separate modes: the pooled median
    then depends on extreme samples from each mode. The pooled medians are kept for auditing.
    """
    if len(ours) != len(original) or not ours or len(ours) % 2:
        raise ValueError("need equally sized, nonempty pairs of buffer measurements")
    if any(not math.isfinite(x) or x <= 0 for x in (*ours, *original)):
        raise ValueError("latencies must be finite and positive")
    ours_buffers = [statistics.median(ours[s::2]) for s in (0, 1)]
    original_buffers = [statistics.median(original[1 - s :: 2]) for s in (0, 1)]
    m, o = statistics.mean(ours_buffers), statistics.mean(original_buffers)
    pooled_m, pooled_o = statistics.median(ours), statistics.median(original)
    return {
        "estimator": ESTIMATOR,
        "ours_us": m,
        "original_us": o,
        "ratio": m / o,
        "per_buffer": [
            {"buffer": s, "ours_us": a, "original_us": b, "ratio": a / b}
            for s, (a, b) in enumerate(zip(ours_buffers, original_buffers))
        ],
        "pooled_median": {
            "ours_us": pooled_m,
            "original_us": pooled_o,
            "ratio": pooled_m / pooled_o,
        },
    }
