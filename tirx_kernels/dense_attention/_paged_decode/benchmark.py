# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Paged split-KV decode. Physical pages are permuted and partial pages are poisoned."""

import math
import secrets

import torch

from tirx_kernels.bench._checks import compare_attention_rows

TASK_NAME = "rubin_paged_decode"


def make_workloads():
    return [
        dict(
            suite="official" if mode == "regular" else "stress",
            timed=mode == "regular",
            check_timed_replay_mutation=mode == "regular",
            id=f"{b}-{n}-{mode}",
            axes=dict(batch=b, length=n, mode=mode),
        )
        for b, n in ((1, 32769), (4, 16387), (32, 8193))
        for mode in ("regular", "late_max", "range", "mantissa", "negative_logits")
    ]


def sequence_lengths(batch, longest):
    return [longest - (i * 31) % 89 for i in range(batch)]


def make_inputs(entry, device):
    a = entry["axes"]
    batch, longest = a["batch"], a["length"]
    lengths = sequence_lengths(batch, longest)
    counts = [(n + 15) // 16 for n in lengths]
    ptr = torch.tensor([0, *counts], dtype=torch.int32, device=device).cumsum(0, dtype=torch.int32)
    gen = torch.Generator(device=device).manual_seed(secrets.randbits(63))
    pages = torch.randperm(sum(counts), device=device, dtype=torch.int32, generator=gen)
    last = torch.tensor([(n - 1) % 16 + 1 for n in lengths], dtype=torch.int32, device=device)

    def sample(*shape):
        return torch.randn(shape, device=device, dtype=torch.bfloat16, generator=gen)

    q, k, v = (
        sample(batch, 32, 128),
        sample(sum(counts), 16, 4, 128),
        sample(sum(counts), 16, 4, 128),
    )
    if a["mode"] == "late_max":
        q.fill_(1)
        k.zero_()
    if a["mode"] == "mantissa":
        q.fill_(32)
        k.fill_(1)
        k[:, 1::2] = 1 + 1 / 128
        v.fill_(-1)
        v[:, 1::2] = 1
    if a["mode"] == "negative_logits":
        set_negative_logits(q, k, v)
    if a["mode"] == "range":
        q.mul_(2**18)
        k.mul_(2**-18)
        v.mul_(2**16)
    for i, n in enumerate(lengths):
        page = pages[int(ptr[i + 1]) - 1].item()
        tail = (n - 1) % 16 + 1
        if a["mode"] == "late_max":
            k[page, tail - 1] = 2
            v[page, tail - 1] = 9
        k[page, tail:] = 4
        v[page, tail:] = 512
    return q, k, v, ptr, pages, last


def set_negative_logits(q, k, v):
    # A finite BF16 dot product can be below -1e30 for every valid key.
    # All valid logits are equal and the row normalizer must remain positive.
    magnitude = 2 ** (50 + secrets.randbelow(5))
    q.fill_(magnitude)
    k.fill_(-magnitude)
    v.copy_(v[:1, :1].clone().expand_as(v))


def mutate_replay_inputs(args):
    q, k, v, ptr, pages, last = args
    set_negative_logits(q, k, v)
    for i in range(len(q)):
        page = pages[int(ptr[i + 1]) - 1].item()
        tail = int(last[i])
        k[page, tail:] = 4
        v[page, tail:] = 512
    yield "finite extreme negative logits"


def reference(q, k, v, ptr, pages, last):
    outputs = []
    for i in range(len(q)):
        sel = pages[ptr[i] : ptr[i + 1]].long()
        length = (len(sel) - 1) * 16 + int(last[i])
        keys, values = [
            x[sel].reshape(-1, 4, 128)[:length].transpose(0, 1).double() for x in (k, v)
        ]
        logits = q[i].reshape(4, 8, 128).double() @ keys.transpose(-1, -2) / math.sqrt(128)
        outputs.append((logits.softmax(-1) @ values).reshape(32, 128))
    return torch.stack(outputs).bfloat16()


def prepare_baseline(q, k, v, ptr, pages, last):
    from flashinfer.decode import BatchDecodeWithPagedKVCacheWrapper

    backend = "cute-dsl" if len(q) == 32 else "trtllm-gen"
    wrapper = BatchDecodeWithPagedKVCacheWrapper(
        torch.zeros(128 << 20, device=q.device, dtype=torch.uint8),
        backend=backend,
        use_tensor_cores=True,
    )
    wrapper.plan(ptr, pages, last, 32, 4, 128, 16, q_data_type=q.dtype)
    return wrapper, q, k, v


def baseline(wrapper, q, k, v):
    return wrapper.run(q, (k, v))


def tirx_prepare(solution, q, k, v, ptr, pages, last, *, backend_config=None):
    data = dict(q=q, k=k, v=v, ptr=ptr, pages=pages, last=last, output=torch.empty_like(q))
    return solution.setup(data, backend_config=backend_config), data


def tirx_run(call, data):
    call()
    return data["output"]


compare = compare_attention_rows
