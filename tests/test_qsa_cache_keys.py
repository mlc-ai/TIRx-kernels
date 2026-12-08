# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

import torch

from tirx_kernels.qsa._qsa_prefill.benchmark import compare


def test_cache_rounding_and_row_isolation():
    attention = torch.ones(1, 128, dtype=torch.bfloat16)
    reference = torch.ones(64, 128, dtype=torch.bfloat16)
    keys = reference.clone()
    keys[0, 0] += 2**-7
    assert compare((attention, keys), (attention, reference))[0]

    # This error would pass if averaged over the entire cache.
    keys[0, 0] += 2**-5
    assert not compare((attention, keys), (attention, reference))[0]


def test_zero_reference_row():
    reference = torch.zeros(1, 128, dtype=torch.bfloat16)
    keys = reference.clone()
    assert compare((reference, keys), (reference, reference))[0]
    keys[0, 0] = torch.finfo(keys.dtype).tiny
    assert not compare((reference, keys), (reference, reference))[0]
