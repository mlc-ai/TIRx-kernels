# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

import pytest

from mvtools.timing import summarize, timed


def two_modes(scale=1):
    # Buffer A is slower than B. The original's first B sample is cold.
    ours = [scale * value for _ in range(30) for value in (8.0, 7.4)]
    original = [value for _ in range(30) for value in (7.4, 8.0)]
    original[0] = 7.8
    return ours, original


def test_bimodal_self_control_does_not_turn_one_outlier_into_a_regression():
    result = summarize(*two_modes())
    assert result["ratio"] == 1.0
    assert [x["ratio"] for x in result["per_buffer"]] == [1.0, 1.0]
    assert abs(result["pooled_median"]["ratio"] - 1) > 0.01


def test_bimodal_real_regression_survives_robust_summary():
    result = summarize(*two_modes(scale=1.02))
    assert result["ratio"] == pytest.approx(1.02)
    assert [x["ratio"] for x in result["per_buffer"]] == pytest.approx([1.02, 1.02])


def test_weight_input_sets_equally_without_averaging_ratios():
    result = summarize([20, 1, 20, 1], [1, 10, 1, 10])
    assert result["ratio"] == pytest.approx(21 / 11)
    assert [x["ratio"] for x in result["per_buffer"]] == [2, 1]


@pytest.mark.parametrize("a,b", [([], []), ([1], [1]), ([1, 1], [1]),
                                      ([0, 1], [1, 1]), ([float('nan'), 1], [1, 1])])
def test_malformed_sample_layout_is_rejected(a, b):
    with pytest.raises(ValueError):
        summarize(a, b)
