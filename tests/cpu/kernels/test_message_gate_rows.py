#!/usr/bin/env python
"""How the message-gate kernels read a hidden state: in place, by one row stride, where its leading dimensions collapse
to one stride and its last is dense, as a slice of a stack is; otherwise from a contiguous copy."""

import pytest
import torch

from halo.kernels.message_gate import _rows


@pytest.mark.parametrize(
    ("make", "in_place", "row_stride"),
    [
        pytest.param(lambda: torch.zeros(2, 5, 8), True, 8, id="contiguous"),
        pytest.param(lambda: torch.zeros(2, 5, 4, 8).unbind(-2)[1], True, 32, id="one_of_a_stack"),
        pytest.param(lambda: torch.zeros(1, 1, 3, 8)[:, :, 0], True, 8, id="single_row"),
        pytest.param(lambda: torch.zeros(3, 2, 4, 8)[:, :, 0], True, 32, id="sliced_rows"),
        pytest.param(lambda: torch.zeros(5, 2, 8).transpose(0, 1), False, 8, id="transposed"),
        pytest.param(lambda: torch.zeros(2, 8, 5).transpose(1, 2), False, 8, id="strided_columns"),
    ],
)
def test_the_kernels_read_a_strided_state_in_place_where_its_rows_share_one_stride(make, in_place, row_stride):
    t = make()
    rows, stride = _rows(t)
    assert (rows.data_ptr() == t.data_ptr()) == in_place
    assert stride == row_stride
    flat = rows.as_strided((t.numel() // t.shape[-1], t.shape[-1]), (stride, 1))
    torch.testing.assert_close(flat, t.reshape(-1, t.shape[-1]))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
