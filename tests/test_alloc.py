import os
import subprocess
import sys

import pytest
import torch


def _conf_after_import(env):
    out = subprocess.run(
        [
            sys.executable,
            "-c",
            "import cliste, os; print(os.environ.get('PYTORCH_CUDA_ALLOC_CONF'))",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return out.stdout.strip()


def test_cliste_asks_for_expandable_gpu_memory_unless_told_otherwise():
    # sleeps make copies sized to Cliste's growing memory; without expandable segments the caching
    # allocator fragments across a long life until the GPU spills into system memory
    env = {k: v for k, v in os.environ.items() if k != "PYTORCH_CUDA_ALLOC_CONF"}
    assert _conf_after_import(env) == "expandable_segments:True"
    assert _conf_after_import({**env, "PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:64"}) == (
        "max_split_size_mb:64"
    )


def test_rows_grow_by_a_quarter_and_keep_their_contents():
    import torch

    from cliste.core.rows import Rows

    r = Rows(4, "cpu", torch.ones(1000, 4, dtype=torch.complex64))
    assert len(r.buf) == 1000
    r.extend(torch.full((1, 4), 2, dtype=torch.complex64))
    assert len(r.buf) == 1250  # a quarter more, not double
    assert len(r) == 1001 and torch.equal(r.rows[:1000], torch.ones(1000, 4, dtype=torch.complex64))
    assert torch.equal(r.rows[1000], torch.full((4,), 2, dtype=torch.complex64))
    big = Rows(4, "cpu")
    big.extend(torch.zeros(5000, 4, dtype=torch.complex64))
    assert len(big) == 5000 and len(big.buf) >= 5000


def test_complex128_rows_preserve_precision_and_reserve_does_not_append():
    from cliste.core.rows import Rows

    data = torch.tensor([[1 + 1e-12 + 2j, -3 + (1 + 1e-12) * 1j]], dtype=torch.complex128)
    rows = Rows(2, data=data, dtype=torch.complex128)
    rows.reserve(200)
    assert rows.rows.dtype == torch.complex128 and rows.buf.dtype == torch.complex128
    assert len(rows) == 1 and len(rows.buf) == 200
    assert torch.equal(rows.rows, data)
    assert not torch.equal(rows.rows, data.to(torch.complex64).to(torch.complex128))
    rows.extend(data)
    assert torch.equal(rows.rows, data.repeat(2, 1))


@pytest.mark.parametrize("need", [-1, 0.5, True])
def test_rows_invalid_reserve_preserves_storage_and_length(need):
    from cliste.core.rows import Rows

    rows = Rows(2, data=torch.ones(3, 2, dtype=torch.complex64))
    before = rows.buf
    with pytest.raises(ValueError, match="reserved row count"):
        rows.reserve(need)
    assert rows.buf is before and len(rows) == 3


def test_rows_failed_growth_preserves_storage_and_length(monkeypatch):
    from cliste.core.rows import Rows

    rows = Rows(2, data=torch.ones(3, 2, dtype=torch.complex128), dtype=torch.complex128)
    before = rows.buf

    def allocation_failure(*args, **kwargs):
        raise RuntimeError("allocation failed")

    monkeypatch.setattr(torch, "zeros", allocation_failure)
    with pytest.raises(RuntimeError, match="allocation failed"):
        rows.reserve(500)
    assert rows.buf is before and len(rows) == 3
