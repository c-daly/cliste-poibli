"""Complex vectors stored in rows. Grow by a quarter to bound spare device memory."""

from __future__ import annotations

from copy import copy

import torch


class Rows:
    def __init__(
        self,
        dim: int,
        device: torch.device | str = "cpu",
        data: torch.Tensor | None = None,
        *,
        dtype: torch.dtype = torch.complex64,
    ) -> None:
        if dtype not in (torch.complex64, torch.complex128):
            raise ValueError("Rows stores complex64 or complex128 vectors")
        self.dim = dim
        self.device = torch.device(device)
        self.dtype = dtype
        self.buf = torch.zeros(64, dim, dtype=self.dtype, device=self.device)
        self.n = 0
        if data is not None:
            self.extend(data)

    def __len__(self) -> int:
        return self.n

    @property
    def rows(self) -> torch.Tensor:
        return self.buf[: self.n]

    def fork(self) -> Rows:
        """Stage appends with a private length and the existing immutable prefix."""
        return copy(self)

    def reserve(self, need: int) -> None:
        """Make room for `need` total rows without changing logical length or contents."""
        if isinstance(need, bool) or not isinstance(need, int) or need < 0:
            raise ValueError("reserved row count must be a nonnegative integer")
        if need > len(self.buf):
            grown = torch.zeros(
                max(need, len(self.buf) + max(64, len(self.buf) // 4)),
                self.dim,
                dtype=self.dtype,
                device=self.device,
            )
            grown[: self.n] = self.buf[: self.n]
            self.buf = grown

    def stage(self, rows: torch.Tensor, count: int | None = None) -> int:
        """Copy a shaped block into unused capacity. Publish lengths after all copies succeed."""
        if (
            not isinstance(rows, torch.Tensor)
            or rows.ndim != 2
            or rows.shape[1] != self.dim
            or (count is not None and len(rows) != count)
            or rows.dtype != self.dtype
        ):
            raise ValueError(f"expected aligned {self.dtype} rows of width {self.dim}")
        need = self.n + len(rows)
        self.reserve(need)
        self.buf[self.n : need] = rows.detach() if rows.requires_grad else rows
        return need

    def extend(self, rows: torch.Tensor) -> None:
        self.n = self.stage(rows.to(self.device, self.dtype).reshape(-1, self.dim))
