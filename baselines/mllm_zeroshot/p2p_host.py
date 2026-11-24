# Author: Milad Mirjalili - GVIS, University of León
# Project: GenSum - Unified Reproduction Study of Generative Video Summarizers
# Routes GPU-to-GPU tensor copies through host memory, for a model split over GPUs whose
# direct peer-to-peer copies are unreliable.

from __future__ import annotations


def p2p_ok(size: int = 2048) -> dict[tuple[int, int], bool]:
    import torch

    n = torch.cuda.device_count()
    out = {}
    for i in range(n):
        x = torch.randn(size, size, device=f"cuda:{i}")
        for j in range(n):
            if i != j:
                out[(i, j)] = bool(torch.equal(x, x.to(f"cuda:{j}").to(f"cuda:{i}")))
    return out


def route_via_host() -> None:
    import torch

    if getattr(torch.Tensor.to, "via_host", False):
        return
    plain = torch.Tensor.to

    def target(args, kwargs):
        kw = {k: v for k, v in kwargs.items() if k != "copy"}
        try:
            return torch._C._nn._parse_to(*args, **kw)[0]
        except RuntimeError:
            if args and isinstance(args[-1], bool):
                return torch._C._nn._parse_to(*args[:-1], **kw)[0]
            raise

    def to(self, *args, **kwargs):
        device = target(args, kwargs)
        if device is not None and device.type == "cuda" and self.is_cuda:
            index = torch.cuda.current_device() if device.index is None else device.index
            if index != self.device.index:
                return plain(plain(self, "cpu"), *args, **kwargs)
        return plain(self, *args, **kwargs)

    to.via_host = True
    torch.Tensor.to = to
