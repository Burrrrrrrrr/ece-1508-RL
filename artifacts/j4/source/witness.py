"""Record the runtime and verify one finite optimizer step on the selected device."""

import json
import sys

import numpy
import scipy
import torch


def witness():
    d = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(123)
    x = torch.randn((256, 12), device=d)
    l = torch.nn.Linear(12, 1, device=d)
    opt = torch.optim.Adam(l.parameters(), lr=0.001)
    f = lambda: l(x).square().mean()
    a = f()
    a.backward()
    opt.step()
    b = f()
    assert b < a and torch.isfinite(l.weight.grad).all()
    return dict(
        device=d,
        gpu=torch.cuda.get_device_name() if d == "cuda" else None,
        python=sys.version.split()[0],
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        numpy=numpy.__version__,
        scipy=scipy.__version__,
        before=float(a.detach()),
        after=float(b.detach()),
    )


if __name__ == "__main__":
    print(json.dumps(witness()))
