"""Execution runner. Reusable CUDA graphs keep the 5-minute loop on device."""

import time

import torch

import engine as e


def sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def clocks(device):
    sync(device)
    return time.perf_counter()


class Runner:
    def __init__(self, key, agent, training, graphs=True):
        self.key, self.agent, self.training = key, agent, training
        self.graphs = graphs
        self.graph = None
        self.capture_seconds = 0.0

    @torch.no_grad()
    def collect(self, p, packed, limit=None, signal=None):
        const, x, rows, sizes, _ = packed
        T, B = rows.shape[:2]
        dev = x.device
        if limit is not None:
            T = min(T, limit)
        nact = 7 if self.key == "j" else 1
        dim = e.width(self.key) if self.training else 0
        exiting = self.key == "exit"
        if exiting:
            assert signal.shape == (T, B) and signal.dtype == torch.bool
            if not hasattr(self, "signal") or self.signal.numel() != B:
                self.signal = torch.empty_like(signal[0])
        widths = (dim, e.N_ACTIONS, nact, 1, 13)
        state = x.clone()
        record = torch.zeros((T, B, sum(widths)), device=dev, dtype=torch.float64)

        def step(row, st, base):
            s = e.unpack(row, sizes, base)
            if exiting:
                s["signal"] = self.signal
            after, z, m, a, v, trace = e.decision(s, st, self.agent, self.key, self.training)
            st.copy_(after)
            parts = (m, a.reshape(B, nact), v[:, None], trace)
            return torch.cat((z,) + parts if dim else parts, 1)

        if x.is_cuda and self.graphs:
            if self.graph is None or self.st.shape != state.shape:
                tic = clocks(dev)
                rng = torch.cuda.get_rng_state(dev)
                self.base = {k: v.clone() for k, v in const.items()}
                self.st = x.clone()
                self.row = rows[0].clone()
                stream = torch.cuda.Stream(device=dev)
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        self.st.copy_(x)
                        step(self.row, self.st, self.base)
                torch.cuda.current_stream().wait_stream(stream)
                self.graph = torch.cuda.CUDAGraph()
                self.st.copy_(x)
                with torch.cuda.graph(self.graph, stream=stream):
                    self.line = step(self.row, self.st, self.base)
                torch.cuda.set_rng_state(rng, dev)
                self.capture_seconds += clocks(dev) - tic
            self.st.copy_(x)
            for k, v in const.items():
                self.base[k].copy_(v)
            for i in range(T):
                if i and i % 64 == 0 and not (self.st[:, 8] == 0).any():
                    break
                if exiting:
                    self.signal.copy_(signal[i])
                self.row.copy_(rows[i])
                self.graph.replay()
                record[i].copy_(self.line)
            state = self.st.clone()
        else:
            for i in range(T):
                if exiting:
                    self.signal.copy_(signal[i])
                record[i].copy_(step(rows[i], state, const))
        z, m, a, live, trace = record.split(widths, -1)
        q = state[:, :6]
        end = {k: p["close_" + k] for k in e.EXEC}
        end.update(const)
        fees = e.cost(end, q).sum(-1)
        cash = e.mark(end, q, state[:, 6]) - fees
        final = state.clone()
        final[:, :6] = 0
        final[:, 6] = cash
        final[:, 7] += fees
        final[:, 8] = torch.where(state[:, 8] == 0, 4.0, state[:, 8])
        bp = 1.0e4 * (cash / const["capital"] - 1)
        if not torch.isfinite(record).all() or not torch.isfinite(final).all() or cash.min() < 0:
            raise ValueError("Invalid account or nonfinite output")
        return dict(
            obs=z.float(),
            mask=m.bool(),
            action=a.float() if nact == 7 else a[..., 0].long(),
            valid=live[..., 0].bool(),
            net_bp=bp,
            final=final,
            evidence=trace[..., :7],
            attempted=trace[..., 7:],
            initial=x,
            cost_bp=final[:, 7] / const["capital"] * 1.0e4,
        )


def update(agent, d, hold):
    return agent.update(d["obs"], d["mask"], d["action"], d["valid"], d["net_bp"], hold)
