"""Route every policy through the identical V3 J observation and trade solver."""
import engine
import learning
from j_mp import MP
from j_sac import SAC
import design as d

NEW = ("jmc", "jsac", "jmp", "jqr")
ALL = ("j", *NEW)
PARAMS = (3e-4, 1.0)


class MonteCarlo(learning.Agent):
    def __init__(self, dim, device, seed, **kw):
        super().__init__("j", dim, engine.N_ACTIONS, device, seed, **kw)
        self.monte_carlo = True

    def _config(self):
        return dict(super()._config(), variant="hybrid_mc_v")


def agent(k, seed, params=PARAMS):
    if k == "j":
        return d.agent("j", seed, params)
    opts = dict(actor_lr=params[0], clip=params[1], total_batches=d.V3["batches"])
    cls = {"jmc": MonteCarlo, "jsac": SAC, "jmp": MP, "jqr": MP}[k]
    if cls is MP:
        opts["quantile"] = k == "jqr"
    return cls(engine.width("j"), d.DEV, seed, **opts)


def runner(k, model=None, training=False):
    return d.runner("j" if k in ALL else k, model, training)

