"""An independent, discarded mini-run on full-length episodes before training."""
import torch
import design as d
from j_agents import NEW, agent, runner
from rollout import update

def probe(size=64):
    p, pack = d.tape(size, 4600002)
    ref = d.check_collect(runner("hold"), p, pack)[0]["net_bp"]
    metrics = {}
    for k in NEW:
        a = agent(k, 227)
        a.zeta = float(torch.quantile(-ref, .95))
        run = runner(k, a, True)
        d0, x, _, info = d.check_collect(run, p, pack)
        s = update(a, d0, ref)
        assert s['decisions']==info['decisions'] and s['step_l2']>0 and s['critic_step_l2']>0, (k,s)
        assert s['update_steps']==(1 if k=='jmc' else 16)
        assert (d0['action'][...,1:][d0['action'][...,0]>.5]==0).all()
        # Native graph and eager paths must agree for the deterministic policy.
        replay=runner(k,a)
        der=replay.collect(p,pack,limit=3)
        replay.graphs=False
        eager=replay.collect(p,pack,limit=3)
        assert torch.equal(der["valid"],eager["valid"])
        assert torch.equal(der["evidence"],eager["evidence"]),k
        assert torch.allclose(der["action"],eager["action"],atol=2e-6,rtol=1e-5),k
        metrics[k]=dict(decisions=s['decisions'],actor_step=s['step_l2'],
                        critic_step=s['critic_step_l2'],updates=s['update_steps'],
                        max_cash_gap=info["max_cash_gap_cny"],trades=int(x[:,4].sum()))
        print('PREFLIGHT',k,metrics[k],flush=True)
        del a,run,replay,d0,x,der,eager
    return metrics

if __name__ == '__main__':
    print(d.backend(), flush=True)
    probe(512)
