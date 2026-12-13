# How V3 hedges an option portfolio

[Project setup](../README.md) · [Run the experiment](../experiments/v3/README.md) · [Recorded results](../experiments/v3/report/README.md)

V3 asks how to manage an option position after entry. **J** learns which risks to target and delegates order sizing to a convex optimizer. **H** chooses one of 16 portfolio adjustments. Both can exit early. They trade the same simulated options under the same funding and execution rules.

## Follow one account

The [market generator](../experiments/v3/market.py) assigns six contracts in a fixed order. Positive quantities are long and negative quantities are short.

| Slots | Contracts | Role |
| --- | --- | --- |
| 1–2 | Opening call and put | The core pair, with equal or different strikes |
| 3–4 | Higher-strike call and lower-strike put | Same-expiry wings |
| 5–6 | Next-expiry call and put | Initially at the money, with strikes fixed after entry |

Let **g** denote the number of funded opening pairs. With ten short pairs, the position starts at `(-10, -10, 0, 0, 0, 0)`. H action 8 adds five lots on each wing. Action 11 instead leaves five short pairs. Each proposal specifies **target holdings**. The trade is the difference from current holdings.

### What the policies observe

Every five trading minutes the [engine](../experiments/v3/engine.py) supplies 71 scaled inputs. There are 21 account, contract, time and risk fields, the five-minute log return and trailing volatility, plus eight fields per leg. These cover inventory, moneyness, relative premium, Delta, implied volatility, relative half-spread, depth and margin.

H also sees five values per action, bringing its total to 151. The previews show eligibility, estimated cost and resulting Delta, Vega and margin at current quotes. The engine masks infeasible proposals and duplicate targets after their first occurrence. Neither policy sees future fills or the eventual HOLD return.

### What can actually trade

Equity equals cash plus signed positions marked at midprices with contract multipliers. Ordinary orders face checks at submission and again one second later. Each intermediate leg must fit the funding limits. A rejected order leaves holdings unchanged.

- Margin cannot exceed 50% of equity. Equity after costs must exceed 90% of initial capital.
- Free cash must cover the larger of 5% of initial capital and estimated liquidation needs, including short buybacks after margin release.
- Short wings require matching long core cover. Next-expiry positions must remain nonnegative.

Fills incur half-spread, fees and additional impact beyond displayed depth. Minute checks trigger liquidation if equity falls to 90% of initial capital or below, or margin exceeds half of equity or available cash before margin. Remaining positions close at 14:50:01 Shanghai time on the last day.

## J · Hybrid PPO and joint sizing

One [actor](../experiments/v3/learning.py) chooses exit or continuation. Only continuation uses six continuous controls, each bounded between −1 and 1. PPO scores the joint decision. Gradients update the actor without differentiating through the [solver](../experiments/v3/solver.py).

| Control | Meaning in the sizing objective |
| --- | --- |
| 1 · Delta | Target directional exposure per opening pair |
| 2 · Gamma | Target curvature exposure, scaled by 0.005 × spot |
| 3 · Vega | Target volatility exposure, scaled by dividing by spot |
| 4 · Intervention | Weight on risk and collateral relative to trading friction, from 0 to 10 |
| 5 · Stress | Weight on squared downside across ±3% spot moves crossed with ±4 volatility points, from 0 to 4 |
| 6 · Collateral | Weight on margin for short positions, from 0 to 4 |

The first three targets equal twice their respective controls. A zero Delta target asks for directional neutrality. The planner takes 28 continuous optimization steps, then compares 64 floor-or-ceiling combinations with keeping the current portfolio. Funding checks still apply.

## H · Masked discrete decisions

The [menu](../experiments/v3/engine.py) recomputes the following targets at each decision. Paired IDs follow the order shown.

| ID | Proposed adjustment |
| --- | --- |
| 0 / 1 | Hold / exit fully |
| 2 / 3 | Move Delta toward zero using the wing call / put |
| 4 / 5 | Move Delta toward zero using the next-expiry call / put |
| 6 / 7 | Set the wing call / put to g long lots |
| 8 / 9 | Set both wings to half of g rounded up / all g lots each |
| 10 / 11 | Keep 75% / 50% of each leg, rounding magnitudes down and retaining at least one lot per core leg |
| 12 / 13 | Propose rolling half the core call / put, rounded down, into the next expiry. A target that would short a next-expiry leg is masked. |
| 14 | Adjust the next-expiry pair together toward zero Vega, clipping each to 0 through g |
| 15 | Clear all four auxiliary legs |

Monte Carlo policy gradient with a value baseline and masked PPO learn from complete episodes. Double DQN, discrete SAC and QR-DQN learn from replay, estimating action values, entropy-adjusted values and return quantiles respectively.

## Training reward and evaluation

Intermediate rewards are zero. Let $r$ and $h$ be net returns in basis points for the policy and HOLD on the same path. With $d(x)=\max(-x-\zeta,0)$, the [terminal reward](../experiments/v3/learning.py) is

$$
G = \frac{r-h-20[d(r)-d(h)]}{100}.
$$

The penalty emphasizes losses beyond a shared threshold. After scoring each batch, the learner moves the threshold 10% toward the batch’s 95th percentile of losses.

[Evaluation](../experiments/v3/statistics_v3.py) subtracts the mean loss in the worst 5% of paths from mean net return for each trained policy, then averages scores across five seeds. All 50,000 shared requests count, including unfunded requests with zero return.

The paths are simulated. Early exits and position reductions can improve scores by shortening exposure. A higher score alone cannot tell us whether the improvement came from better hedge sizing or earlier exits.
