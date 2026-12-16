# Dynamic option hedging with a shared convex planner

**J4 experiment record** · ECE 1508 · 16 December 2026

**50,000 simulated test requests** · **5 seeds** · **5 policies** · **3 fixed rules**

[Standalone results notebook](../J4_Experiment_Record.ipynb) · [All 11 figures in one PDF](./J4_Figures.pdf) · [Training and replication](../README.md) · [Weights and raw results](../../../artifacts/j4/README.md)

**Does changing the learner improve the hedge?** Hybrid SAC and Hybrid PPO achieved almost identical risk-adjusted scores. Both usually closed the position as soon as management began. MP-DQN held risk for longer and gained 23.90 bp over a replay that followed its exit instructions without interim trades. These are different ways to improve a portfolio's score.

This experiment adds four learning rules to the J architecture. All five policies use the same observations, convex sizing routine and execution checks. The five PPO fits come from [V3](../../v3/report/README.md). We evaluated them again on the new J4 test set. The H policies were not run on these requests.

## 1. Test results

Net return includes spread, fees and market impact. We compute tail loss as the negative mean of the lowest 2,500 net returns in each fit. **Score = mean net return − tail loss.** Higher is better. The table averages each metric over five separately evaluated fits. Deterministic rules run once. All amounts are basis points of initial capital, except time in trading minutes.

| Rank | Policy | Mean net ↑ | Tail loss ↓ | Score ↑ | Cost ↓ | Score SD | Avg. holding time (min) |
|---:|:---|---:|---:|---:|---:|---:|---:|
| 1 | Hybrid SAC | −60.50 | **554.72** | **−615.23** | 60.80 | 0.41 | 22.72 |
| 2 | Hybrid PPO | −60.71 | 554.73 | −615.44 | 60.88 | 0.52 | 33.68 |
| 3 | MP-DQN | −54.04 | 632.24 | −686.28 | 63.39 | 65.05 | 534.90 |
| 4 | Quantile MP-DQN | −59.76 | 663.82 | −723.58 | 62.55 | 89.26 | 464.64 |
| 5 | Hybrid MC + V | **−51.55** | 1,089.87 | −1,141.42 | **60.49** | 297.58 | 852.31 |
| 6 | Fixed wings | −72.35 | 1,388.21 | −1,460.56 | 65.25 | — | 859.08 |
| 7 | HOLD | −73.03 | 1,388.55 | −1,461.58 | 61.38 | — | 854.54 |
| 8 | Delta template | −155.71 | 1,516.35 | −1,672.06 | 140.89 | — | 808.03 |

All five policies outscored the three fixed rules. Hybrid MC + V had the highest mean return but also the largest tail loss and the largest variation across seeds among the five policies. For SAC, 833.83 bp of the 846.36 bp score gain over HOLD came from reducing tail loss. The other 12.53 bp came from a higher mean return.

![After-cost mean net returns, tail losses, scores and trading costs](figures/01_test_metrics.png)

*Figure 1. The cost column breaks out charges already included in net returns. Holding time counts active trading minutes to liquidation per request. The 1,328 requests without an opening remain in the denominator with zero return and time.*

## 2. How much evidence separates the policies?

Each of 5,000 bootstrap draws uses the same resampled request indices across all fits and methods. We compute a new worst 5% in each fit, then average the scores. The contrasts below subtract frozen Hybrid PPO. The 98.75% intervals apply the Bonferroni adjustment for four comparisons.

| New learner | Score gap (bp) | 95% interval | Adjusted 98.75% interval | Seeds ahead |
|:---|---:|---:|---:|---:|
| Hybrid SAC | +0.219 | [−0.022, +0.453] | [−0.086, +0.511] | 3/5 |
| MP-DQN | −70.84 | [−74.96, −66.75] | [−76.12, −65.48] | 1/5 |
| Quantile MP-DQN | −108.14 | [−113.47, −102.75] | [−114.97, −101.36] | 0/5 |
| Hybrid MC + V | −525.97 | [−537.48, −514.46] | [−541.09, −511.60] | 0/5 |

**The top two scores are statistically unresolved.** Both SAC intervals include zero. The other three adjusted intervals lie below zero. The intervals quantify test-request uncertainty conditional on the five fitted policies. They do not capture uncertainty from retraining or a different market model.

![Score differences against PPO, including a magnified SAC interval spanning zero](figures/02_paired.png)

*Figure 2. The right panel expands the horizontal scale for SAC. The vertical dashed line marks equal scores. Full precision is available in the [paired comparisons](../../../artifacts/j4/results/analysis/primary.csv).*

## 3. Exiting and trading

Of the 50,000 shared requests, **48,672 opened a position**. We counted first-decision exits and interim fills among those openings. A first-decision exit has a voluntary close and zero elapsed trading minutes. An interim fill is a non-exit decision that changed inventory. A policy may hold a position without trading, so these two rates need not sum to 100%.

![First-decision exit rates, non-exit fills and mean holding time](figures/03_behavior.png)

*Figure 3. SAC exited immediately on 94.91% of openings and traded before exit on 2.68%. For PPO the corresponding rates were 89.61% and 8.24%. In seeds 11 and 97, SAC closed every funded position at the first decision.*

For the **exit-only replay**, we kept the opening portfolio and replayed each full policy's exit signals at the original decision times. The replay had its own funding checks and risk stops. This contrast measures the contribution of interim trading given those signals. A policy trained from scratch with a different action set could make different exit decisions.

| Full policy minus replay | Δ mean (bp) | Δ tail loss (bp) | Δ score (bp) | Fits with a higher score |
|:---|---:|---:|---:|---:|
| Hybrid SAC | −0.012 | −0.010 | −0.0015 | 1/5 |
| Hybrid PPO | +0.869 | −2.938 | +3.806 | 5/5 |
| MP-DQN | +8.430 | −15.470 | +23.900 | 4/5 |
| Quantile MP-DQN | +5.191 | +19.870 | −14.680 | 2/5 |
| Hybrid MC + V | +13.232 | −113.427 | +126.659 | 5/5 |

![Five seed-level score differences for each policy compared with its own exit replay](figures/04_exit_replay.png)

*Figure 4. SAC's score barely changed when the replay omitted interim trades. MC + V gained the most over its own replay, yet its full-policy score remained the lowest among the learners. MP-DQN improved on its replay in four fits and lost about 101 bp in seed 97.*

## 4. Which requests benefited?

We recomputed each group's tail using that group's own returns, including unfilled requests. For a non-integer 5% count we give the boundary observation fractional weight. The rows partition the same requests in several ways and cannot be added together.

![Score differences against HOLD by side, strike structure, planned horizon and product family](figures/05_subgroups.png)

*Figure 5. SAC's score gain over HOLD was about 806 bp for long pairs and 461 bp for short pairs. Both sides mix straddles, ordinary strangles and reverse pairs. The horizon is the requested time to scheduled close. Actual holding time can be much shorter. These comparisons are descriptive.*

## 5. What changed during training?

Each new policy trained on 512 batches of 512 simulated requests for each seed. The four learners saw the same requests with separate exploration streams. The figures below cover the four new learners across five seeds. The PPO reference stayed frozen throughout.

![Training score relative to HOLD, voluntary exits and moving loss threshold for each learner](figures/06_learning.png)

*Figure 6. Points average 16 consecutive batches per seed before summarizing across seeds. The top row averages batch-level score gaps. It differs from a score computed by pooling paths. The exit rate here includes voluntary exits at any decision, with all requests in the denominator.*

The learning reward compares each policy with HOLD on the same path. Let R and H be terminal net returns in bp, and let ζ be the loss threshold carried into the batch. The paired reward is

$$
r = \frac{R-H-20\left[(-R-\zeta)_+ - (-H-\zeta)_+\right]}{100}.
$$

Losses beyond ζ receive extra weight. A separate 512-request HOLD sample initializes ζ for each seed. The next threshold retains 90% of its previous value and adds 10% of the current policy's empirical 95th percentile of loss. Evaluation uses the exact empirical tail described in Section 1.

![Actor and critic losses, gradient norms and realized parameter updates across batches](figures/07_diagnostics.png)

*Figure 7. The critic gradient is its L2 norm before clipping. The dashed line marks the clip threshold of 1. The actor step is the L2 distance moved by Adam. Each column uses the learner's own loss definition and vertical scale. A lower loss across different algorithms does not imply a better hedge.*

Critic updates reached the clipping threshold frequently for MC + V, SAC and MP-DQN. The mean recorded clipping fractions were 97.70%, 96.89% and 97.63%, respectively, compared with 3.29% for Quantile MP-DQN. Some late checkpoints performed much worse on validation. Section 6 shows why checkpoint selection mattered.

![Six normalized J controls on continuation decisions only](figures/08_controls.png)

*Figure 8. Exit actions contribute no control values. We pool the actual continuation counts across seeds for each window. In the two hatched SAC windows there were only three and five continuation decisions, respectively. Pale cells elsewhere indicate averages near zero, which can also arise when opposite actions cancel.*

## 6. Validation and seed sensitivity

We scored the initial policy and every 32nd batch on 8,192 shared validation requests. Only trained checkpoints were eligible. The highest validation score won for each method and seed, with ties broken by lower cost and then earlier batch. The four new learners made 20 selections before any J4 test request was scored.

| Selected batch | 11 | 29 | 47 | 71 | 97 |
|:---|---:|---:|---:|---:|---:|
| Hybrid SAC | 32 | 352 | 256 | 64 | 32 |
| Hybrid PPO, frozen V3 | 416 | 480 | 256 | 512 | 384 |
| MP-DQN | 512 | 384 | 256 | 480 | 320 |
| Quantile MP-DQN | 512 | 384 | 32 | 480 | 416 |
| Hybrid MC + V | 416 | 512 | 512 | 512 | 512 |

![Validation score by checkpoint, with the selected batch marked for each seed](figures/09_validation.png)

*Figure 9. The five colors represent training seeds. Some markers coincide. PPO retained the checkpoints chosen in V3. The [selection file](../../../artifacts/j4/results/locked.json) records the new choices.*

| Test score (bp) | 11 | 29 | 47 | 71 | 97 |
|:---|---:|---:|---:|---:|---:|
| Hybrid SAC | −615.16 | −615.06 | −614.82 | −615.92 | −615.16 |
| Hybrid PPO | −615.02 | −615.17 | −616.30 | −615.16 | −615.57 |
| MP-DQN | −664.35 | −614.71 | −679.12 | −680.90 | −792.32 |
| Quantile MP-DQN | −738.80 | −623.15 | −813.70 | −639.22 | −803.04 |
| Hybrid MC + V | −1,420.60 | −770.98 | −896.72 | −1,202.79 | −1,416.00 |

![Selected and final checkpoint test scores for each seed and new learner](figures/10_stability.png)

*Figure 10. Selection on validation improved average test scores over the final checkpoints by 312.66 bp for SAC, 440.14 bp for MP-DQN, 395.18 bp for Quantile MP-DQN and 0.27 bp for MC + V. The final checkpoint was a diagnostic comparison only.*

## 7. How far into the tail does the improvement extend?

![Empirical quantiles of after-cost returns within the worst five percent](figures/11_tails.png)

*Figure 11. Each curve uses every tenth order statistic from rank 10 through 2,500. Higher curves indicate smaller losses at that rank. Scores use all 2,500 observations. The curves compare ordered returns across fits and do not match path identities.*

The leading pair limited exposure quickly, reducing losses over much of the tail. A high score alone cannot establish that a policy learned effective ongoing risk management. For that question, compare a policy with its own exit replay and examine how often it actually traded.

## 8. Design and reproducibility

**Decisions and execution.** Each policy observes 71 account, market and leg features every five trading minutes. It can exit or continue. On continuation the policy emits normalized Delta, Gamma and Vega targets plus weights governing intervention, stress and margin. A common 28-iteration convex solver sizes positions across six options. The engine chooses integer lots, screens the trade at submission and again one second later, and monitors risk every minute. The opening pair, two same-expiry wings and two next-expiry options share the same simulated market and cost rules.

| Policy | What changes during training |
|:---|:---|
| Hybrid SAC | Two Q networks evaluate exit and continuation. The actor averages the branches using their probabilities, samples conditional controls and receives entropy bonuses. |
| Hybrid PPO | The original learner used a clipped joint likelihood ratio for exit or continuation with six controls. J4 evaluates the five frozen fits. |
| MP-DQN | A parameter actor proposes six controls. The online critic compares exit and continuation in separate passes. A lagged critic values the selected action. |
| Quantile MP-DQN | Each branch estimates 32 return quantiles. The mean across quantiles determines the chosen branch. |
| Hybrid MC + V | A learned state value supplies a baseline for a single policy-gradient update from complete episodes. |

**Budget.** Each learner sees 1,310,720 requests over five seeds. The four new learners share those scenarios, yielding 5,242,880 policy episodes. The MC learner makes one update per batch. The three replay-based learners take 16 updates with 4,096 transitions each. Equal request counts therefore give different optimizer workloads.

**Recorded run.** The A100 80 GB run started formal updates at 15:51:54 UTC and finished scoring and analysis at 17:15:39 UTC on 16 December 2026. The export includes 10,240 training rows, 595 validation rows, 85 four-model checkpoint files, the PPO reference, 25 test blocks, audit files and the source snapshot. The CPU checker loads 345 model states and checks the published estimates against individual outcomes. It does not regenerate market paths.

**Scope.** All returns come from one synthetic market specification with six product families, stylized liquidity and option-only trades. The Delta benchmark uses an integer option template. Neither historical performance nor results under changed trading rules can be inferred from this simulation. J4 reuses V3 training and validation blocks and reserves a fresh test stream beginning at block 4,500,000. Comparisons with the previous H ranking would require a common test set.

[Browse the 195 exported files](../../../artifacts/j4/README.md) · [Inspect the run on CPU](../../../artifacts/j4/inspect_run.py) · [Rebuild the figures](../build_record.py) · [Run the A100 experiment](../J_Track_Four_Learners_A100.ipynb)
