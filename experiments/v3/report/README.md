# Dynamic option hedging
**V3 · Final experiment record**

**Lijin Gao** &nbsp; / &nbsp; ECE 1508 · Reinforcement Learning &nbsp; / &nbsp; 12 December 2026

**50,000 common simulated requests**　·　**5 training seeds**　·　**6 policies**　·　**3 benchmarks**

H Masked PPO ranked first on the prespecified risk-adjusted score. J Hybrid PPO ranked second and varied less across training seeds. The account traces tell a more specific story. J often closed immediately. H sometimes reduced the opening position in several steps. Both behaviors cut the amount of time the portfolio carried risk.

[Open the complete results notebook](../V3_Experiment_Record.ipynb) · [Training code and protocol](../README.md)

All 11 figures are displayed below. Select a figure to open its full-resolution PNG. No ZIP, sign-in, GPU or notebook execution is required to read this report.

[1 · Test ranking](#ranking)  /  [2 · Paired comparisons](#paired)  /  [3 · Exit and sizing](#mechanism)  /  [4 · Seeds and checkpoints](#seeds)  /  [5 · Learning](#learning)  /  [6 · Subgroups](#groups)  /  [7 · Protocol](#protocol)  /  [8 · Verification](#verify)  /  [9 · Replot](#replot)

<a name="ranking"></a>
## 1 · Which policy scored highest?

Every return is measured in basis points of initial capital, after all simulated trading costs. One hundred basis points equal one percentage point. For each fitted policy, sort net returns from lowest to highest and compute

$$
R_i=10^4\left(\frac{E_{T,i}}{E_{0,i}}-1\right), \qquad
L_{95}=-\frac{1}{2500}\sum_{i=1}^{2500} R_{(i)},\qquad
S=\overline{R}-L_{95}.
$$

A higher score and a lower tail loss are preferable. Each row averages five **separately calculated** scores. Each deterministic benchmark runs once. The score SD measures variation across fitted seeds.

| Rank · policy | Mean net ↑ | Tail loss ↓ | Score ↑ | vs HOLD | Cost | Score SD |
|:---|---:|---:|---:|---:|---:|---:|
| 1 · H · Masked PPO | -57.93 | 547.71 | **-605.65** | +879.11 | 58.49 | 29.99 |
| 2 · J · Hybrid PPO | -61.97 | 576.31 | **-638.28** | +846.48 | 62.13 | 0.50 |
| 3 · H · MC + V | -62.73 | 605.59 | **-668.32** | +816.43 | 60.03 | 42.29 |
| 4 · H · Discrete SAC | -78.05 | 694.01 | **-772.06** | +712.69 | 80.28 | 197.14 |
| 5 · H · Double DQN | -130.46 | 849.33 | **-979.79** | +504.96 | 133.55 | 94.29 |
| 6 · H · QR-DQN | -169.82 | 870.74 | **-1,040.55** | +444.20 | 171.06 | 171.56 |
| 7 · Fixed wings | -72.70 | 1,410.72 | **-1,483.42** | +1.34 | 66.52 | — |
| 8 · HOLD | -73.72 | 1,411.04 | **-1,484.76** | — | 62.81 | — |
| 9 · Delta template | -157.41 | 1,533.67 | **-1,691.07** | -206.31 | 141.48 | — |

**Where the advantage came from.** H gained 879.11 bp over HOLD. Of that difference, 15.79 bp came from a higher mean and 863.33 bp from a smaller tail loss. J gained 846.48 bp, including 834.73 bp of tail-loss reduction. All six learned policies beat HOLD on the score. Three also beat HOLD on mean net return. Every mean remained negative.

The comparison includes 48,616 funded openings and 1,384 unfilled requests with zero outcome. Trading costs are included in net returns. The cost column helps explain the result and must not be subtracted again.

[![Net return, tail loss, score and cost for six policies and three benchmarks](figures/08_test.png)](figures/08_test.png)

*Each small dot is one fitted seed. A diamond is the across-seed mean. Delta is an option-only template with integer sizing.*

<a name="paired"></a>
## 2 · Did the two PPO policies beat both benchmarks?

Each bootstrap draw resampled the same 50,000 request indices for every method and seed. The calculation rebuilt each seed’s tail and then averaged scores. The four prespecified comparisons used 5,000 draws and a Bonferroni adjustment. Each adjusted interval has 98.75% coverage, targeting at least 95% coverage across the four comparisons.

| Policy vs benchmark | Δ mean | Tail reduction | Δ score | 95% interval | Adjusted interval | Seeds ahead |
|:---|---:|---:|---:|---:|---:|---:|
| J · Hybrid PPO vs HOLD | +11.75 | +834.73 | +846.48 | [828.14, 866.12] | [822.46, 871.79] | 5/5 |
| J · Hybrid PPO vs Delta template | +95.44 | +957.36 | +1052.79 | [1034.62, 1070.94] | [1029.39, 1076.24] | 5/5 |
| H · Masked PPO vs HOLD | +15.79 | +863.33 | +879.11 | [861.02, 898.19] | [856.05, 903.28] | 5/5 |
| H · Masked PPO vs Delta template | +99.47 | +985.95 | +1085.43 | [1067.61, 1103.28] | [1062.19, 1108.06] | 5/5 |

All four adjusted lower bounds exceed zero. The intervals describe uncertainty over **simulated test requests conditional on these trained models**. They do not quantify a new training seed or a different market generator. H led J by 32.63 bp on average and in four of five seeds. That head-to-head ranking is descriptive and falls outside the four adjusted tests.

A positive score gap need not imply a win on every path. H earned more than HOLD on 52.98% of paired requests and tied on 3.43%. J earned more on 52.92% and tied on 3.54%.

[![Paired test score improvements and adjusted confidence intervals](figures/07_paired_effects.png)](figures/07_paired_effects.png)

*The signed differences are measured in bp. Neither plotted interval crosses zero.*

<a name="mechanism"></a>
## 3 · Did the models hedge, reduce the position or leave?

A full policy can voluntarily exit. An **exit-only replay** follows the full policy’s exit instructions at the matching clock, starting from the same opening with no interim adjustments. Its own funding and risk checks stay active. A **no-voluntary-exit** policy is separately trained. It can trim the core, change auxiliary positions and be stopped by risk controls.

| Policy | Mean net | Tail loss | Score | Voluntary exits | Risk stops | Minutes | Adjustments |
|:---|---:|---:|---:|---:|---:|---:|---:|
| J · Hybrid PPO | -61.97 | 576.31 | -638.28 | 93.29% | 0.028% | 33.9 | 0.31 |
| J · Exit signals only | -62.77 | 578.78 | -641.55 | 93.26% | 0.082% | 33.8 | 0.00 |
| J · No voluntary exit | -54.31 | 1,349.58 | -1,403.89 | 0.00% | 9.727% | 922.2 | 7.39 |
| H · Masked PPO | -57.93 | 547.71 | -605.65 | 96.45% | 0.096% | 15.3 | 2.10 |
| H · Exit signals only | -57.13 | 767.31 | -824.44 | 95.63% | 0.906% | 15.3 | 0.00 |
| H · No voluntary exit | -51.49 | 613.45 | -664.94 | 0.00% | 0.950% | 1,007.9 | 6.36 |
| HOLD | -73.72 | 1,411.04 | -1,484.76 | 0.00% | 16.724% | 854.9 | 0.00 |
| Delta template | -157.41 | 1,533.67 | -1,691.07 | 0.00% | 21.362% | 807.7 | 73.25 |

The table averages over **all requests**, including unfilled openings. Minutes are trading minutes until termination. Adjustments count filled non-exit decisions.

* **J.** The full model gained only 3.27 bp over exit-only replay. The separately trained no-exit policy gained 80.87 bp over HOLD. Most of the full model’s advantage can be reproduced by its exit timing.
* **H.** The full model gained 218.79 bp over its exit-only replay and 59.29 bp over its separately trained no-exit variant. The no-exit variant retained a score advantage of 819.82 bp over HOLD and earned a higher, less negative mean than full H. These comparisons include partial reductions and trading-cost effects.

These two restrictions interact. Their effects cannot be added to obtain a profit attribution.

[![Comparison of full PPO, restricted exits and signal replay on the same test requests](figures/09_exit.png)](figures/09_exit.png)

*The original plot labels the retrained no-voluntary-exit variant “hedge only”. It can still reduce the core position.*

### First-decision exits and trading activity

The denominator here changes to **48,616 opened accounts per seed**. A first-decision exit records zero elapsed management minutes. Its execution still faces the one-second price delay. An account starting with $g$ pairs trades at least $4g$ lots over entry and final close. A core reduction alone can leave that total unchanged. Extra turnover indicates additional trading, without identifying the hedge’s purpose.

| Policy | Exit at first decision | Any adjustment | Adjustment at minimum turnover | Above minimum turnover | Any voluntary exit |
|:---|---:|---:|---:|---:|---:|
| J · Hybrid PPO | 89.54% | 8.26% | 0.56% | 7.70% | 95.95% |
| H · Masked PPO | 55.17% | 42.95% | 37.70% | 5.25% | 99.20% |
| H · MC + V | 33.18% | 28.05% | 28.05% | 0.00% | 50.29% |
| H · Discrete SAC | 60.00% | 35.89% | 4.91% | 30.98% | 60.00% |
| H · Double DQN | 19.99% | 75.01% | 2.47% | 72.54% | 30.82% |
| H · QR-DQN | 36.64% | 61.84% | 0.77% | 61.07% | 57.01% |
| J · No voluntary exit | 0.00% | 81.93% | 44.40% | 37.53% | 0.00% |
| H · No voluntary exit | 0.00% | 71.04% | 66.21% | 4.83% | 0.00% |

**An observed immediate-close reference.** SAC seeds 11, 47 and 71 closed every funded opening at the first decision. Their entire 50,000-row outcome arrays match exactly. That behavior scored -638.13 bp. J was 0.15 bp below it and H was 32.48 bp above it. This is a post-hoc diagnostic of those three runs. The other two SAC seeds behaved differently.

Two H seeds made no non-exit adjustments. Seeds 29 and 97 adjusted positions without exceeding minimum turnover. Only seed 71 exceeded that minimum for some accounts. The evidence supports better simulated risk management, with a large contribution from shorter exposure. It does not isolate a return from buying protection.

[![First-decision exits, adjustments and additional turnover by training seed](figures/11_behavior.png)](figures/11_behavior.png)

*Values are percentages of funded accounts. A path can both adjust and later exit. Records count only filled changes.*

<a name="seeds"></a>
## 4 · How stable was the ranking?

### Test score by training seed

| Policy | 11 | 29 | 47 | 71 | 97 | Mean | SD |
|:---|---:|---:|---:|---:|---:|---:|---:|
| H · Masked PPO | -638.13 | -584.19 | -638.86 | -583.04 | -584.00 | -605.65 | 29.99 |
| J · Hybrid PPO | -637.64 | -638.14 | -638.99 | -638.13 | -638.50 | -638.28 | 0.50 |
| H · MC + V | -638.47 | -673.02 | -700.50 | -715.70 | -613.92 | -668.32 | 42.29 |
| H · Discrete SAC | -638.13 | -1,075.23 | -638.13 | -638.13 | -870.71 | -772.06 | 197.14 |
| H · Double DQN | -1,023.87 | -874.61 | -1,003.58 | -895.26 | -1,101.64 | -979.79 | 94.29 |
| H · QR-DQN | -959.89 | -843.28 | -1,305.38 | -1,014.80 | -1,079.42 | -1,040.55 | 171.56 |
| J · No voluntary exit | -1,405.06 | -1,422.12 | -1,417.87 | -1,383.99 | -1,390.40 | -1,403.89 | 16.64 |
| H · No voluntary exit | -644.98 | -679.57 | -669.56 | -665.29 | -665.29 | -664.94 | 12.59 |
| J · Exit signals only | -646.31 | -638.14 | -644.75 | -638.13 | -640.43 | -641.55 | 3.79 |
| H · Exit signals only | -638.13 | -943.71 | -638.86 | -958.00 | -943.49 | -824.44 | 169.84 |

J varied by only 0.50 bp across seeds on the score SD measure. H had two results around −638 bp and three around −584 bp. SAC showed the largest dispersion among the six main policies. This variation is economically more informative than a single best run.

### Checkpoints chosen without test paths

Every 32 batches, a deterministic policy snapshot was evaluated on the same 8,192 validation requests. Batch 0 was diagnostic. For each training seed and method the rule maximized validation score over 16 trained snapshots. Ties favored lower cost, then the earlier batch. The last column shows **selected minus batch 512** on the test set. No model was reselected after this comparison.

| Policy | 11 | 29 | 47 | 71 | 97 | Selected score | Batch 512 | Δ score |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| H · Masked PPO | 480 | 288 | 224 | 480 | 512 | -605.65 | -607.90 | +2.26 |
| J · Hybrid PPO | 416 | 480 | 256 | 512 | 384 | -638.28 | -638.24 | -0.04 |
| H · MC + V | 512 | 352 | 512 | 480 | 480 | -668.32 | -675.63 | +7.31 |
| H · Discrete SAC | 32 | 352 | 32 | 32 | 128 | -772.06 | -965.63 | +193.56 |
| H · Double DQN | 352 | 416 | 352 | 448 | 320 | -979.79 | -1,211.84 | +232.05 |
| H · QR-DQN | 32 | 512 | 288 | 32 | 512 | -1,040.55 | -1,078.60 | +38.04 |
| J · No voluntary exit | 320 | 352 | 480 | 512 | 512 | -1,403.89 | -1,412.01 | +8.12 |
| H · No voluntary exit | 512 | 256 | 416 | 480 | 384 | -664.94 | -676.50 | +11.56 |

Validation selection was most useful for Double DQN (+232.05 bp) and SAC (+193.56 bp). For J, the final checkpoint scored 0.04 bp above the validation choice. Both estimates stay in the record.

[![Validation score improvements over the three benchmarks at each checkpoint](figures/05_validation.png)](figures/05_validation.png)

*Same validation paths at all 17 checkpoints. The validation curves include the initialization at batch zero.*

[![Full policy versus no voluntary exit and exit signal replay on validation paths](figures/06_restrictions.png)](figures/06_restrictions.png)

*Full, no-voluntary-exit and exit-only deployments share the same validation clock. Exit-only follows the full model at each checkpoint.*

<a name="learning"></a>
## 5 · What changed during learning?

### A common outcome, different estimators

| Policy | Decision | Parameters updated after a batch |
|:---|:---|:---|
| J · Hybrid PPO | Binary close or continue, then six bounded controls | Joint policy likelihood and state value. An exit has no continuous action term. Four PPO passes. |
| H · MC + V | Sample a legal template | One Monte Carlo policy step with a fitted state-value baseline. |
| H · Masked PPO | Sample a legal template | Four clipped policy and value passes. |
| H · Double DQN | Choose by online Q with masked exploration | Online action selection, target-network evaluation. |
| H · Discrete SAC | Sample a masked categorical distribution | Entropy-regularized actor and twin Q critics. The lower estimate enters the soft target. |
| H · QR-DQN | Rank legal actions by mean predicted quantiles | Quantile Huber loss over 32 quantiles. Targets use the next action selected by the online model. |

The stochastic rollout used complete episodes. The evaluation policy used the deterministic branch, action or control center. The three replay methods each used 16 updates of 4,096 transitions per batch from a 524,288-transition buffer. Double DQN and QR-DQN reduced exploration from 0.35 to 0.05. Discrete SAC used temperature 0.04.

### Early and late training windows

Each arrow compares the average of batches 1–32 with batches 481–512 across five seeds. Training scores reflect exploration and changing batches. The held-out score in section 1 answers the performance question.

| Policy | Live decisions | Steps | Score (bp) | Gradient norm | Step L2 | Voluntary exits |
|:---|---:|---:|---:|---:|---:|---:|
| H · Masked PPO | 18,925,493 | 10,240 | -1,411 → -591 | 1.804 → 0.245 | 0.0241 → 0.0069 | 42.2% → 97.1% |
| J · Hybrid PPO | 50,711,650 | 10,240 | -1,392 → -621 | 5.131 → 0.454 | 0.0159 → 0.0040 | 33.6% → 97.3% |
| H · MC + V | 44,698,970 | 2,560 | -1,547 → -610 | 0.458 → 1.530 | 0.0157 → 0.0066 | 33.7% → 95.2% |
| H · Discrete SAC | 207,626,208 | 40,960 | -1,143 → -1,021 | 0.196 → 0.100 | 0.0205 → 0.0179 | 58.1% → 10.2% |
| H · Double DQN | 123,268,451 | 40,960 | -1,236 → -1,344 | 7.965 → 7.042 | 0.0513 → 0.0188 | 68.4% → 40.9% |
| H · QR-DQN | 119,295,573 | 40,960 | -1,208 → -1,186 | 0.024 → 0.155 | 0.0906 → 0.0466 | 68.8% → 71.5% |

“Steps” counts learner update passes. A single pass can change more than one network. The six main policies saw 564,526,345 live decisions. Exiting early shortens the episode, so identical request budgets do not produce equal numbers of decision points.

[![Training loss, gradient norm, Adam step length and entropy for all six policies](figures/01_learning.png)](figures/01_learning.png)

*Losses target different quantities across algorithms. Gradient norms are measured before clipping and step sizes are actual Adam weight changes. Hybrid entropy includes a continuous density and can be negative.*

[![Value and critic loss, gradients, update size and clipping by policy](figures/02_critic.png)](figures/02_critic.png)

*During the last 32 batches both PPO value networks still exceeded the gradient norm limit on every step. A flatter actor loss does not establish value-function convergence.*

### PPO and transmission to integer trades

The PPO ratio interval was [0.8, 1.2]. Ratio clipping measures the size of the probability change. Gradient clipping limits the norm entering Adam. They answer different questions. Late in training, the actor gradient exceeded its threshold on 21.41% of J steps and 2.19% of H PPO steps. The corresponding ratio fractions were 3.07% and 0.24%.

For J, the six controls describe three risk targets and the strength of intervention, downside stress and margin penalties. The frozen convex planner maps these to continuous holdings. A separate integer search and funding review determine whether a trade is executed.

[![J and H PPO update diagnostics with and without voluntary exits](figures/03_ppo.png)](figures/03_ppo.png)

*PPO diagnostics compare the post-update policy with the one that sampled the batch. Dashed lines show the separately trained no-voluntary-exit policy.*

[![J control distributions, integer trade proposals, filled changes and transaction costs](figures/04_controls.png)](figures/04_controls.png)

*Controls exclude exits. A fill rate is the fraction of live continuations that changed inventory. High conditional fill rates can coexist with immediate exits in most accounts.*

<a name="groups"></a>
## 6 · Which accounts drove the result?

### Long and short openings

| Side · policy | Requests | Net | Tail loss | Score | Voluntary exits |
|:---|---:|---:|---:|---:|---:|
| Long · HOLD | 25,062 | -124.45 | 1,600.80 | -1,725.25 | 0.00% |
| Long · Delta template | 25,062 | -278.34 | 1,749.19 | -2,027.53 | 0.00% |
| Long · J · Hybrid PPO | 25,062 | -114.80 | 800.07 | -914.86 | 98.55% |
| Long · H · Masked PPO | 25,062 | -107.11 | 754.41 | -861.52 | 99.79% |
| Short · HOLD | 24,938 | -22.74 | 494.06 | -516.79 | 0.00% |
| Short · Delta template | 24,938 | -35.86 | 289.81 | -325.68 | 0.00% |
| Short · J · Hybrid PPO | 24,938 | -8.88 | 54.40 | -63.28 | 88.01% |
| Short · H · Masked PPO | 24,938 | -8.52 | 48.76 | -57.28 | 93.09% |

The Delta rule improved the score on short positions relative to HOLD, but its large losses on the long side drove down the aggregate result. H and J improved on both sides. A tail calculated after pooling all requests need not equal a weighted average of subgroup tails.

### Score by simulated family, contract and holding period

The gaps below are descriptive. Caution is warranted near small differences. No subgroup was used to choose a checkpoint.

[![Differences from HOLD by product family, horizon, direction and strike structure](figures/10_subgroups.png)](figures/10_subgroups.png)

*Each bar measures gain over HOLD within the named subgroup. A 0-day horizon opens and closes on the same trading day.*

### Family and product

| Group | N | H PPO | J PPO | HOLD | Delta | H − J |
|:---|---:|---:|---:|---:|---:|---:|
| Family · 50 | 8,298 | -679.1 | -712.1 | -1,556.6 | -1,780.0 | +33.0 |
| Family · 300 | 8,389 | -483.5 | -484.1 | -1,451.4 | -1,629.0 | +0.6 |
| Family · 500 | 8,322 | -277.9 | -252.3 | -1,320.4 | -1,426.8 | -25.7 |
| Family · 1000 | 8,355 | -240.9 | -219.4 | -1,270.3 | -1,366.7 | -21.5 |
| Family · STAR50 | 8,123 | -1,061.7 | -1,138.6 | -1,760.3 | -2,101.9 | +76.9 |
| Family · CHINEXT | 8,513 | -514.6 | -542.6 | -1,437.8 | -1,637.8 | +28.0 |
| Product · 510050 | 4,177 | -715.9 | -746.7 | -1,596.3 | -1,830.6 | +30.8 |
| Product · HO | 4,121 | -638.1 | -674.5 | -1,514.7 | -1,724.9 | +36.3 |
| Product · 510300 | 2,856 | -441.4 | -437.8 | -1,423.5 | -1,586.3 | -3.6 |
| Product · 159919 | 2,745 | -616.4 | -631.8 | -1,537.0 | -1,736.5 | +15.4 |
| Product · IO | 2,788 | -386.3 | -378.4 | -1,393.1 | -1,559.6 | -7.9 |
| Product · 510500 | 4,189 | -262.8 | -239.3 | -1,336.4 | -1,421.5 | -23.4 |
| Product · 159922 | 4,133 | -293.0 | -265.0 | -1,304.0 | -1,431.6 | -28.0 |
| Product · MO | 8,355 | -240.9 | -219.4 | -1,270.3 | -1,366.7 | -21.5 |
| Product · 588000 | 4,034 | -1,058.7 | -1,141.2 | -1,714.0 | -2,087.6 | +82.6 |
| Product · 588080 | 4,089 | -1,064.6 | -1,135.8 | -1,802.5 | -2,115.3 | +71.2 |
| Product · 159915 | 8,513 | -514.6 | -542.6 | -1,437.8 | -1,637.8 | +28.0 |

### Horizon, capacity tier, structure, calendar month offset and funding

| Group | N | H PPO | J PPO | HOLD | Delta | H − J |
|:---|---:|---:|---:|---:|---:|---:|
| Trading days · 0 | 9,944 | -664.9 | -704.8 | -1,281.8 | -1,467.9 | +40.0 |
| Trading days · 1 | 10,028 | -653.6 | -690.8 | -1,504.6 | -1,698.0 | +37.2 |
| Trading days · 3 | 9,879 | -601.8 | -637.8 | -1,488.9 | -1,709.3 | +36.0 |
| Trading days · 5 | 10,183 | -571.1 | -598.3 | -1,564.5 | -1,779.7 | +27.2 |
| Trading days · 10 | 9,966 | -532.2 | -554.5 | -1,531.2 | -1,758.8 | +22.3 |
| Tier · 0 | 10,074 | -25.2 | -32.4 | -235.5 | -238.6 | +7.2 |
| Tier · 1 | 10,006 | -111.4 | -116.5 | -696.5 | -986.8 | +5.1 |
| Tier · 2 | 9,912 | -367.0 | -388.7 | -1,249.1 | -1,512.5 | +21.8 |
| Tier · 3 | 9,953 | -697.7 | -750.7 | -1,621.9 | -1,958.5 | +53.0 |
| Tier · 4 | 10,055 | -1,135.3 | -1,193.7 | -1,991.9 | -2,186.7 | +58.4 |
| Structure · straddle | 18,600 | -447.9 | -466.9 | -1,383.2 | -1,548.8 | +18.9 |
| Structure · strangle | 17,413 | -904.8 | -957.7 | -1,720.8 | -1,976.4 | +53.0 |
| Structure · reverse | 13,987 | -331.0 | -346.2 | -1,234.1 | -1,398.6 | +15.2 |
| Month · 0 | 9,767 | -952.9 | -1,016.6 | -1,740.1 | -2,047.4 | +63.6 |
| Month · 1 | 26,056 | -573.8 | -600.5 | -1,457.5 | -1,651.9 | +26.6 |
| Month · 2 | 14,177 | -344.4 | -350.7 | -1,320.1 | -1,444.6 | +6.3 |
| Opened · 0 | 1,384 | 0.0 | 0.0 | 0.0 | 0.0 | +0.0 |
| Opened · 1 | 48,616 | -614.9 | -648.4 | -1,493.8 | -1,703.7 | +33.4 |

<a name="protocol"></a>
## 7 · Experimental design

### Market and account

The market is synthetic. A 2024 Shanghai exchange-session calendar provides trading clocks. Six product families are equally likely. Products are equiprobable within family. Each request samples one of five horizons (0, 1, 3, 5 or 10 trading days), either a long or short opening with equal probability, and a straddle, strangle or reverse strike pair with probabilities 0.37, 0.35 and 0.28. Listed expiries use the current month and next two calendar months when eligible, with a two-trading-day buffer. Joint strike weights use a Gaussian scale of 1.5 grid steps.

Initial equity is log-uniform from CNY 100,000 to 10 million, rounded to the yuan. Five equally likely capacity tiers request one group or a fraction of funded capacity. A zero-capacity opening remains in the evaluation. The action universe consists of the core call and put, two outer wings and two later-expiry options. Synthetic pricing uses a fixed 1.5% rate. The simulated all-in charges are CNY 2.60 or 20 per lot, with half-spread and a convex depth charge. These are research assumptions.

A controller acts every five trading minutes. Execution uses a one-second delayed quote and a fresh funding check. Ordinary actions face a 50% margin ceiling, a 5% minimum disposal reserve and a 10% loss trigger. The engine checks interim risk at minute marks. Emergency or scheduled liquidation closes the residual inventory. The common engine lets a full policy close immediately after opening.

| Benchmark | Rule and limitation |
|:---|:---|
| HOLD | Retains the opening until a forced stop or the scheduled close. |
| Delta template | Chooses the smallest absolute residual Delta among HOLD and four eligible one-leg option adjustments. Integer lots and funding constraints can leave residual exposure. |
| Fixed wings | On shorts the rule targets full outer-wing protection. On longs it leaves the opening alone. |

The benchmarks lack the full policies’ discretionary exit option. This difference is why section 3 matters.

### Reward, optimizer and evaluation

The training signal uses an episode’s own HOLD comparison and the previous tail threshold $\zeta$. With terminal net return $r$ and matched HOLD return $h$ in bp,

$$
A_{\mathrm{terminal}} = \frac{r-h-20\left[(-r-\zeta)_+ - (-h-\zeta)_+\right]}{100}.
$$

The initial threshold comes from an independent 512-request HOLD calibration sample. After each batch the threshold keeps 90% of its old value and adds 10% of the new empirical 95th loss percentile. This paired terminal target supplies the learning signal. The test score is computed directly from net outcomes. No HOLD outcome is an input to the live actor.

J solves the following convex subproblem for holdings normalized by the original group count, with all coefficients fixed for that decision.

$$
\min_{\ell\le y\le u}\ \frac12\|Ay-b\|_2^2
+\frac12\|(Zy)_-\|_2^2+\frac{\rho}{2}\|y-y_0\|_2^2
+\sum_i\left(a_i|d_i|+h_i(|d_i|-D_i)_+^{3/2}+m_i(-y_i)_+\right),\qquad d=y-y_0.
$$

Squares of affine residuals, squared downside hinges and nonnegative weighted convex trading penalties keep the continuous problem convex. The feasible box restricts coverage and core direction. The subsequent integer search and funding checks are separate operations. The simulation uses a 28-iteration solver checked against Clarabel. H previews a menu of up to 16 masked templates before selecting one. The simulation does not solve J’s six-leg program for each H action.

### Development experiment · J learning rate and gradient limit

Two separate development seeds (163 and 179) ran each pair for 64 batches of 512. The comparisons used 2,048 common development requests. Highest average score won, with lower cost and then grid order breaking ties. Formal training restarted from fresh initializations.


| Learning rate | Clip | Seed 163 | Seed 179 | Mean score | Cost |
|:---|---:|---:|---:|---:|---:|
| 0.0003 | 1 | -1,430.53 | -1,415.47 | -1,423.00 | 57.45 |
| 0.0003 | 5 | -1,432.21 | -1,418.98 | -1,425.60 | 57.44 |
| 0.0001 | 1 | -1,425.16 | -1,421.72 | -1,423.44 | 57.40 |
| 0.0001 | 5 | -1,425.64 | -1,422.60 | -1,424.12 | 57.40 |

The chosen learning rate was **0.0003** and the gradient norm ceiling **1.0**. The leading two configurations differed by less than half a basis point. This screen made an operational choice and does not establish a universally optimal setting.

<a name="verify"></a>
## 8 · Execution record and independent checks

**Runtime**　Colab A100-SXM4-80GB · Python 3.13.18 · PyTorch 2.14.1+cu130 · CUDA 13.0 · NumPy 2.4.6 · FP64 finance and FP32 networks.

On 12 December 2026 in Toronto, preflight passed at 17:14:57, formal training began at 17:18:12, the last checkpoint was selected at 19:13:24, and scoring and figure generation finished at 19:22:14. Formal updates took about 101 minutes across the five seeds, excluding validation. Final test replay took about 8½ minutes.

| Parallel paths | J paths/s | H paths/s | J decisions/s | H decisions/s | Peak GiB |
|:---|---:|---:|---:|---:|---:|
| 128 | 683 | 749 | 123,172 | 124,199 | 0.32 |
| 256 | 1,249 | 1,371 | 235,772 | 236,213 | 0.61 |
| 512 | 2,248 | 2,472 | 443,981 | 462,013 | 1.19 |
| 1024 | 3,962 | 4,529 | 814,577 | 869,760 | 2.35 |
| 2048 | 6,657 | 7,858 | 1,419,372 | 1,635,520 | 4.68 |

Path rates include the independent ledger check. Decision rates use the collection interval alone. The measured widths apply to evaluation. Training always updated on 512 paths.

| Record | Verified extent |
|:---|:---|
| Training | 5 × 512 × 512 = 1,310,720 training requests. The six primary methods share each request within a seed, giving 7,864,320 primary method–request pairs. Two no-exit policies add 2,621,440. |
| Model history | 20,480 training rows, 1,105 validation rows, 85 checkpoint files containing 680 model snapshots, 40 validation choices. All five seed exports matched the corresponding 105 files in the combined archive. |
| Numerical gates | 768 J planner cases with zero integer mismatches, 1,158 menu cases with zero target or mask mismatches, 6,948 execution transitions with zero event mismatches. Sixteen continuous cases matched the reference integer choice. |
| Final evaluation | 25 scored blocks. The last block contributed 848 of its 2,048 lanes. The 93 result columns include selected and final fits, exit replays and benchmarks. A selected final checkpoint can reuse its result. |
| Independent arithmetic | 4,650,000 method–request rows were checked. The largest summary difference was below $3\times10^{-12}$ bp or corresponding metric units. All 16 bootstrap limits were reproduced within $5\times10^{-12}$ bp. |
| Remaining scope | The exports contain terminal rows and audit counters. They do not contain the full per-leg, per-minute event tape needed for an independent replay of every historical fill. |

### What the evidence supports

Both PPO policies improved risk-adjusted management relative to the two main references in this simulator. The comparison gives the policies the option to exit. It leaves the value of adding hedging contracts unresolved. A future matched-action experiment could give all methods the same exit times and separate core reductions from changes to auxiliary options. Those runs are outside this record.

<a name="replot"></a>
## 9 · Replot on a CPU

The notebook embeds the ten original charts, one additional behavior chart and the numerical tables behind them. The attached records include the full training and validation logs, calibration settings, development grid, seed choices, test tables, subgroup tables and numerical checks. The [full experiment export](../../../artifacts/v3/) adds the 85 checkpoint files, 25 test blocks and the original simulation source.

**Optional redraw.** Open [V3_Experiment_Record.ipynb](../V3_Experiment_Record.ipynb) locally in Jupyter or VS Code, keep it in the working directory and run the cells in section 9. Python, NumPy, pandas, Matplotlib and IPython are sufficient. The notebook contains its numerical records and never loads a model. Follow the [data guide](../../../artifacts/v3/README.md) to inspect an individual fitted network or paired request.

The notebook includes the 5,000-resample interval endpoints, terminal risk counters, 45 descriptive comparisons and 777 subgroup rows. Change the preview variable to inspect a figure, or set the export directory for local copies.
