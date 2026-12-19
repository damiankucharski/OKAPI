# Fusion Operators

<div class="ok-meta-strip">
  <span class="ok-badge ok-badge--id">okapi.operators</span>
  <span class="ok-badge">11 operators</span>
  <span class="ok-badge ok-badge--green">O(1) streaming reductions</span>
</div>

<p class="ok-lead">Every internal <code>OperatorNode</code> combines its parent's prediction tensor with one or more child tensors. Each operator declares its exact continuous degrees of freedom via <code>param_count</code>.</p>

## Summary Table

| Alias | Node class | `param_count` | Streaming | Primary regime |
| --- | --- | ---: | :---: | --- |
| `MEAN` | `MeanNode` | `0` | O(1) | Calibrated pools of similar quality |
| `MIN` | `MinNode` | `0` | O(1) | Conjunctive vetoes and strict consensus |
| `MAX` | `MaxNode` | `0` | O(1) | Disjunctive rescues and rare event recall |
| `PROB_XOR` | `ProbXorNode` | `0` | O(1) | Parity interactions |
| `CLOSE_THRESHOLD` | `CloseThresholdNode` | `1` | Chunked | Routing closest to cutoff $t$ |
| `FAR_THRESHOLD` | `FarThresholdNode` | `1` | Chunked | Routing most confident relative to $t$ |
| `LOGIT_MEAN` | `LogitMeanNode` | `2` | O(1) | Independent evidence and global temperature scaling |
| `SPREAD_DAMPENED` | `SpreadDampenedMeanNode` | `4` | O(1) (Welford) | Latent error correlation dampening |
| `WEIGHTED_MEAN` | `WeightedMeanNode` | $K - 1$ | O(1) | Convex combinations in probability space |
| `WEIGHTED_LOGIT_MEAN` | `WeightedLogitMeanNode` | $K + 1$ | O(1) | Heterogeneous noise scales and prior or threshold shifts |
| `CLASS_WEIGHTED_LOGIT` | `ClassWeightedLogitNode` | $K \cdot C$ (binary: $K + 1$) | O(1) | Class specialist routing in multiclass pools |

---

## Probability Averaging

### `MEAN` (`MeanNode`)
Computes the unweighted arithmetic mean across $K$ inputs:

$$
f_{\text{mean}}(\mathbf{x}) = \frac{1}{K}\sum_{i=1}^{K} x_i.
$$

Zero continuous parameters (`param_count = 0`).

### `WEIGHTED_MEAN` (`WeightedMeanNode`)
Computes a convex combination in probability space with weights $w_i \ge 0$, $\sum_{i=1}^K w_i = 1$:

$$
f_{\text{wmean}}(\mathbf{x}) = \sum_{i=1}^{K} w_i x_i.
$$

Because the simplex constraint removes one degree of freedom, `param_count = K - 1`.

---

## Hard Gates & Cutoff Switches

### `MIN` (`MinNode`) and `MAX` (`MaxNode`)
Elementwise minimum and maximum across inputs (`param_count = 0`). Useful for conjunctive vetoes (every detector must agree) and disjunctive rescues (any specialist can trigger a positive call).

### `CLOSE_THRESHOLD` and `FAR_THRESHOLD` (`ThresholdNode`)
Given a learnable threshold $t \in [0, 1]$ (`param_count = 1`), selects for each sample and channel the input value minimizing (`CLOSE_THRESHOLD`) or maximizing (`FAR_THRESHOLD`) $(x_i - t)^2$.

In particular, `FAR_THRESHOLD` with $t \approx 0.5$ implements a sharp confidence switch, deferring to whichever base model is furthest from uncertainty on a given sample.

---

## Calibrated Logit Aggregation

Let $\tilde{x}_i = \operatorname{clip}(x_i, \varepsilon, 1 - \varepsilon)$ with $\varepsilon = 10^{-6}$, and define the centered logit representation:

$$
z_i = \begin{cases}
\log\frac{\tilde{x}_i}{1 - \tilde{x}_i}, & \text{binary } (C = 1), \\
\log \tilde{x}_i - \frac{1}{C}\sum_{c=1}^{C} \log \tilde{x}_{i,c}, & \text{multiclass } (C > 1).
\end{cases}
$$

All logit operators clamp the combined log odds to $[-30, 30]$ for numerical stability, applying $\sigma(m)$ for binary outputs and $\exp(m)$ (followed by simplex renormalization via `postprocessing_function`) for multiclass outputs.

### `LOGIT_MEAN` (`LogitMeanNode`)
Applies a single learnable temperature $T > 0$ and binary shift $s$ (`param_count = 2`):

$$
m = T \cdot \frac{1}{K}\sum_{i=1}^{K} z_i + s \cdot \mathbf{1}_{C=1}.
$$

Setting $T = K$ recovers exact Bayes optimal log odds summation for $K$ conditionally independent calibrated detectors. Note that `param_count` reports `2` (`temperature` and `shift`) as an upper bound across tasks, while `shift` is applied only in the binary (`C = 1`) branch and ignored in multiclass (`C > 1`) mode. More broadly, `total_complexity` is a simple parameter count proxy rather than an exact effective degrees of freedom measure under regularization or shared inputs.

### `WEIGHTED_LOGIT_MEAN` (`WeightedLogitMeanNode`)
Learns free nonnegative input weights $w_i \ge 0$ plus an additive binary intercept $b$ (`param_count = K + 1`):

$$
m = \sum_{i=1}^{K} w_i z_i + b \cdot \mathbf{1}_{C=1}.
$$

Weights are intentionally unnormalized so their sum controls the effective temperature while their ratios reflect each model's reliability (for example, $w_i \propto 1/\kappa_i$ under heterogeneous miscalibration). The intercept $b$ absorbs class prior shifts and asymmetric operating points.

### `CLASS_WEIGHTED_LOGIT` (`ClassWeightedLogitNode`)
Extends logit weighting to a full nonnegative $K \times C$ matrix $W$ (`param_count = K \cdot C` for multiclass, `K + 1` for binary):

$$
m_c = \sum_{i=1}^{K} W_{i,c}\, z_{i,c} + b \cdot \mathbf{1}_{C=1}.
$$

This allows dedicated class specialists to receive high weight exclusively on their active class channel. Multiclass nodes initialize near shared model weights with mild class jitter and evolve via structured 2D perturbations (single entry $(i, c)$, row or column slice, or dimension scaled dense noise).

---

## Dispersion & Parity Pooling

### `SPREAD_DAMPENED` (`SpreadDampenedMeanNode`)
Computes the mean logit $\bar{z}$ and the cross model logit standard deviation $s$ in a single O(1) memory pass via **Welford's online algorithm**, then applies a smooth dispersion gain (`param_count = 4`: `w_low`, `w_high`, `tau`, `gamma`):

$$
g(s) = w_{\text{low}} + (w_{\text{high}} - w_{\text{low}})\,\sigma\!\big(\gamma\,(s - \tau)\big),
\qquad
m = g(s)\,\bar{z}.
$$

When $w_{\text{low}} < w_{\text{high}}$, suspiciously tight agreement across models (small $s$) dampens confidence to guard against shared correlated errors, while genuine independent scatter (large $s$) receives full evidence gain.

### `PROB_XOR` (`ProbXorNode`)
Exact probabilistic parity operator with zero parameters (`param_count = 0`):

$$
f_{\text{xor}}(\mathbf{x}) = \frac{1}{2}\!\left(1 - \prod_{i=1}^{K} (1 - 2\operatorname{clip}(x_i, 0, 1))\right).
$$

For $K = 2$, this reduces exactly to $a(1 - b) + (1 - a)b$ and generalizes associatively to arbitrary $K$ in a single streaming pass.
