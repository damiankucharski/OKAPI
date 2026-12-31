# Fusion Operators

<div class="ok-meta-strip">
  <span class="ok-badge ok-badge--id">okapi.operators</span>
  <span class="ok-badge ok-badge--id">okapi.node</span>
  <span class="ok-badge">8 Operators</span>
</div>

<p class="ok-lead">Mathematical definitions, parameters, duplicate-detection codes, and memory behaviour for every Operator Node in OKAPI 2.0.0.</p>

Every Operator Node collects the `evaluation` field of its parent Value Node together with the `evaluation` fields of its child Value Nodes into an input tensor $\mathbf{P}_{\mathrm{in}} \in \mathbb{R}^{A \times N_{\mathcal{V}} \times D_{\mathrm{out}}}$, where $A$ is the total input arity (one parent contribution plus $A - 1$ child contributions). Slice $i = 1$ always holds the parent contribution. The operator reduces along axis $0$ independently at each instance $q \in \{1, \ldots, N_{\mathcal{V}}\}$ and output position $d \in \{1, \ldots, D_{\mathrm{out}}\}$, producing $\mathbf{P}_{\mathrm{out}} \in \mathbb{R}^{N_{\mathcal{V}} \times D_{\mathrm{out}}}$.

## Summary of Operators

| Alias (`okapi.operators`) | Class (`okapi.node`) | Code | Learnable parameters | Default set | Evaluation path |
| --- | --- | --- | --- | :---: | --- |
| `MEAN` | `MeanNode` | `MN` | None | Yes | Streaming |
| `MAX` | `MaxNode` | `MAX` | None | Yes | Streaming |
| `MIN` | `MinNode` | `MIN` | None | Yes | Streaming |
| `WEIGHTED_MEAN` | `WeightedMeanNode` | `WMN[...]` | $A$ weights ($\sum w_i = 1, w_i \ge 0$) | Yes | Streaming |
| `CLOSE_THRESHOLD` | `CloseThresholdNode` | `THCLOSE[t]` | $\tau \in [0, 1]$ | Yes | Chunked on PyTorch |
| `FAR_THRESHOLD` | `FarThresholdNode` | `THFAR[t]` | $\tau \in [0, 1]$ | Yes | Chunked on PyTorch |
| `LOGIT_MEAN` | `LogitMeanNode` | `LMN[t,s]` | $\kappa_{\mathrm{logit}} \in [0.05, 50]$, $b_{\mathrm{logit}} \in \mathbb{R}$ | Optional | Streaming |
| `WEIGHTED_LOGIT_MEAN` | `WeightedLogitMeanNode` | `WLMN[...]` | $A$ free weights ($w_i \in [0, 50]$) | Optional | Streaming |

## Probability Averaging and Extrema

### Mean (`MEAN`)

Computes the arithmetic mean across all $A$ contributing tensors at every output position:

$$
\mathrm{Mean}(\mathbf{P}_{\mathrm{in}}) = \frac{1}{A} \sum_{i=1}^{A} \mathbf{P}_{\mathrm{in}, i}.
$$

### Max and Min (`MAX`, `MIN`)

Select the largest or smallest contribution across the $A$ inputs at every output position:

$$
\mathrm{Max}(\mathbf{P}_{\mathrm{in}})_{q, d} = \max_{1 \le i \le A} \mathbf{P}_{\mathrm{in}, i, q, d},
\qquad
\mathrm{Min}(\mathbf{P}_{\mathrm{in}})_{q, d} = \min_{1 \le i \le A} \mathbf{P}_{\mathrm{in}, i, q, d}.
$$

### Weighted Mean (`WEIGHTED_MEAN`)

Computes a convex combination of inputs:

$$
\mathrm{WMean}(\mathbf{P}_{\mathrm{in}}) = \sum_{i=1}^{A} w_i \, \mathbf{P}_{\mathrm{in}, i},
\qquad \sum_{i=1}^{A} w_i = 1, \quad w_i \ge 0.
$$

Weights are maintained on the simplex whenever the node arity changes during mutation:

- **Adding a child:** draw $w_{\mathrm{new}} \sim \mathrm{Uniform}(0, 1)$ for the new child and scale all existing weights by $(1 - w_{\mathrm{new}})$:

$$
w_i' = w_i (1 - w_{\mathrm{new}}), \quad i = 1, \ldots, A.
$$

- **Removing child $j$ (with $w_j < 1$):** rescale the remaining weights by $1 / (1 - w_j)$:

$$
w_i' = \frac{w_i}{1 - w_j}, \quad i \neq j.
$$

During parameter perturbation, Gaussian noise scaled by `mutation_strength` is added to the weights, values are clipped to keep them positive, and the vector is renormalised to sum to one.

## Threshold Operators

`CLOSE_THRESHOLD` and `FAR_THRESHOLD` select, independently at each position $(q, d)$, the contribution closest to or farthest from a learnable threshold $\tau \in [0, 1]$:

$$
\mathrm{Close}_\tau(\mathbf{P}_{\mathrm{in}})_{q, d} = \mathbf{P}_{\mathrm{in}, i^*, q, d}, \quad i^* = \arg\min_{i} \lvert \mathbf{P}_{\mathrm{in}, i, q, d} - \tau \rvert,
$$

$$
\mathrm{Far}_\tau(\mathbf{P}_{\mathrm{in}})_{q, d} = \mathbf{P}_{\mathrm{in}, i^*, q, d}, \quad i^* = \arg\max_{i} \lvert \mathbf{P}_{\mathrm{in}, i, q, d} - \tau \rvert.
$$

When all predictions are non-negative, $\mathrm{Close}_0$ reduces to $\mathrm{Min}$ and $\mathrm{Far}_0$ reduces to $\mathrm{Max}$. Because selection depends on the prediction values at each position, different samples, pixels, or classes can draw from different base models inside the same fusion tree. The threshold $\tau$ is initialised randomly in $[0, 1]$ and updated via Gaussian perturbation clipped to $[0, 1]$.

## Operators in Log Space

Arithmetic averaging in probability space preserves consensus, but it cannot accumulate independent log-odds evidence or shift a calibration intercept. Consider calibrated posterior probabilities $p_i = \Pr(Y = 1 \mid Z_i)$ with common positive-class prior $\pi = \Pr(Y = 1)$. Under conditional independence of the signals given $Y$, Bayes' rule yields

$$
\operatorname{logit} \Pr(Y = 1 \mid Z_1, \ldots, Z_A)
= \sum_{i=1}^{A} \operatorname{logit}(p_i) - (A - 1) \operatorname{logit}(\pi).
$$

With $\pi = 0.5$, two independent models that both output $0.8$ stay at $0.8$ under arithmetic averaging, whereas additive log-odds fusion produces $\operatorname{sigmoid}(2 \operatorname{logit}(0.8)) \approx 0.94$. When signals are correlated, however, an unscaled logit sum becomes overconfident. The learnable multiplier and free weights in the two operators below allow evolution to attenuate correlated evidence while retaining access to log-odds combination.

Both operators clip inputs to $[\epsilon, 1 - \epsilon]$ with $\epsilon = 10^{-6}$ before taking logarithms and clamp the combined logit to $[-30, 30]$ before exponentiation or the sigmoid map.

### Logit Mean (`LOGIT_MEAN`)

For binary single-channel tensors (`shape[-1] == 1`):

$$
\mathrm{LogitMean}(\mathbf{P}_{\mathrm{in}}) = \operatorname{sigmoid}\!\left(\kappa_{\mathrm{logit}} \frac{1}{A} \sum_{i=1}^{A} \operatorname{logit}(\mathbf{P}_{\mathrm{in}, i}) + b_{\mathrm{logit}}\right),
$$

where $\kappa_{\mathrm{logit}} \in [0.05, 50]$ is an evolved multiplier (initialised from a log-normal distribution around $1$) and $b_{\mathrm{logit}} \in \mathbb{R}$ is an evolved shift (initialised from $\mathcal{N}(0, 0.3^2)$). Setting $b_{\mathrm{logit}} = 0$ and $\kappa_{\mathrm{logit}} = 1$ recovers the logit mean; setting $\kappa_{\mathrm{logit}} = A$ and $b_{\mathrm{logit}} = -(A - 1)\operatorname{logit}(\pi)$ recovers the conditionally independent Bayes rule.

For multiclass tensors (`shape[-1] > 1`), `LogitMeanNode` averages log probabilities component-wise, scales by $\kappa_{\mathrm{logit}}$, clamps to $[-30, 30]$, and exponentiates:

$$
\mathrm{LogitMean}(\mathbf{P}_{\mathrm{in}}) = \exp\!\left(\kappa_{\mathrm{logit}} \frac{1}{A} \sum_{i=1}^{A} \log \mathbf{P}_{\mathrm{in}, i}\right).
$$

In the multiclass branch, `shift` is not applied because a common additive offset cancels after simplex normalisation. Configure `postprocessing_function=scale_vector_to_sum_1` when outputs must sum to one.

### Weighted Logit Mean (`WEIGHTED_LOGIT_MEAN`)

Applies non-negative weights $w_i \in [0, 50]$ directly in logit space without normalising them to sum to one. For binary single-channel tensors:

$$
\mathrm{WLogitMean}(\mathbf{P}_{\mathrm{in}}) = \operatorname{sigmoid}\!\left(\sum_{i=1}^{A} w_i \operatorname{logit}(\mathbf{P}_{\mathrm{in}, i})\right).
$$

The relative weight ratios control each model's influence, while the total scale $\sum_i w_i$ acts as an inverse temperature. Equal weights reproduce `LogitMeanNode` with zero shift, making `WeightedLogitMeanNode` a strict generalisation of `LogitMeanNode` (without intercept) and a weighted counterpart in log-odds space to `WeightedMeanNode`. A weight of $0$ suppresses a model; all-zero weights produce $\operatorname{sigmoid}(0) = 0.5$.

For multiclass tensors, `WeightedLogitMeanNode` computes the weighted product rule:

$$
\mathrm{WLogitMean}(\mathbf{P}_{\mathrm{in}}) = \exp\!\left(\sum_{i=1}^{A} w_i \log \mathbf{P}_{\mathrm{in}, i}\right).
$$

Because weights are unnormalised, adding a child appends a fresh weight drawn from a log-normal distribution around $1$, and removing a child pops its weight without rescaling the remaining coefficients.

## Postprocessing

After each Operator Node computes its output, OKAPI applies the configured global postprocessing function (the identity function by default).

- For rank-based objectives such as ROC-AUC and Average Precision, each class score ordering is evaluated independently, so identity postprocessing is sufficient.
- When downstream consumers or probability-based losses require multiclass vectors summing to one, pass `postprocessing_function=scale_vector_to_sum_1` to `Okapi` (or call `set_multiclass_postprocessing()`).

Note that `Okapi` updates the global postprocessing function at construction time, so avoid mixing engines with different postprocessors concurrently in the same Python process.
