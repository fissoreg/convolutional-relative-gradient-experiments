# Prior-art and novelty audit

Date of audit: 2026-07-20

## TL;DR

This repository does **not** introduce a new invertible-convolution layer.
Hoogeboom, van den Berg, and Welling (2019) already give the periodic
convolution, its Fourier block decomposition, its exact log-determinant, and
its frequency-by-frequency inverse.

Nor should the repository claim the first natural or relative gradient for
convolutional filters. That geometry has substantial precedent in
convolutive ICA and blind deconvolution, including multichannel FIR filters,
frequency-domain implementations, pullback metrics for time-domain filter
coefficients, and 2-D image deconvolution.

The defensible contribution of this repository is narrower: it translates
those ideas into the notation of periodic convolutional normalizing flows,
provides a compact and independently checked implementation, and measures the
result in controlled linear-Gaussian experiments. Whether that synthesis
contains a publishable theoretical novelty is **not established** here.

## Component-by-component comparison

| Component | Closest prior art found | What this repository does | Assessment |
|---|---|---|---|
| Periodic invertible convolution | Hoogeboom et al. (2019), Section 3.2 | Uses the same circular boundary condition and channel matrix at each spatial frequency | Reproduction |
| Fourier log-determinant and inverse | Hoogeboom et al. (2019), equations 11-13 | Implements and independently checks the frequency-block formulas | Reproduction and verification |
| Relative gradient on invertible matrices | Gresele et al. (2020) | Reuses the update `G A^T A` and the cancellation of the inverse in the log-determinant gradient | Direct specialization of prior work |
| Convolutional extension of the 2020 method | Gresele et al. explicitly left the precise tensor derivation and experiments for future work | Carries out that derivation for circular convolutions and supplies experiments | Completion of a stated extension; novelty not implied |
| Natural/relative learning of convolutional filters | Amari et al. (1997), later convolutive-ICA and blind-deconvolution work | Expresses the update as independent channel-matrix operations in Fourier bins | Strong prior conceptual and algorithmic precedent |
| Frequency criterion with time-domain FIR updates | Gunther and Moon (2006) derive a pullback Riemannian metric for impulse-response coefficients | Uses a restricted metric for compact supported kernel coordinates | Close prior art; exact equivalence still needs a formal comparison |
| Two-dimensional convolutional relative optimization | Bronstein et al. (2004) apply relative optimization to blind image deconvolution | Tests a 2-D multichannel periodic Gaussian flow | Different application framing, not a first use on 2-D convolution |
| Optimizer comparison | Hoogeboom et al. train full flow architectures with Adamax; older signal-processing papers compare several adaptive rules | Compares projected Euclidean and relative directions under one Armijo line search | Controlled diagnostic, not a benchmark against Hoogeboom's training method |

## What the equations show

For a circular multichannel convolution `A_K`, Fourier transformation gives

```text
U A_K U* = direct_sum_omega K_hat(omega).
```

This is the periodic-convolution construction already used by Hoogeboom et
al. It immediately gives

```text
log|det A_K| = sum_omega log|det K_hat(omega)|
```

and a blockwise inverse. Those are prior art.

Starting from the matrix relative gradient of Gresele et al.,

```text
Delta A = (G A^T) A,
```

and restricting the Lie-algebra factor `G A^T` to circular convolutions gives

```text
Delta A = P_conv(G A^T) A.
```

For the Gaussian whitening objective used in the scale-up, this becomes

```text
B_hat(omega)       = E[y_hat y_hat*] - I
Delta K_hat(omega) = B_hat(omega) K_hat(omega).
```

The code verifies this identity against a separately constructed dense
`P_conv(G A^T) A` reference. That is useful evidence that the implementation
matches the derivation. It is not evidence that the derivation is historically
new: closely related natural-gradient convolution and deconvolution rules
appear in the signal-processing literature.

## Claims that the evidence supports

- The implementation exactly reproduces periodic convolution,
  log-determinants, and inverses without constructing an image-sized Jacobian.
- The Fourier update agrees numerically with the restricted dense relative
  gradient.
- Under the repository's synthetic linear-Gaussian objective and shared Armijo
  line search, the relative direction is much less sensitive to conditioning
  than the projected Euclidean direction.
- Compact support is not closed under convolution; the tested compact model
  therefore uses a metric restricted to its supported coordinates.
- The repository is a reproducible bridge between normalizing-flow notation
  and older relative/natural-gradient convolutional optimization.

## Claims that the evidence does not support

- A new periodic or invertible-convolution architecture.
- A new FFT determinant or inverse formula.
- The first natural or relative gradient for convolutional filters.
- Better training than Hoogeboom et al.'s Adamax-trained nonlinear image
  flows.
- An advantage on natural images or nonlinear flow architectures.
- A settled publication-level novelty claim.

## What would be needed before a paper claim

1. Formally map the update to the natural-gradient algorithms for FIR
   multichannel blind deconvolution and state precisely what, if anything,
   differs.
2. Compare the compact-support metric with the pullback construction of
   Gunther and Moon.
3. Evaluate a nonlinear flow on standard image-density benchmarks.
4. Compare against Adam/Adamax, projected SGD, and relevant approximate
   natural-gradient baselines with tuned compute budgets.
5. Separate mathematical equivalence, implementation convenience, and
   empirical performance claims.

## Primary sources

- Hoogeboom, van den Berg, and Welling (2019),
  [*Emerging Convolutions for Generative Normalizing
  Flows*](https://proceedings.mlr.press/v97/hoogeboom19a.html).
- Gresele, Fissore, Javaloy, Schölkopf, and Hyvärinen (2020),
  [*Relative gradient optimization of the Jacobian term in unsupervised deep
  learning*](https://proceedings.neurips.cc/paper_files/paper/2020/hash/c10f48884c9c7fdbd9a7959c59eebea8-Abstract.html)
  and its
  [supplement](https://proceedings.neurips.cc/paper/2020/file/c10f48884c9c7fdbd9a7959c59eebea8-Supplemental.pdf).
- Amari, Douglas, Cichocki, and Yang (1997),
  [*Multichannel Blind Deconvolution and Equalization Using the Natural
  Gradient*](https://doi.org/10.1109/SPAWC.1997.630083).
- Bronstein, Bronstein, Zibulevsky, and Zeevi (2004),
  [*Fast Relative Newton Algorithm for Blind Deconvolution of
  Images*](https://vista.cs.technion.ac.il/wp-content/uploads/2018/10/BroBroZibZeeICIP04-1.pdf).
- Bronstein, Bronstein, and Zibulevsky (2005),
  [*Relative Optimization for Blind
  Deconvolution*](https://doi.org/10.1109/TSP.2005.847822).
- Gunther and Moon (2006),
  [*A Natural Gradient Algorithm for Multichannel Blind Deconvolution:
  Frequency Domain Criteria and Time Domain
  Updates*](https://doi.org/10.1109/DSPWS.2006.265429).
