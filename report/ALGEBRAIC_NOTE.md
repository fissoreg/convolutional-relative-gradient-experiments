# A convolutional relative-gradient specialization

## Executive result

There is an exact extension for **full-support circular convolutions** with the
same number of input and output channels. The correct object is not merely the
large square matrix obtained by flattening the image. It is the Lie group of
invertible block-circulant matrices, and the relative gradient must be
restricted to that group.

If \(A\) is the matrix of a circular convolution and \(G=\nabla_A L\) is the
ordinary dense-matrix gradient, the convolution-preserving relative gradient
is

\[
R_{\mathrm{conv}}
  =P_{\mathrm{conv}}(GA^\top)A
  =P_{\mathrm{conv}}(GA^\top A),
\]

where \(P_{\mathrm{conv}}\) is the Frobenius projection onto block-circulant
matrices. This is exact, not an approximation. In the Fourier domain it
decomposes over spatial frequencies, and for a per-example linear-layer
gradient it can be computed using channel-sized vector and matrix operations.
No image-sized Jacobian, determinant, or inverse is needed for the gradient.

The important limitation is that small finite-support kernels are not a group:
multiplication and inversion generally spread their support. An exact
relative-gradient step can therefore stay convolutional while leaving the
chosen \(k\times k\) kernel family. Compact kernels require a constrained or
projected variant.

## Setup

Let \(A_K\) denote circular convolution by a real, multi-channel kernel \(K\)
on the discrete torus \(\mathbb Z_H\times\mathbb Z_W\), with \(C\) input and
\(C\) output channels. After flattening, \(A_K\) is a square
\((HWC)\times(HWC)\) block-circulant matrix.

The spatial DFT simultaneously block-diagonalizes every such matrix:

\[
U A_K U^*
  =\bigoplus_{\omega}\widehat K_\omega,
\]

where each \(\widehat K_\omega\) is only \(C\times C\). Consequently,

\[
\log|\det A_K|
  =\sum_{\omega}\log|\det\widehat K_\omega|,
\]

and \(A_K\) is invertible exactly when every frequency block is nonsingular.
This Fourier factorization is established prior art for periodic invertible
convolutions; the proposed extension here concerns the relative-gradient
geometry.

## Why projection gives the exact restricted relative gradient

Let \(\mathcal C\) be the linear algebra of block-circulant matrices and let
\(\mathcal G=\mathcal C\cap GL(HWC)\). The group action of spatial
translations characterizes \(\mathcal C\), and the orthogonal projection is
the Reynolds average

\[
P_{\mathrm{conv}}(M)
  =\frac1{HW}\sum_g T_g M T_g^{-1}.
\]

Every \(A\in\mathcal C\) commutes with every translation. Therefore

\[
P_{\mathrm{conv}}(MA)
  =P_{\mathrm{conv}}(M)A.
\]

The dense relative-gradient direction from the original paper is
\(GA^\top A\). Restricting the Lie-algebra direction \(GA^\top\) to
\(\mathcal C\), then mapping it back to the tangent space at \(A\), gives

\[
P_{\mathrm{conv}}(GA^\top)A
  =P_{\mathrm{conv}}(GA^\top A).
\]

Thus “project the dense relative gradient onto convolutions” is not a
heuristic for the full circular family; it is the relative gradient of the
restricted group.

## Computable form

For a linear module \(y=Ax\) and back-propagated derivative
\(\delta=\partial L/\partial y\), the ordinary contribution is
\(G=\delta x^\top\). Hence

\[
GA^\top=\delta y^\top.
\]

Projecting an outer product onto the block-circulant algebra is a spatial
cross-correlation. At frequency \(\omega\), for one example,

\[
\widehat B_\omega
  =\frac1{HW}\widehat\delta_\omega\widehat y_\omega^*,
\qquad
\Delta\widehat K_\omega
  =\widehat B_\omega\widehat K_\omega.
\]

Batch contributions are summed or averaged. The multiplication can retain the
rank-one order

\[
(\widehat\delta_\omega\widehat y_\omega^*)\widehat K_\omega
  =\widehat\delta_\omega
     (\widehat y_\omega^*\widehat K_\omega),
\]

so the cost is \(O(BHWC^2)\), plus FFTs, rather than \(O(HWC^3)\) or any
operation on an \((HWC)\times(HWC)\) matrix.

For a negative log-determinant term,

\[
G_{\log\det}=-A^{-\top}
\quad\Longrightarrow\quad
G_{\log\det}A^\top A=-A.
\]

It is already convolutional and requires neither an inverse nor a projection.
Signs reverse if the objective is written as maximization. Elementwise
invertible nonlinearities can be treated as in the original paper.

For real tensors, conjugate symmetry across Fourier frequencies is preserved
by these formulas, so the inverse DFT yields a real update up to numerical
roundoff.

## Numerical evidence

All experiments are dependency-free and reproducible with:

```sh
python3 research/convolution_relative_gradient/experiment.py
```

Key results:

| Check | Result |
|---|---:|
| 20 random circular determinant factorizations, maximum relative error | \(2.33\times10^{-15}\) |
| Dense-vs-Fourier log-determinant derivative error | \(8.33\times10^{-17}\) |
| Dense-vs-centered-finite-difference derivative error | \(3.66\times10^{-10}\) |
| Negative-logdet relative update vs. \(-A\) | \(3.16\times10^{-16}\) |
| Projected dense update vs. direct frequency formula | \(7.79\times10^{-15}\) |
| Single-sample dense relative update outside circulant family | \(97.5\%\) relative distance |
| After averaging all translations | \(3.52\times10^{-16}\) relative distance |
| Project one sample vs. average all translated samples | \(3.98\times10^{-16}\) |
| Two-channel version: one-sample distance from block-circulant family | \(91.8\%\) |
| Two-channel version after translation averaging | \(2.07\times10^{-16}\) |
| Stationary population update energy outside the original four-tap support | \(10.0\%\) |

The apparent conflict between the 97.5% single-sample failure and the exact
extension is instructive: an unconstrained dense update is usually not
convolutional. Weight sharing performs the group projection. Numerically, that
projection is exactly equivalent to averaging the update over every translated
copy of the sample.

## Boundary-condition experiment

The FFT determinant is exact only for periodic boundaries. For 120 random
\(3\times3\) kernels on \(5\times5\) inputs, comparing the zero-padded
log-determinant with the circular FFT expression gave:

| Off-center coefficient scale | Median absolute error | Maximum absolute error |
|---:|---:|---:|
| 0.10 | 0.032 | 0.124 |
| 0.25 | 0.254 | 1.846 |
| 0.50 | 1.590 | 9.865 |
| 0.80 | 5.529 | 13.465 |

The mismatch is not a small numerical artifact; it becomes large as spatial
coupling grows.

## Prior-art boundary

Already known:

- periodic convolutions are Fourier block-diagonalizable;
- their determinant and inverse can be handled frequency by frequency;
- zero-padded invertible convolutions can instead be built from structured
  autoregressive or masked factors;
- natural and relative-gradient learning rules for convolutional FIR filters
  have a long history in convolutive ICA and blind deconvolution;
- relative optimization has also been applied to 2-D blind image
  deconvolution;
- frequency-domain criteria pulled back to time-domain filter coefficients
  provide particularly close prior art for compact-support metrics.

What this note contributes as a reproducible synthesis:

- it identifies the exact restricted matrix formula for the periodic
  normalizing-flow layer;
- it checks the projected dense update against its direct frequency
  implementation;
- it makes the compact-support closure issue explicit;
- it provides controlled linear-Gaussian experiments in normalizing-flow
  notation.

This should not be presented as a new determinant trick. The plausible new
piece initially considered was the relative-gradient restriction and its
efficient implementation, but the wider signal-processing literature gives
strong conceptual and algorithmic precedent. A publication-level novelty claim
would require a formal comparison against that literature. See
[`PRIOR_ART.md`](../PRIOR_ART.md).

## Next experimental step

A serious follow-up should implement a small convolutional density model with:

1. circular full-support kernels as the exact baseline;
2. compact-support kernels with projection after every relative step;
3. an invertible zero-padded factorization as a non-periodic baseline;
4. comparisons of likelihood, conditioning, convergence, and boundary
   artifacts against ordinary-gradient training.

The current experiments establish the algebraic identities and expose the
constraints, but do not yet show an empirical modeling advantage.

## References

- Gresele, Fissore, Javaloy, Schölkopf, and Hyvärinen,
  [*Relative gradient optimization of the Jacobian term in unsupervised deep
  learning*](https://arxiv.org/abs/2006.15090), especially Appendix G.
- Hoogeboom, van den Berg, and Welling,
  [*Emerging Convolutions for Generative Normalizing
  Flows*](https://proceedings.mlr.press/v97/hoogeboom19a.html), including its
  periodic-convolution construction.
- Grosse and Martens,
  [*A Kronecker-factored approximate Fisher matrix for convolution
  layers*](https://proceedings.mlr.press/v48/grosse16.html), relevant context
  for convolutional natural-gradient approximations but a different
  construction.
- Amari, Douglas, Cichocki, and Yang,
  [*Multichannel Blind Deconvolution and Equalization Using the Natural
  Gradient*](https://doi.org/10.1109/SPAWC.1997.630083).
- Bronstein, Bronstein, Zibulevsky, and Zeevi,
  [*Fast Relative Newton Algorithm for Blind Deconvolution of
  Images*](https://vista.cs.technion.ac.il/wp-content/uploads/2018/10/BroBroZibZeeICIP04-1.pdf).
- Gunther and Moon,
  [*A Natural Gradient Algorithm for Multichannel Blind Deconvolution:
  Frequency Domain Criteria and Time Domain
  Updates*](https://doi.org/10.1109/DSPWS.2006.265429).
