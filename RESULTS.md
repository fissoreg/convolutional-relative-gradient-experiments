# Empirical results

These results concern a controlled optimizer comparison. The periodic
convolution, FFT log-determinant, and inverse reproduce Hoogeboom et al.
(2019), and convolutional natural/relative optimization has older
signal-processing precedents. See [PRIOR_ART.md](PRIOR_ART.md) for the
component-by-component audit.

## Main finding

Relative/natural optimization changes convergence, not the optimum. Whenever
ordinary and relative methods converge in the same model family, their
population NLLs agree within the numerical tolerance of the experiment. The
relative method usually requires far fewer iterations.

## Conditioning sweep

Five-seed medians for matched circular data:

| True condition number | Method | Iterations | Steps to 99% | Wall time (s) | Population excess NLL |
|---:|---|---:|---:|---:|---:|
| 1.5 | Ordinary | 13 | 2 | 0.063 | 0.00231 |
| 1.5 | Relative | 6 | 3 | 0.053 | 0.00231 |
| 3 | Ordinary | 44 | 5 | 0.212 | 0.00231 |
| 3 | Relative | 8 | 3 | 0.077 | 0.00231 |
| 7 | Ordinary | 222 | 21 | 1.084 | 0.00231 |
| 7 | Relative | 13 | 8 | 0.123 | 0.00231 |
| 19 | Ordinary | 400 (cap) | 74 | 1.958 | 0.00770 |
| 19 | Relative | 15 | 8 | 0.145 | 0.00231 |

At condition number 19 the ordinary method has not reached the same population
optimum by the iteration ceiling. This is why its excess NLL is larger.

## Boundary test

The non-periodic data-generating transform is a causal zero-padded convolution.
Circular models necessarily impose a periodic covariance and therefore cannot
represent the leading-edge variance transient.

| Model family | Method | Population excess NLL | Leading-edge variance MAE |
|---|---|---:|---:|
| Full circular | Ordinary | 0.1452 | 0.04283 |
| Full circular | Relative | 0.1452 | 0.04283 |
| Compact circular | Ordinary | 0.1422 | 0.04283 |
| Compact circular | Relative metric | 0.1422 | 0.04283 |
| Causal Toeplitz | Ordinary | 0.00570 | 0.00422 |
| Causal Toeplitz | Relative | 0.00570 | 0.00422 |

Changing the optimizer cannot repair a misspecified boundary condition. Changing
the model family can.

## Compact-support test

Compact kernels are not closed under multiplication, so they do not form the
same convolutional Lie group as full-support circular kernels. The experiment
therefore uses the relative metric restricted to the three supported
coefficients.

For supported basis matrices `E_s`, the metric and coordinate gradient are

```text
M_st = <E_s A^-1, E_t A^-1>_F
q_s  = <dL/dA, E_s>_F.
```

Solving `M d = q` gives the compact relative/natural direction. It remains a
descent direction and preserves support exactly.

## Verification

The unit tests check:

- inverse residuals;
- a known analytical condition-number formula;
- idempotence of the circular projection;
- dense likelihood gradients against centered finite differences;
- descent of full-group and compact-support relative directions.

Run:

```bash
make test
```

## Multichannel 2D FFT scale-up

The follow-up replaces the 24-dimensional matrices with a real, four-channel
`16 x 16` circular convolution. The implied dense Jacobian is `1024 x 1024`,
but the implementation stores only 256 complex `4 x 4` frequency blocks.

This is a scale-up of the repository's controlled linear-Gaussian optimizer
test, not beyond the nonlinear real-image experiments in Hoogeboom et al. and
not a comparison with their Adamax training setup.

The true convolution has condition number `17.909`. Three fixed seeds use 512
training and 512 test images each.

| Optimizer | Iterations | Shared 99% target | Test NLL / dim | Frequency precision error | Inverse error | Wall time (s) |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary projected | 200 (cap) | 67 | 1.432003 | 0.14623 | 3.23e-16 | 13.475 |
| Relative | 16 | 8 | 1.430360 | 0.09002 | 3.48e-16 | 1.364 |

The ordinary method reaches the shared 99% objective threshold, but does not
meet the convergence tolerance before the 200-step ceiling. The relative method
converges in 16 iterations. Both retain machine-precision inverse round trips.

Five scale-up tests independently verify:

- spatial-kernel to frequency-block round trips;
- convolution followed by exact blockwise inversion;
- the Fourier log-determinant against an explicit dense Jacobian;
- first-order descent of the relative direction;
- the complete Fourier direction against the dense `P(G A^T) A` formula.

Run with:

```bash
make scaleup
```
