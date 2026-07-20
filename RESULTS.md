# Empirical results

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
