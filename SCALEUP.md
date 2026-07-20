# Guided walk-through: the multichannel 2D experiment

The main scale-up lives in
[`experiments/tutorial_fft_image_flow.py`](experiments/tutorial_fft_image_flow.py).
The source is deliberately commented as executable research documentation.
This note provides the shortest path through it.

Historical scope: the periodic FFT layer, log-determinant, and inverse follow
Hoogeboom et al. (2019). Frequency-domain natural-gradient learning for
convolutional demixing filters is older still. This experiment asks a narrower
implementation question: does the relative-gradient specialization agree with
the dense restricted formula, and how does it behave against a projected
Euclidean direction under the same line search? See
[PRIOR_ART.md](PRIOR_ART.md).

## 1. The object being optimized

`ExperimentConfig` records every reproducibility choice. The default tensor has
shape `batch x 4 x 16 x 16`, so one observation has 1,024 scalar components.

`make_true_whitening_kernel` creates a real multichannel convolution:

- a symmetric `4 x 4` channel mixer at spatial offset `(0, 0)`;
- a strong negative same-channel coefficient at offset `(0, 1)`.

Those coefficients almost cancel at one horizontal frequency and reinforce at
the opposite frequency. The resulting condition number is 17.909 without any
singular frequency block.

## 2. Why no dense Jacobian appears

`kernel_to_frequency_blocks` applies a 2D FFT to every input/output channel
kernel and rearranges the result as

```text
[height, width, output_channel, input_channel].
```

The dense `1024 x 1024` convolution matrix is unitarily equivalent to the direct
sum of these 256 small `4 x 4` matrices. Therefore:

- `apply_circular_convolution` multiplies each image spectrum by its block;
- `invert_circular_convolution` solves 256 batched `4 x 4` systems;
- `convolution_logabsdet` sums 256 small log-determinants;
- `convolution_condition_number` takes the global maximum and minimum block
  singular values.

The unit test `test_logdet_matches_explicit_dense_jacobian` constructs a tiny
dense Jacobian independently and checks the factorization.

## 3. The common likelihood

Both optimizers minimize exactly

```text
0.5 E[||A_K x||^2] - log|det A_K| + constant.
```

`negative_log_likelihood` returns the total NLL per image for optimization.
Only the result table divides by 1,024 for readable cross-size reporting. This
distinction matters: silently scaling the relative direction by the data
dimension would change the effective line-search ceiling.

## 4. Ordinary projected direction

`ordinary_projected_direction` lets PyTorch differentiate the spatial kernel.
A shared kernel coefficient appears once for every spatial translation in the
dense matrix, so autodiff returns their sum. Dividing by `H W` converts that sum
to the orthogonal projection of the dense Euclidean gradient onto the
convolutional matrix algebra.

## 5. Relative direction

`relative_direction` first computes whitened spectra `y_hat`. For each
frequency:

```text
B_hat = mean(y_hat y_hat*) - I
Delta K_hat = B_hat K_hat.
```

The empirical covariance is the data contribution to `G A^T`; the identity is
the exact relative gradient of the negative log-determinant.

The final inverse FFT returns a real spatial-kernel update. The test
`test_frequency_relative_direction_matches_dense_formula` independently forms
the dense gradient, translation-averages `G A^T`, multiplies by `A`, and checks
agreement to numerical precision.

## 6. Fair step selection

`train_flow` uses the same Armijo backtracking rule for both directions. There
is no optimizer-specific learning-rate schedule. The directional derivative is
computed with the exact autodiff kernel gradient, so every accepted step has a
verified first-order decrease.

This isolates the two directions inside this experiment. It is not a
performance comparison against the Adamax optimizer or nonlinear architecture
used by Hoogeboom et al.

## 7. What is measured

`evaluate_seed` records:

- total iterations and steps to a shared 99% objective target;
- train and held-out NLL per scalar component;
- frequency-domain precision-matrix error;
- learned and true condition numbers;
- convolution/inverse round-trip error;
- line-search backtracks, step sizes, wall time, and full loss trajectories.

The committed JSON retains every trajectory; CSV files contain flat scalar
tables.

## 8. Reproduce

```bash
uv venv --python 3.11
uv pip install --python .venv/bin/python -r requirements-scaleup.txt
make scaleup
```

The run is CPU-only and downloads no dataset.
