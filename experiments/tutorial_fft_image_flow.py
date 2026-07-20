#!/usr/bin/env python3
"""A readable multichannel 2D scale-up of the main experiment.

This file is intentionally written as executable research documentation.  The
central objects have the same names as the mathematics in the report, and the
comments explain *why* each operation is present.

Prior-art boundary
------------------
The periodic convolutional layer, Fourier block decomposition, exact
log-determinant, and blockwise inverse follow Hoogeboom, van den Berg, and
Welling (2019), "Emerging Convolutions for Generative Normalizing Flows."
Natural/relative-gradient learning of convolutive demixing filters also has
older signal-processing precedents.  This file is a transparent specialization
and verification in normalizing-flow notation; it does not claim a new layer
or the first convolutional natural-gradient algorithm.  See ``PRIOR_ART.md``.

Model
-----
We fit a linear normalizing flow on image-shaped tensors:

    z = A_K x,            z ~ Normal(0, I),

where ``A_K`` is circular convolution by a real multichannel kernel ``K``.
For an image with ``H x W`` positions and ``C`` channels, the corresponding
dense Jacobian would have shape ``(C H W) x (C H W)``.  We never construct it.
The 2D discrete Fourier transform block-diagonalizes it into ``H W`` matrices:

    U A_K U* = direct_sum_omega K_hat(omega),

with one ``C x C`` matrix per frequency.  This gives exact convolution,
log-determinants, inverses, and condition numbers using batched small-matrix
operations.

Optimizers
----------
The ordinary direction is the Euclidean gradient projected onto the tied
convolutional parameters.  The relative direction is computed directly in the
frequency blocks:

    B_hat(omega) = E[y_hat y_hat*] - I
    Delta K_hat(omega) = B_hat(omega) K_hat(omega).

The ``-I`` is exactly the contribution of ``-log|det A_K|``.  Both directions
use the same Armijo backtracking line search, so the comparison does not depend
on a hand-tuned learning-rate schedule.

The default experiment fits a 1,024-dimensional flow (4 x 16 x 16), compared
with 24 dimensions in the dependency-free benchmark.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import torch
from torch import Tensor


OptimizerName = Literal["ordinary", "relative"]


@dataclass(frozen=True)
class ExperimentConfig:
    """All choices that define one reproducible scale-up run."""

    channels: int = 4
    image_height: int = 16
    image_width: int = 16
    training_samples: int = 512
    test_samples: int = 512
    seeds: int = 3
    maximum_steps: int = 200
    spatial_shift_strength: float = 0.85
    cross_channel_strength: float = 0.04
    dtype: torch.dtype = torch.float64
    device: str = "cpu"

    @property
    def spatial_positions(self) -> int:
        return self.image_height * self.image_width

    @property
    def data_dimension(self) -> int:
        return self.channels * self.spatial_positions


@dataclass
class TrainingResult:
    """Optimization trace plus the final convolution kernel."""

    optimizer: OptimizerName
    learned_kernel: Tensor
    loss_trajectory: list[float]
    accepted_step_sizes: list[float]
    line_search_backtracks: int
    wall_time_seconds: float

    @property
    def iterations(self) -> int:
        return len(self.loss_trajectory) - 1


def identity_convolution_kernel(config: ExperimentConfig) -> Tensor:
    """Return the circular convolution kernel for the identity map."""

    kernel = torch.zeros(
        (
            config.channels,
            config.channels,
            config.image_height,
            config.image_width,
        ),
        dtype=config.dtype,
        device=config.device,
    )
    channel_indices = torch.arange(config.channels)
    kernel[channel_indices, channel_indices, 0, 0] = 1.0
    return kernel


def make_true_whitening_kernel(config: ExperimentConfig) -> Tensor:
    """Construct a real, invertible, moderately ill-conditioned image filter.

    The zero-offset coefficient mixes channels through a symmetric matrix.
    A strong one-pixel horizontal shift is then subtracted on every channel.
    At horizontal frequency zero, these terms nearly cancel; at frequency pi,
    they reinforce.  This creates a controlled condition number without ever
    making a frequency block singular.
    """

    kernel = torch.zeros(
        (
            config.channels,
            config.channels,
            config.image_height,
            config.image_width,
        ),
        dtype=config.dtype,
        device=config.device,
    )

    channel_mixer = torch.full(
        (config.channels, config.channels),
        config.cross_channel_strength,
        dtype=config.dtype,
        device=config.device,
    )
    channel_mixer.fill_diagonal_(1.0)
    kernel[:, :, 0, 0] = channel_mixer

    channel_indices = torch.arange(config.channels)
    kernel[
        channel_indices,
        channel_indices,
        0,
        1,
    ] = -config.spatial_shift_strength
    return kernel


def kernel_to_frequency_blocks(kernel: Tensor) -> Tensor:
    """Map ``[out, in, row, col]`` kernels to ``[row, col, out, in]`` blocks.

    ``norm="backward"`` is deliberate.  With this convention the FFT of the
    kernel contains the actual eigenvalues of the circular convolution matrix,
    while image FFTs use the unitary ``norm="ortho"`` convention below.
    """

    channel_first_blocks = torch.fft.fft2(kernel, dim=(-2, -1), norm="backward")
    return channel_first_blocks.permute(2, 3, 0, 1)


def frequency_blocks_to_kernel(frequency_blocks: Tensor) -> Tensor:
    """Return the real spatial kernel represented by conjugate-symmetric blocks."""

    channel_first_blocks = frequency_blocks.permute(2, 3, 0, 1)
    complex_kernel = torch.fft.ifft2(
        channel_first_blocks, dim=(-2, -1), norm="backward"
    )
    # Real input kernels and real image batches preserve conjugate symmetry.
    # The imaginary part is therefore numerical roundoff, not a free parameter.
    return complex_kernel.real


def apply_circular_convolution(images: Tensor, kernel: Tensor) -> Tensor:
    """Apply a full-support multichannel circular convolution with FFTs."""

    image_spectra = torch.fft.fft2(images, dim=(-2, -1), norm="ortho")
    frequency_blocks = kernel_to_frequency_blocks(kernel)
    whitened_spectra = torch.einsum("hwoi,bihw->bohw", frequency_blocks, image_spectra)
    return torch.fft.ifft2(whitened_spectra, dim=(-2, -1), norm="ortho").real


def invert_circular_convolution(whitened_images: Tensor, kernel: Tensor) -> Tensor:
    """Apply the exact inverse by solving one channel system per frequency."""

    whitened_spectra = torch.fft.fft2(whitened_images, dim=(-2, -1), norm="ortho")
    frequency_blocks = kernel_to_frequency_blocks(kernel)

    # torch.linalg.solve expects the channel equations in the final two axes.
    # The right-hand side has one column for every image in the batch.
    right_hand_sides = whitened_spectra.permute(2, 3, 1, 0)
    image_spectra = torch.linalg.solve(frequency_blocks, right_hand_sides).permute(
        3, 2, 0, 1
    )
    return torch.fft.ifft2(image_spectra, dim=(-2, -1), norm="ortho").real


def convolution_logabsdet(kernel: Tensor) -> Tensor:
    """Compute the exact dense log-determinant without a dense Jacobian."""

    frequency_blocks = kernel_to_frequency_blocks(kernel)
    _, block_logabsdet = torch.linalg.slogdet(frequency_blocks)
    return block_logabsdet.sum()


def negative_log_likelihood(images: Tensor, kernel: Tensor) -> Tensor:
    """Mean Gaussian flow NLL per image.

    Optimization uses the unnormalized objective because this is the objective
    whose matrix gradient appears in the relative-gradient derivation.
    Per-component values are produced only when reporting results.
    """

    whitened_images = apply_circular_convolution(images, kernel)
    batch_mean_energy = (
        0.5 * whitened_images.square().flatten(start_dim=1).sum(dim=1).mean()
    )
    logabsdet = convolution_logabsdet(kernel)
    data_dimension = images[0].numel()
    gaussian_constant = 0.5 * data_dimension * math.log(2.0 * math.pi)
    return batch_mean_energy - logabsdet + gaussian_constant


def generate_image_dataset(
    true_whitening_kernel: Tensor,
    sample_count: int,
    random_seed: int,
) -> Tensor:
    """Sample x = A_K^{-1} z from the model defined by ``true_whitening_kernel``."""

    generator = torch.Generator(device=true_whitening_kernel.device).manual_seed(
        random_seed
    )
    channels, _, height, width = true_whitening_kernel.shape
    white_noise = torch.randn(
        (sample_count, channels, height, width),
        generator=generator,
        dtype=true_whitening_kernel.dtype,
        device=true_whitening_kernel.device,
    )
    return invert_circular_convolution(white_noise, true_whitening_kernel)


def ordinary_projected_direction(
    images: Tensor, kernel: Tensor
) -> tuple[Tensor, Tensor]:
    """Return the tied-weight Euclidean direction and the exact kernel gradient.

    Autodiff returns one derivative for each shared kernel coefficient.  That
    derivative sums the corresponding dense-Jacobian entries over all spatial
    translations.  Dividing by ``H W`` converts the sum into the orthogonal
    projection of the dense gradient onto the convolutional matrix algebra.
    """

    differentiable_kernel = kernel.detach().clone().requires_grad_(True)
    loss = negative_log_likelihood(images, differentiable_kernel)
    loss.backward()
    kernel_gradient = differentiable_kernel.grad.detach()
    spatial_positions = kernel.shape[-2] * kernel.shape[-1]
    projected_direction = kernel_gradient / spatial_positions
    return projected_direction, kernel_gradient


def relative_direction(images: Tensor, kernel: Tensor) -> Tensor:
    """Compute the chosen relative-metric direction in Fourier blocks.

    This is the periodic-flow specialization tested in this repository, not a
    claim of historical priority over convolutive-ICA natural gradients.
    """

    image_spectra = torch.fft.fft2(images, dim=(-2, -1), norm="ortho")
    frequency_blocks = kernel_to_frequency_blocks(kernel)
    whitened_spectra = torch.einsum("hwoi,bihw->bohw", frequency_blocks, image_spectra)

    # For every frequency, estimate E[y_hat y_hat*] across the image batch.
    whitened_covariances = (
        torch.einsum(
            "bohw,bphw->hwop",
            whitened_spectra,
            whitened_spectra.conj(),
        )
        / images.shape[0]
    )
    identity = torch.eye(
        kernel.shape[0],
        dtype=whitened_covariances.dtype,
        device=kernel.device,
    )

    # The data term contributes E[y_hat y_hat*]; the relative gradient of
    # -log|det A_K| contributes exactly -I.
    lie_algebra_gradient = whitened_covariances - identity
    relative_frequency_direction = torch.einsum(
        "hwop,hwpi->hwoi", lie_algebra_gradient, frequency_blocks
    )
    return frequency_blocks_to_kernel(relative_frequency_direction)


def exact_kernel_gradient(images: Tensor, kernel: Tensor) -> Tensor:
    """Differentiate the NLL once; used for Armijo directional derivatives."""

    differentiable_kernel = kernel.detach().clone().requires_grad_(True)
    loss = negative_log_likelihood(images, differentiable_kernel)
    loss.backward()
    return differentiable_kernel.grad.detach()


def train_flow(
    training_images: Tensor,
    initial_kernel: Tensor,
    optimizer: OptimizerName,
    maximum_steps: int,
    convergence_tolerance: float = 1e-11,
) -> TrainingResult:
    """Fit one flow with a common, parameter-free backtracking line search."""

    kernel = initial_kernel.detach().clone()
    initial_loss = float(negative_log_likelihood(training_images, kernel))
    loss_trajectory = [initial_loss]
    accepted_step_sizes: list[float] = []
    line_search_backtracks = 0
    next_step_size = 1.0
    start_time = time.perf_counter()

    for _ in range(maximum_steps):
        if optimizer == "ordinary":
            direction, kernel_gradient = ordinary_projected_direction(
                training_images, kernel
            )
        else:
            direction = relative_direction(training_images, kernel)
            kernel_gradient = exact_kernel_gradient(training_images, kernel)

        # A positive inner product means that ``-direction`` is locally downhill.
        directional_derivative = float((kernel_gradient * direction).sum())
        if directional_derivative <= 1e-16:
            break

        current_loss = loss_trajectory[-1]
        step_size = min(1.0, next_step_size)
        accepted = False
        for _ in range(35):
            candidate_kernel = kernel - step_size * direction
            candidate_loss = float(
                negative_log_likelihood(training_images, candidate_kernel)
            )
            sufficient_decrease = (
                current_loss - 1e-4 * step_size * directional_derivative
            )
            if math.isfinite(candidate_loss) and candidate_loss <= sufficient_decrease:
                accepted = True
                break
            step_size *= 0.5
            line_search_backtracks += 1

        if not accepted:
            break

        kernel = candidate_kernel.detach()
        loss_trajectory.append(candidate_loss)
        accepted_step_sizes.append(step_size)
        next_step_size = min(1.0, 1.5 * step_size)

        if abs(current_loss - candidate_loss) < convergence_tolerance:
            break

    return TrainingResult(
        optimizer=optimizer,
        learned_kernel=kernel,
        loss_trajectory=loss_trajectory,
        accepted_step_sizes=accepted_step_sizes,
        line_search_backtracks=line_search_backtracks,
        wall_time_seconds=time.perf_counter() - start_time,
    )


def convolution_condition_number(kernel: Tensor) -> float:
    """Largest block singular value divided by the smallest."""

    singular_values = torch.linalg.svdvals(kernel_to_frequency_blocks(kernel))
    return float(singular_values.max() / singular_values.min())


def frequency_precision_error(learned_kernel: Tensor, true_kernel: Tensor) -> float:
    """Compare K_hat* K_hat, which identifies the fitted Gaussian density."""

    learned_blocks = kernel_to_frequency_blocks(learned_kernel)
    true_blocks = kernel_to_frequency_blocks(true_kernel)
    learned_precision = learned_blocks.mH @ learned_blocks
    true_precision = true_blocks.mH @ true_blocks
    return float(
        torch.linalg.vector_norm(learned_precision - true_precision)
        / torch.linalg.vector_norm(true_precision)
    )


def inverse_round_trip_error(images: Tensor, kernel: Tensor) -> float:
    """Relative error of A_K^{-1}(A_K x) on a held-out batch."""

    reconstructed_images = invert_circular_convolution(
        apply_circular_convolution(images, kernel), kernel
    )
    return float(
        torch.linalg.vector_norm(reconstructed_images - images)
        / torch.linalg.vector_norm(images)
    )


def steps_to_shared_target(
    loss_trajectory: list[float],
    initial_loss: float,
    reference_final_loss: float,
    fraction: float = 0.99,
) -> int | None:
    """Steps needed to realize a fraction of the best observed improvement."""

    target_loss = initial_loss - fraction * (initial_loss - reference_final_loss)
    for step, loss in enumerate(loss_trajectory):
        if loss <= target_loss:
            return step
    return None


def evaluate_seed(
    config: ExperimentConfig, random_seed: int
) -> list[dict[str, object]]:
    """Generate one train/test split and evaluate both optimization geometries."""

    true_kernel = make_true_whitening_kernel(config)
    training_images = generate_image_dataset(
        true_kernel,
        sample_count=config.training_samples,
        random_seed=10_000 + random_seed,
    )
    test_images = generate_image_dataset(
        true_kernel,
        sample_count=config.test_samples,
        random_seed=20_000 + random_seed,
    )
    initial_kernel = identity_convolution_kernel(config)

    # Warm up the FFT and linear-algebra kernels before measuring wall time.
    _ = negative_log_likelihood(training_images[:8], initial_kernel)

    ordinary_result = train_flow(
        training_images,
        initial_kernel,
        optimizer="ordinary",
        maximum_steps=config.maximum_steps,
    )
    relative_result = train_flow(
        training_images,
        initial_kernel,
        optimizer="relative",
        maximum_steps=config.maximum_steps,
    )
    training_results = [ordinary_result, relative_result]

    best_final_loss = min(result.loss_trajectory[-1] for result in training_results)
    initial_loss = ordinary_result.loss_trajectory[0]
    rows: list[dict[str, object]] = []
    for result in training_results:
        held_out_subset = test_images[: min(64, len(test_images))]
        rows.append(
            {
                "seed": random_seed,
                "optimizer": result.optimizer,
                "data_dimension": config.data_dimension,
                "channels": config.channels,
                "image_height": config.image_height,
                "image_width": config.image_width,
                "training_samples": config.training_samples,
                "iterations": result.iterations,
                "steps_to_99_percent_of_shared_improvement": (
                    steps_to_shared_target(
                        result.loss_trajectory,
                        initial_loss,
                        best_final_loss,
                    )
                ),
                "train_nll_per_dimension": (
                    result.loss_trajectory[-1] / config.data_dimension
                ),
                "test_nll_per_dimension": float(
                    negative_log_likelihood(test_images, result.learned_kernel)
                )
                / config.data_dimension,
                "true_kernel_test_nll_per_dimension": float(
                    negative_log_likelihood(test_images, true_kernel)
                )
                / config.data_dimension,
                "condition_number": convolution_condition_number(result.learned_kernel),
                "true_condition_number": convolution_condition_number(true_kernel),
                "frequency_precision_relative_error": (
                    frequency_precision_error(result.learned_kernel, true_kernel)
                ),
                "inverse_round_trip_relative_error": (
                    inverse_round_trip_error(held_out_subset, result.learned_kernel)
                ),
                "wall_time_seconds": result.wall_time_seconds,
                "line_search_backtracks": result.line_search_backtracks,
                "median_accepted_step_size": (
                    statistics.median(result.accepted_step_sizes)
                    if result.accepted_step_sizes
                    else 0.0
                ),
                "loss_trajectory_per_dimension": [
                    loss / config.data_dimension for loss in result.loss_trajectory
                ],
            }
        )
    return rows


def summarize_runs(runs: list[dict[str, object]]) -> list[dict[str, object]]:
    """Aggregate scalar results without hiding the individual trajectories."""

    summaries: list[dict[str, object]] = []
    scalar_fields = (
        "iterations",
        "steps_to_99_percent_of_shared_improvement",
        "test_nll_per_dimension",
        "true_kernel_test_nll_per_dimension",
        "condition_number",
        "true_condition_number",
        "frequency_precision_relative_error",
        "inverse_round_trip_relative_error",
        "wall_time_seconds",
        "line_search_backtracks",
    )
    for optimizer in ("ordinary", "relative"):
        group = [run for run in runs if run["optimizer"] == optimizer]
        summary: dict[str, object] = {
            "optimizer": optimizer,
            "runs": len(group),
        }
        for field in scalar_fields:
            values = [float(run[field]) for run in group if run[field] is not None]
            summary[f"{field}_median"] = statistics.median(values) if values else None
            summary[f"{field}_min"] = min(values) if values else None
            summary[f"{field}_max"] = max(values) if values else None
        summaries.append(summary)
    return summaries


def serializable_config(config: ExperimentConfig) -> dict[str, object]:
    """Convert torch-specific fields to stable JSON values."""

    result = asdict(config)
    result["dtype"] = str(config.dtype)
    result["data_dimension"] = config.data_dimension
    return result


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    """Write only scalar columns; full trajectories remain in JSON."""

    scalar_rows = [
        {
            key: value
            for key, value in row.items()
            if not isinstance(value, (list, dict))
        }
        for row in rows
    ]
    fieldnames = sorted({key for row in scalar_rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(scalar_rows)


def print_summary(summary: list[dict[str, object]]) -> None:
    """Print the few numbers needed to audit a run interactively."""

    print(
        f"{'optimizer':>10s} {'iterations':>11s} {'steps@99%':>10s} "
        f"{'test NLL/dim':>13s} {'precision err':>14s} "
        f"{'inverse err':>12s} {'seconds':>9s}"
    )
    for row in summary:
        steps_value = row["steps_to_99_percent_of_shared_improvement_median"]
        steps_text = (
            f"{float(steps_value):10.1f}"
            if steps_value is not None
            else f"{'not reached':>10s}"
        )
        print(
            f"{str(row['optimizer']):>10s} "
            f"{float(row['iterations_median']):11.1f} "
            f"{steps_text} "
            f"{float(row['test_nll_per_dimension_median']):13.6f} "
            f"{float(row['frequency_precision_relative_error_median']):14.4g} "
            f"{float(row['inverse_round_trip_relative_error_median']):12.3g} "
            f"{float(row['wall_time_seconds_median']):9.3f}"
        )


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Multichannel FFT normalizing-flow scale-up"
    )
    parser.add_argument("--channels", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=16)
    parser.add_argument("--training-samples", type=int, default=512)
    parser.add_argument("--test-samples", type=int, default=512)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/fft_image_flow.json"),
    )
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)

    config = ExperimentConfig(
        channels=arguments.channels,
        image_height=arguments.image_size,
        image_width=arguments.image_size,
        training_samples=arguments.training_samples,
        test_samples=arguments.test_samples,
        seeds=arguments.seeds,
        maximum_steps=arguments.steps,
    )
    runs = [run for seed in range(config.seeds) for run in evaluate_seed(config, seed)]
    summary = summarize_runs(runs)
    payload = {
        "metadata": {
            "experiment": "multichannel_2d_fft_linear_flow",
            "torch_version": torch.__version__,
            "config": serializable_config(config),
        },
        "runs": runs,
        "summary": summary,
    }

    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    write_csv(arguments.output.with_suffix(".csv"), runs)
    write_csv(
        arguments.output.with_name(arguments.output.stem + "_summary.csv"),
        summary,
    )
    print_summary(summary)
    print(f"\nWrote {arguments.output}")


if __name__ == "__main__":
    main()
