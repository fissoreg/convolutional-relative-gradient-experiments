#!/usr/bin/env python3
"""Reproducible density-model benchmarks for convolutional relative gradients.

The experiment deliberately depends only on the Python standard library.  It
fits linear Gaussian normalizing flows

    z = A x,    z ~ N(0, I),

so that every likelihood, Jacobian determinant, inverse, and conditioning
measurement is exact.  Two data-generating processes are used:

1. a matched periodic process whose whitening matrix is circular convolution;
2. a non-periodic process whose whitening matrix is a causal, zero-padded
   convolution (a lower-triangular Toeplitz matrix).

The fitted families are full circular convolution, compact circular
convolution, and full causal Toeplitz convolution.  Ordinary projected
gradients are compared with relative/natural gradients.  The compact model
uses the exact relative metric restricted to its supported kernel
coefficients, because compact support is not a Lie algebra.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
import time
from pathlib import Path
from typing import Callable, Iterable


Matrix = list[list[float]]


def zeros(rows: int, cols: int) -> Matrix:
    return [[0.0 for _ in range(cols)] for _ in range(rows)]


def identity(size: int) -> Matrix:
    result = zeros(size, size)
    for i in range(size):
        result[i][i] = 1.0
    return result


def transpose(matrix: Matrix) -> Matrix:
    return [list(column) for column in zip(*matrix)]


def matmul(left: Matrix, right: Matrix) -> Matrix:
    rows, inner, cols = len(left), len(right), len(right[0])
    return [
        [
            sum(left[row][k] * right[k][column] for k in range(inner))
            for column in range(cols)
        ]
        for row in range(rows)
    ]


def matvec(matrix: Matrix, vector: list[float]) -> list[float]:
    return [
        sum(value * vector[column] for column, value in enumerate(row))
        for row in matrix
    ]


def add(left: Matrix, right: Matrix, alpha: float = 1.0) -> Matrix:
    return [
        [
            left[row][column] + alpha * right[row][column]
            for column in range(len(left[0]))
        ]
        for row in range(len(left))
    ]


def scale(matrix: Matrix, factor: float) -> Matrix:
    return [[factor * value for value in row] for row in matrix]


def inner(left: Matrix, right: Matrix) -> float:
    return sum(
        left[row][column] * right[row][column]
        for row in range(len(left))
        for column in range(len(left[0]))
    )


def frobenius_norm(matrix: Matrix) -> float:
    return math.sqrt(inner(matrix, matrix))


def relative_error(left: Matrix, right: Matrix) -> float:
    return frobenius_norm(add(left, right, -1.0)) / max(
        frobenius_norm(right), 1e-15
    )


def inverse(matrix: Matrix, tolerance: float = 1e-13) -> Matrix:
    size = len(matrix)
    work = [
        matrix[row][:] + identity(size)[row]
        for row in range(size)
    ]
    for column in range(size):
        pivot = max(
            range(column, size),
            key=lambda row: abs(work[row][column]),
        )
        if abs(work[pivot][column]) < tolerance:
            raise ValueError("matrix is singular")
        work[column], work[pivot] = work[pivot], work[column]
        pivot_value = work[column][column]
        work[column] = [value / pivot_value for value in work[column]]
        for row in range(size):
            if row == column:
                continue
            factor = work[row][column]
            if factor == 0.0:
                continue
            work[row] = [
                work[row][j] - factor * work[column][j]
                for j in range(2 * size)
            ]
    return [row[size:] for row in work]


def solve(matrix: Matrix, vector: list[float]) -> list[float]:
    return matvec(inverse(matrix), vector)


def logabsdet(matrix: Matrix, tolerance: float = 1e-14) -> float:
    work = [row[:] for row in matrix]
    total = 0.0
    size = len(work)
    for column in range(size):
        pivot = max(
            range(column, size),
            key=lambda row: abs(work[row][column]),
        )
        pivot_value = work[pivot][column]
        if abs(pivot_value) < tolerance:
            return -math.inf
        work[column], work[pivot] = work[pivot], work[column]
        pivot_value = work[column][column]
        total += math.log(abs(pivot_value))
        for row in range(column + 1, size):
            factor = work[row][column] / pivot_value
            for j in range(column + 1, size):
                work[row][j] -= factor * work[column][j]
    return total


def jacobi_eigenvalues(
    symmetric: Matrix, tolerance: float = 1e-12, max_sweeps: int = 80
) -> list[float]:
    """Eigenvalues of a small real symmetric matrix via Jacobi rotations."""

    matrix = [row[:] for row in symmetric]
    size = len(matrix)
    # A sweep consists of O(size^2) rotations.  Counting rotations as sweeps
    # makes the estimate stop much too early once size exceeds roughly 10.
    for _ in range(max_sweeps * size * size):
        p, q = 0, 1
        largest = 0.0
        for row in range(size):
            for column in range(row + 1, size):
                value = abs(matrix[row][column])
                if value > largest:
                    largest = value
                    p, q = row, column
        if largest < tolerance:
            break
        angle = 0.5 * math.atan2(
            2.0 * matrix[p][q], matrix[q][q] - matrix[p][p]
        )
        cosine, sine = math.cos(angle), math.sin(angle)
        app, aqq, apq = matrix[p][p], matrix[q][q], matrix[p][q]
        matrix[p][p] = (
            cosine * cosine * app
            - 2.0 * sine * cosine * apq
            + sine * sine * aqq
        )
        matrix[q][q] = (
            sine * sine * app
            + 2.0 * sine * cosine * apq
            + cosine * cosine * aqq
        )
        matrix[p][q] = matrix[q][p] = 0.0
        for index in range(size):
            if index in (p, q):
                continue
            aip, aiq = matrix[index][p], matrix[index][q]
            matrix[index][p] = matrix[p][index] = (
                cosine * aip - sine * aiq
            )
            matrix[index][q] = matrix[q][index] = (
                sine * aip + cosine * aiq
            )
    return [matrix[index][index] for index in range(size)]


def condition_number(matrix: Matrix) -> float:
    gram = matmul(transpose(matrix), matrix)
    eigenvalues = [max(value, 0.0) for value in jacobi_eigenvalues(gram)]
    largest, smallest = max(eigenvalues), min(eigenvalues)
    if smallest <= 1e-16:
        return math.inf
    return math.sqrt(largest / smallest)


def circular_matrix(kernel: list[float]) -> Matrix:
    size = len(kernel)
    return [
        [kernel[(row - column) % size] for column in range(size)]
        for row in range(size)
    ]


def causal_toeplitz_matrix(kernel: list[float]) -> Matrix:
    size = len(kernel)
    return [
        [
            kernel[row - column] if row >= column else 0.0
            for column in range(size)
        ]
        for row in range(size)
    ]


def circular_projection(matrix: Matrix) -> Matrix:
    size = len(matrix)
    kernel = [
        sum(
            matrix[row][(row - offset) % size]
            for row in range(size)
        )
        / size
        for offset in range(size)
    ]
    return circular_matrix(kernel)


def causal_projection(matrix: Matrix) -> Matrix:
    size = len(matrix)
    kernel = []
    for offset in range(size):
        count = size - offset
        kernel.append(
            sum(
                matrix[row][row - offset]
                for row in range(offset, size)
            )
            / count
        )
    return causal_toeplitz_matrix(kernel)


def compact_circular_projection(
    matrix: Matrix, support: tuple[int, ...]
) -> Matrix:
    full = circular_projection(matrix)
    size = len(matrix)
    kernel = [full[offset][0] for offset in range(size)]
    compact = [
        kernel[offset] if offset in support else 0.0
        for offset in range(size)
    ]
    return circular_matrix(compact)


def family_basis(
    size: int, family: str, support: tuple[int, ...] | None = None
) -> list[Matrix]:
    offsets: Iterable[int]
    if support is not None:
        offsets = support
    else:
        offsets = range(size)
    basis = []
    for offset in offsets:
        kernel = [0.0] * size
        kernel[offset] = 1.0
        if family == "circular":
            basis.append(circular_matrix(kernel))
        elif family == "causal":
            basis.append(causal_toeplitz_matrix(kernel))
        else:
            raise ValueError(f"unknown family {family}")
    return basis


def project_family(
    matrix: Matrix,
    family: str,
    support: tuple[int, ...] | None = None,
) -> Matrix:
    if family == "circular" and support is None:
        return circular_projection(matrix)
    if family == "circular" and support is not None:
        return compact_circular_projection(matrix, support)
    if family == "causal" and support is None:
        return causal_projection(matrix)
    raise ValueError("unsupported family/support combination")


def covariance(samples: list[list[float]]) -> Matrix:
    count, size = len(samples), len(samples[0])
    result = zeros(size, size)
    for sample in samples:
        for row in range(size):
            value = sample[row]
            for column in range(row + 1):
                result[row][column] += value * sample[column]
    for row in range(size):
        for column in range(row + 1):
            result[row][column] /= count
            result[column][row] = result[row][column]
    return result


def generate_samples(
    whitening_matrix: Matrix, count: int, seed: int
) -> list[list[float]]:
    rng = random.Random(seed)
    inverse_whitener = inverse(whitening_matrix)
    return [
        matvec(
            inverse_whitener,
            [rng.gauss(0.0, 1.0) for _ in range(len(whitening_matrix))],
        )
        for _ in range(count)
    ]


def population_covariance(whitening_matrix: Matrix) -> Matrix:
    inverse_whitener = inverse(whitening_matrix)
    return matmul(inverse_whitener, transpose(inverse_whitener))


def nll_from_covariance(matrix: Matrix, sample_covariance: Matrix) -> float:
    size = len(matrix)
    logdet = logabsdet(matrix)
    if not math.isfinite(logdet):
        return math.inf
    transformed = matmul(matrix, sample_covariance)
    quadratic = 0.5 * inner(transformed, matrix)
    return (
        quadratic
        - logdet
        + 0.5 * size * math.log(2.0 * math.pi)
    )


def nll_gradient(matrix: Matrix, sample_covariance: Matrix) -> Matrix:
    return add(
        matmul(matrix, sample_covariance),
        transpose(inverse(matrix)),
        -1.0,
    )


def ordinary_direction(
    matrix: Matrix,
    sample_covariance: Matrix,
    family: str,
    support: tuple[int, ...] | None,
) -> Matrix:
    gradient = nll_gradient(matrix, sample_covariance)
    return project_family(gradient, family, support)


def group_relative_direction(
    matrix: Matrix,
    sample_covariance: Matrix,
    family: str,
) -> Matrix:
    gradient = nll_gradient(matrix, sample_covariance)
    lie_gradient = project_family(
        matmul(gradient, transpose(matrix)), family
    )
    return matmul(lie_gradient, matrix)


def restricted_relative_direction(
    matrix: Matrix,
    sample_covariance: Matrix,
    support: tuple[int, ...],
) -> Matrix:
    """Natural gradient for a compact kernel under the relative metric.

    If E_s is the tied-weight matrix for supported offset s, the metric is

        M_st = <E_s A^{-1}, E_t A^{-1}>_F.

    Solving M d = q, q_s = <dL/dA, E_s>, gives the steepest descent direction
    on the compact-support submanifold.  Unlike truncating a full relative
    step, this is guaranteed to be a descent direction before finite steps.
    """

    gradient = nll_gradient(matrix, sample_covariance)
    matrix_inverse = inverse(matrix)
    basis = family_basis(len(matrix), "circular", support)
    transported = [matmul(element, matrix_inverse) for element in basis]
    metric = [
        [inner(left, right) for right in transported]
        for left in transported
    ]
    coordinate_gradient = [inner(gradient, element) for element in basis]
    coefficients = solve(metric, coordinate_gradient)
    result = zeros(len(matrix), len(matrix))
    for coefficient, element in zip(coefficients, basis):
        result = add(result, element, coefficient)
    return result


def inverse_residual(matrix: Matrix) -> float:
    size = len(matrix)
    product = matmul(matrix, inverse(matrix))
    return frobenius_norm(add(product, identity(size), -1.0)) / math.sqrt(size)


def precision(matrix: Matrix) -> Matrix:
    return matmul(transpose(matrix), matrix)


def variance_profile(matrix: Matrix) -> list[float]:
    model_covariance = population_covariance(matrix)
    return [model_covariance[index][index] for index in range(len(matrix))]


def steps_to_fraction(
    objectives: list[float], fraction: float = 0.99
) -> int:
    initial, final = objectives[0], min(objectives)
    target = initial - fraction * (initial - final)
    for step, value in enumerate(objectives):
        if value <= target:
            return step
    return len(objectives) - 1


def train(
    sample_covariance: Matrix,
    family: str,
    method: str,
    steps: int,
    support: tuple[int, ...] | None = None,
) -> tuple[Matrix, dict[str, object]]:
    size = len(sample_covariance)
    matrix = identity(size)
    objectives = [nll_from_covariance(matrix, sample_covariance)]
    accepted_steps: list[float] = []
    backtracks = 0
    start = time.perf_counter()
    next_step_size = 1.0

    for _ in range(steps):
        gradient = nll_gradient(matrix, sample_covariance)
        if method == "ordinary":
            direction = project_family(gradient, family, support)
        elif method == "relative" and support is None:
            direction = group_relative_direction(
                matrix, sample_covariance, family
            )
        elif method == "relative" and family == "circular":
            direction = restricted_relative_direction(
                matrix, sample_covariance, support
            )
        else:
            raise ValueError("unsupported training configuration")

        directional_derivative = inner(gradient, direction)
        if directional_derivative <= 1e-16:
            break

        current = objectives[-1]
        step_size = min(1.0, next_step_size)
        accepted = False
        for _ in range(35):
            candidate = add(matrix, direction, -step_size)
            candidate = project_family(candidate, family, support)
            candidate_objective = nll_from_covariance(
                candidate, sample_covariance
            )
            if (
                math.isfinite(candidate_objective)
                and candidate_objective
                <= current - 1e-4 * step_size * directional_derivative
            ):
                accepted = True
                break
            step_size *= 0.5
            backtracks += 1
        if not accepted:
            break
        matrix = candidate
        objectives.append(candidate_objective)
        accepted_steps.append(step_size)
        next_step_size = min(1.0, step_size * 1.5)
        if abs(current - candidate_objective) < 1e-11:
            break

    elapsed = time.perf_counter() - start
    return matrix, {
        "iterations": len(objectives) - 1,
        "steps_to_99_percent_improvement": steps_to_fraction(objectives),
        "wall_time_seconds": elapsed,
        "line_search_backtracks": backtracks,
        "median_accepted_step_size": (
            statistics.median(accepted_steps) if accepted_steps else 0.0
        ),
        "objective_trajectory": objectives,
    }


def edge_errors(
    learned_profile: list[float],
    true_profile: list[float],
    edge_width: int = 4,
) -> tuple[float, float]:
    edge_indices = list(range(edge_width))
    interior_indices = list(range(edge_width, len(true_profile) - edge_width))

    def mae(indices: list[int]) -> float:
        return sum(
            abs(learned_profile[index] - true_profile[index])
            for index in indices
        ) / len(indices)

    return mae(edge_indices), mae(interior_indices)


def configuration_label(
    benchmark: str,
    family: str,
    support: tuple[int, ...] | None,
    method: str,
) -> str:
    model = family if support is None else "compact-circular"
    return f"{benchmark}/{model}/{method}"


def evaluate_run(
    benchmark: str,
    true_matrix: Matrix,
    train_covariance: Matrix,
    test_covariance: Matrix,
    family: str,
    method: str,
    steps: int,
    seed: int,
    support: tuple[int, ...] | None = None,
) -> dict[str, object]:
    learned, optimization = train(
        train_covariance, family, method, steps, support
    )
    true_population_covariance = population_covariance(true_matrix)
    learned_profile = variance_profile(learned)
    true_profile = [
        true_population_covariance[index][index]
        for index in range(len(true_matrix))
    ]
    edge_mae, interior_mae = edge_errors(learned_profile, true_profile)

    result: dict[str, object] = {
        "benchmark": benchmark,
        "seed": seed,
        "family": family,
        "support": list(support) if support is not None else None,
        "method": method,
        "configuration": configuration_label(
            benchmark, family, support, method
        ),
        "train_nll": nll_from_covariance(learned, train_covariance),
        "test_nll": nll_from_covariance(learned, test_covariance),
        "population_nll": nll_from_covariance(
            learned, true_population_covariance
        ),
        "oracle_population_nll": nll_from_covariance(
            true_matrix, true_population_covariance
        ),
        "condition_number": condition_number(learned),
        "inverse_residual": inverse_residual(learned),
        "precision_relative_error": relative_error(
            precision(learned), precision(true_matrix)
        ),
        "leading_edge_variance_mae": edge_mae,
        "interior_variance_mae": interior_mae,
        "learned_variance_profile": learned_profile,
        "true_variance_profile": true_profile,
        **optimization,
    }
    result["population_excess_nll"] = (
        float(result["population_nll"])
        - float(result["oracle_population_nll"])
    )
    return result


def summarize(
    runs: list[dict[str, object]]
) -> list[dict[str, object]]:
    grouped: dict[str, list[dict[str, object]]] = {}
    for run in runs:
        grouped.setdefault(str(run["configuration"]), []).append(run)

    fields = [
        "test_nll",
        "population_excess_nll",
        "condition_number",
        "precision_relative_error",
        "leading_edge_variance_mae",
        "interior_variance_mae",
        "iterations",
        "steps_to_99_percent_improvement",
        "wall_time_seconds",
        "line_search_backtracks",
        "inverse_residual",
    ]
    summaries = []
    for configuration, group in sorted(grouped.items()):
        row: dict[str, object] = {
            "configuration": configuration,
            "runs": len(group),
        }
        for field in fields:
            values = [float(run[field]) for run in group]
            row[f"{field}_median"] = statistics.median(values)
            row[f"{field}_min"] = min(values)
            row[f"{field}_max"] = max(values)
        summaries.append(row)
    return summaries


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    scalar_rows = []
    for row in rows:
        scalar_rows.append(
            {
                key: value
                for key, value in row.items()
                if not isinstance(value, (list, dict))
            }
        )
    fieldnames = sorted({key for row in scalar_rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(scalar_rows)


def run_benchmarks(
    dimension: int,
    sample_count: int,
    seeds: list[int],
    steps: int,
) -> dict[str, object]:
    periodic_kernel = [1.25, -0.62, 0.24] + [0.0] * (dimension - 3)
    periodic_true = circular_matrix(periodic_kernel)
    nonperiodic_true = causal_toeplitz_matrix(periodic_kernel)
    compact_support = (0, 1, 2)

    configurations: dict[
        str, list[tuple[str, str, tuple[int, ...] | None]]
    ] = {
        "periodic": [
            ("circular", "ordinary", None),
            ("circular", "relative", None),
            ("circular", "ordinary", compact_support),
            ("circular", "relative", compact_support),
        ],
        "nonperiodic": [
            ("circular", "ordinary", None),
            ("circular", "relative", None),
            ("circular", "ordinary", compact_support),
            ("circular", "relative", compact_support),
            ("causal", "ordinary", None),
            ("causal", "relative", None),
        ],
    }

    all_runs: list[dict[str, object]] = []
    for benchmark, true_matrix in (
        ("periodic", periodic_true),
        ("nonperiodic", nonperiodic_true),
    ):
        for seed in seeds:
            train_samples = generate_samples(
                true_matrix, sample_count, 10_000 + seed
            )
            test_samples = generate_samples(
                true_matrix, sample_count, 20_000 + seed
            )
            train_covariance = covariance(train_samples)
            test_covariance = covariance(test_samples)
            for family, method, support in configurations[benchmark]:
                all_runs.append(
                    evaluate_run(
                        benchmark=benchmark,
                        true_matrix=true_matrix,
                        train_covariance=train_covariance,
                        test_covariance=test_covariance,
                        family=family,
                        method=method,
                        steps=steps,
                        seed=seed,
                        support=support,
                    )
                )

    conditioning_runs = run_conditioning_sweep(
        dimension=dimension,
        sample_count=sample_count,
        seeds=seeds,
        steps=max(steps, 400),
    )

    return {
        "metadata": {
            "dimension": dimension,
            "sample_count_per_split": sample_count,
            "seeds": seeds,
            "maximum_steps": steps,
            "python_dependency": "standard library only",
            "periodic_true_kernel": periodic_kernel,
            "nonperiodic_true_kernel": periodic_kernel,
            "compact_support": list(compact_support),
        },
        "runs": all_runs,
        "summary": summarize(all_runs),
        "conditioning_sweep_runs": conditioning_runs,
        "conditioning_sweep_summary": summarize_conditioning_sweep(
            conditioning_runs
        ),
    }


def run_conditioning_sweep(
    dimension: int,
    sample_count: int,
    seeds: list[int],
    steps: int,
) -> list[dict[str, object]]:
    """Measure optimization as the true circular flow becomes ill-conditioned."""

    runs: list[dict[str, object]] = []
    for coefficient in (0.20, 0.50, 0.75, 0.90):
        kernel = [1.0, -coefficient] + [0.0] * (dimension - 2)
        true_matrix = circular_matrix(kernel)
        true_condition = condition_number(true_matrix)
        benchmark = f"conditioning-rho-{coefficient:.2f}"
        for seed in seeds:
            train_samples = generate_samples(
                true_matrix, sample_count, 30_000 + seed
            )
            test_samples = generate_samples(
                true_matrix, sample_count, 40_000 + seed
            )
            train_covariance = covariance(train_samples)
            test_covariance = covariance(test_samples)
            for method in ("ordinary", "relative"):
                run = evaluate_run(
                    benchmark=benchmark,
                    true_matrix=true_matrix,
                    train_covariance=train_covariance,
                    test_covariance=test_covariance,
                    family="circular",
                    method=method,
                    steps=steps,
                    seed=seed,
                )
                run["true_condition_number"] = true_condition
                run["conditioning_coefficient"] = coefficient
                runs.append(run)
    return runs


def summarize_conditioning_sweep(
    runs: list[dict[str, object]]
) -> list[dict[str, object]]:
    grouped: dict[tuple[float, str], list[dict[str, object]]] = {}
    for run in runs:
        key = (float(run["conditioning_coefficient"]), str(run["method"]))
        grouped.setdefault(key, []).append(run)
    rows: list[dict[str, object]] = []
    for (coefficient, method), group in sorted(grouped.items()):
        row: dict[str, object] = {
            "conditioning_coefficient": coefficient,
            "method": method,
            "runs": len(group),
            "true_condition_number": group[0]["true_condition_number"],
        }
        for field in (
            "iterations",
            "steps_to_99_percent_improvement",
            "wall_time_seconds",
            "population_excess_nll",
            "condition_number",
        ):
            values = [float(run[field]) for run in group]
            row[f"{field}_median"] = statistics.median(values)
            row[f"{field}_min"] = min(values)
            row[f"{field}_max"] = max(values)
        rows.append(row)
    return rows


def print_summary(rows: list[dict[str, object]]) -> None:
    headings = (
        "configuration",
        "excess NLL",
        "steps@99%",
        "cond",
        "precision err",
        "edge MAE",
        "seconds",
    )
    print(
        f"{headings[0]:44s} {headings[1]:>11s} {headings[2]:>10s} "
        f"{headings[3]:>8s} {headings[4]:>13s} {headings[5]:>10s} "
        f"{headings[6]:>9s}"
    )
    for row in rows:
        print(
            f"{str(row['configuration']):44s} "
            f"{float(row['population_excess_nll_median']):11.4g} "
            f"{float(row['steps_to_99_percent_improvement_median']):10.1f} "
            f"{float(row['condition_number_median']):8.3f} "
            f"{float(row['precision_relative_error_median']):13.4g} "
            f"{float(row['leading_edge_variance_mae_median']):10.4g} "
            f"{float(row['wall_time_seconds_median']):9.3f}"
        )


def print_conditioning_summary(rows: list[dict[str, object]]) -> None:
    print("\nConditioning sweep")
    print(
        f"{'rho':>5s} {'method':>9s} {'true cond':>10s} "
        f"{'iterations':>11s} {'steps@99%':>10s} {'seconds':>9s}"
    )
    for row in rows:
        print(
            f"{float(row['conditioning_coefficient']):5.2f} "
            f"{str(row['method']):>9s} "
            f"{float(row['true_condition_number']):10.3f} "
            f"{float(row['iterations_median']):11.1f} "
            f"{float(row['steps_to_99_percent_improvement_median']):10.1f} "
            f"{float(row['wall_time_seconds_median']):9.3f}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dimension", type=int, default=24)
    parser.add_argument("--samples", type=int, default=2048)
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/modeling_benchmark.json"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = run_benchmarks(
        dimension=args.dimension,
        sample_count=args.samples,
        seeds=list(range(args.seeds)),
        steps=args.steps,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(results, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    write_csv(args.output.with_suffix(".csv"), results["runs"])
    write_csv(
        args.output.with_name(args.output.stem + "_summary.csv"),
        results["summary"],
    )
    write_csv(
        args.output.with_name(args.output.stem + "_conditioning_sweep.csv"),
        results["conditioning_sweep_runs"],
    )
    write_csv(
        args.output.with_name(
            args.output.stem + "_conditioning_sweep_summary.csv"
        ),
        results["conditioning_sweep_summary"],
    )
    print_summary(results["summary"])
    print_conditioning_summary(results["conditioning_sweep_summary"])
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
