#!/usr/bin/env python3
"""Dependency-free numerical checks for convolutional relative gradients."""

from __future__ import annotations

import cmath
import json
import math
import random
import statistics
from typing import Iterable


Matrix = list[list[complex]]


def zeros(rows: int, cols: int) -> Matrix:
    return [[0j for _ in range(cols)] for _ in range(rows)]


def identity(size: int) -> Matrix:
    result = zeros(size, size)
    for i in range(size):
        result[i][i] = 1.0
    return result


def add(a: Matrix, b: Matrix, alpha: complex = 1.0) -> Matrix:
    return [
        [a[i][j] + alpha * b[i][j] for j in range(len(a[0]))]
        for i in range(len(a))
    ]


def scale(a: Matrix, scalar: complex) -> Matrix:
    return [[scalar * value for value in row] for row in a]


def matmul(a: Matrix, b: Matrix) -> Matrix:
    rows, inner, cols = len(a), len(b), len(b[0])
    return [
        [sum(a[i][k] * b[k][j] for k in range(inner)) for j in range(cols)]
        for i in range(rows)
    ]


def matvec(a: Matrix, x: list[complex]) -> list[complex]:
    return [sum(value * xj for value, xj in zip(row, x)) for row in a]


def transpose(a: Matrix, conjugate: bool = False) -> Matrix:
    transform = complex.conjugate if conjugate else lambda value: value
    return [
        [transform(a[i][j]) for i in range(len(a))]
        for j in range(len(a[0]))
    ]


def outer(a: list[complex], b: list[complex]) -> Matrix:
    return [[ai * bj for bj in b] for ai in a]


def determinant(a: Matrix, tolerance: float = 1e-14) -> complex:
    work = [row[:] for row in a]
    result = 1 + 0j
    size = len(work)
    for col in range(size):
        pivot = max(range(col, size), key=lambda row: abs(work[row][col]))
        if abs(work[pivot][col]) < tolerance:
            return 0j
        if pivot != col:
            work[col], work[pivot] = work[pivot], work[col]
            result *= -1
        pivot_value = work[col][col]
        result *= pivot_value
        for row in range(col + 1, size):
            factor = work[row][col] / pivot_value
            for j in range(col + 1, size):
                work[row][j] -= factor * work[col][j]
    return result


def matrix_rank(a: Matrix, tolerance: float = 1e-10) -> int:
    work = [row[:] for row in a]
    rows, cols = len(work), len(work[0])
    rank = 0
    for col in range(cols):
        pivot = max(range(rank, rows), key=lambda row: abs(work[row][col]))
        if abs(work[pivot][col]) < tolerance:
            continue
        work[rank], work[pivot] = work[pivot], work[rank]
        pivot_value = work[rank][col]
        for row in range(rank + 1, rows):
            factor = work[row][col] / pivot_value
            for j in range(col, cols):
                work[row][j] -= factor * work[rank][j]
        rank += 1
        if rank == rows:
            break
    return rank


def inverse(a: Matrix, tolerance: float = 1e-13) -> Matrix:
    size = len(a)
    work = [a[i][:] + identity(size)[i] for i in range(size)]
    for col in range(size):
        pivot = max(range(col, size), key=lambda row: abs(work[row][col]))
        if abs(work[pivot][col]) < tolerance:
            raise ValueError("matrix is singular")
        work[col], work[pivot] = work[pivot], work[col]
        pivot_value = work[col][col]
        work[col] = [value / pivot_value for value in work[col]]
        for row in range(size):
            if row == col:
                continue
            factor = work[row][col]
            work[row] = [
                work[row][j] - factor * work[col][j]
                for j in range(2 * size)
            ]
    return [row[size:] for row in work]


def frobenius_norm(a: Matrix) -> float:
    return math.sqrt(sum(abs(value) ** 2 for row in a for value in row))


def relative_matrix_error(a: Matrix, b: Matrix) -> float:
    return frobenius_norm(add(a, b, alpha=-1)) / max(frobenius_norm(a), 1e-15)


def flat_index(channel: int, row: int, col: int, height: int, width: int) -> int:
    return (channel * height + row) * width + col


def random_full_kernel(
    channels: int, height: int, width: int, seed: int
) -> list[list[list[list[float]]]]:
    rng = random.Random(seed)
    kernel = [
        [
            [
                [rng.uniform(-0.12, 0.12) for _ in range(width)]
                for _ in range(height)
            ]
            for _ in range(channels)
        ]
        for _ in range(channels)
    ]
    for channel in range(channels):
        kernel[channel][channel][0][0] += 1.4
    return kernel


def circular_conv_matrix(
    kernel: list[list[list[list[float]]]], height: int, width: int
) -> Matrix:
    channels = len(kernel)
    size = height * width * channels
    result = zeros(size, size)
    for out_channel in range(channels):
        for in_channel in range(channels):
            for out_row in range(height):
                for out_col in range(width):
                    out_i = flat_index(
                        out_channel, out_row, out_col, height, width
                    )
                    for drow in range(height):
                        for dcol in range(width):
                            in_row = (out_row - drow) % height
                            in_col = (out_col - dcol) % width
                            in_i = flat_index(
                                in_channel, in_row, in_col, height, width
                            )
                            result[out_i][in_i] += kernel[out_channel][in_channel][
                                drow
                            ][dcol]
    return result


def frequency_blocks(
    kernel: list[list[list[list[float]]]], height: int, width: int
) -> list[Matrix]:
    channels = len(kernel)
    blocks: list[Matrix] = []
    for freq_row in range(height):
        for freq_col in range(width):
            block = zeros(channels, channels)
            for out_channel in range(channels):
                for in_channel in range(channels):
                    value = 0j
                    for drow in range(height):
                        for dcol in range(width):
                            angle = -2 * math.pi * (
                                freq_row * drow / height
                                + freq_col * dcol / width
                            )
                            value += (
                                kernel[out_channel][in_channel][drow][dcol]
                                * cmath.exp(1j * angle)
                            )
                    block[out_channel][in_channel] = value
            blocks.append(block)
    return blocks


def determinant_product(blocks: Iterable[Matrix]) -> complex:
    result = 1 + 0j
    for block in blocks:
        result *= determinant(block)
    return result


def logabsdet(a: Matrix) -> float:
    value = determinant(a)
    if abs(value) == 0:
        return -math.inf
    return math.log(abs(value))


def logabsdet_from_blocks(blocks: Iterable[Matrix]) -> float:
    total = 0.0
    for block in blocks:
        value = determinant(block)
        if abs(value) == 0:
            return -math.inf
        total += math.log(abs(value))
    return total


def kernel_parameter_derivative_matrix(
    channels: int,
    height: int,
    width: int,
    out_channel: int,
    in_channel: int,
    drow: int,
    dcol: int,
) -> Matrix:
    kernel = [
        [
            [[0.0 for _ in range(width)] for _ in range(height)]
            for _ in range(channels)
        ]
        for _ in range(channels)
    ]
    kernel[out_channel][in_channel][drow][dcol] = 1.0
    return circular_conv_matrix(kernel, height, width)


def trace(a: Matrix) -> complex:
    return sum(a[i][i] for i in range(len(a)))


def gradient_checks(
    kernel: list[list[list[list[float]]]],
    height: int,
    width: int,
    parameter: tuple[int, int, int, int],
) -> dict[str, float]:
    channels = len(kernel)
    out_channel, in_channel, drow, dcol = parameter
    matrix = circular_conv_matrix(kernel, height, width)
    derivative_matrix = kernel_parameter_derivative_matrix(
        channels,
        height,
        width,
        out_channel,
        in_channel,
        drow,
        dcol,
    )
    direct = trace(matmul(inverse(matrix), derivative_matrix)).real

    fourier = 0j
    blocks = frequency_blocks(kernel, height, width)
    block_index = 0
    for freq_row in range(height):
        for freq_col in range(width):
            phase = cmath.exp(
                -2j
                * math.pi
                * (freq_row * drow / height + freq_col * dcol / width)
            )
            block_inverse = inverse(blocks[block_index])
            fourier += block_inverse[in_channel][out_channel] * phase
            block_index += 1

    epsilon = 1e-6
    kernel_plus = json.loads(json.dumps(kernel))
    kernel_minus = json.loads(json.dumps(kernel))
    kernel_plus[out_channel][in_channel][drow][dcol] += epsilon
    kernel_minus[out_channel][in_channel][drow][dcol] -= epsilon
    finite_difference = (
        logabsdet(circular_conv_matrix(kernel_plus, height, width))
        - logabsdet(circular_conv_matrix(kernel_minus, height, width))
    ) / (2 * epsilon)

    return {
        "direct_trace": direct,
        "fourier_sum": fourier.real,
        "finite_difference": finite_difference,
        "direct_vs_fourier_abs_error": abs(direct - fourier.real),
        "direct_vs_finite_difference_abs_error": abs(direct - finite_difference),
    }


def centered_kernel(seed: int) -> dict[tuple[int, int], float]:
    rng = random.Random(seed)
    kernel = {
        (drow, dcol): rng.uniform(-0.14, 0.14)
        for drow in (-1, 0, 1)
        for dcol in (-1, 0, 1)
    }
    kernel[(0, 0)] += 1.5
    return kernel


def boundary_matrix(
    kernel: dict[tuple[int, int], float],
    height: int,
    width: int,
    circular: bool,
) -> Matrix:
    result = zeros(height * width, height * width)
    for out_row in range(height):
        for out_col in range(width):
            out_i = out_row * width + out_col
            for (drow, dcol), value in kernel.items():
                in_row = out_row - drow
                in_col = out_col - dcol
                if circular:
                    in_row %= height
                    in_col %= width
                elif not (0 <= in_row < height and 0 <= in_col < width):
                    continue
                result[out_i][in_row * width + in_col] += value
    return result


def embedded_kernel(
    kernel: dict[tuple[int, int], float], height: int, width: int
) -> list[list[list[list[float]]]]:
    result = [[[[0.0 for _ in range(width)] for _ in range(height)]]]
    for (drow, dcol), value in kernel.items():
        result[0][0][drow % height][dcol % width] += value
    return result


def circulant_matrix(kernel: list[float]) -> Matrix:
    size = len(kernel)
    return [
        [complex(kernel[(row - col) % size]) for col in range(size)]
        for row in range(size)
    ]


def project_circulant(a: Matrix) -> tuple[Matrix, list[complex]]:
    size = len(a)
    kernel = [
        sum(a[row][(row - offset) % size] for row in range(size)) / size
        for offset in range(size)
    ]
    return (
        [[kernel[(row - col) % size] for col in range(size)] for row in range(size)],
        kernel,
    )


def vector_shift(x: list[float], amount: int) -> list[float]:
    size = len(x)
    return [x[(i - amount) % size] for i in range(size)]


def dft_1d(values: list[complex]) -> list[complex]:
    size = len(values)
    return [
        sum(
            values[position]
            * cmath.exp(-2j * math.pi * frequency * position / size)
            for position in range(size)
        )
        for frequency in range(size)
    ]


def idft_1d(values: list[complex]) -> list[complex]:
    size = len(values)
    return [
        sum(
            values[frequency]
            * cmath.exp(2j * math.pi * frequency * position / size)
            for frequency in range(size)
        )
        / size
        for position in range(size)
    ]


def data_gradient(matrix: Matrix, x: list[float]) -> Matrix:
    transformed = matvec(matrix, [complex(value) for value in x])
    inverse_transpose = transpose(inverse(matrix))
    return add(outer(transformed, [complex(value) for value in x]), inverse_transpose, -1)


def relative_gradient(matrix: Matrix, gradient: Matrix) -> Matrix:
    return matmul(matmul(gradient, transpose(matrix)), matrix)


def average_matrices(matrices: list[Matrix]) -> Matrix:
    result = zeros(len(matrices[0]), len(matrices[0][0]))
    for matrix in matrices:
        result = add(result, matrix)
    return scale(result, 1 / len(matrices))


def convolution_family_experiments() -> dict[str, object]:
    size = 16
    kernel = [1.0, 0.35, -0.25] + [0.0] * (size - 4) + [0.2]
    matrix = circulant_matrix(kernel)
    rng = random.Random(29)
    sample = [rng.gauss(0, 1) for _ in range(size)]

    single_gradient = data_gradient(matrix, sample)
    single_relative = relative_gradient(matrix, single_gradient)
    single_projected, single_kernel = project_circulant(single_relative)

    kernel_spectrum = dft_1d([complex(value) for value in kernel])
    sample_spectrum = dft_1d([complex(value) for value in sample])
    output_spectrum = [
        kernel_spectrum[i] * sample_spectrum[i] for i in range(size)
    ]
    lie_gradient_spectrum = [
        output_spectrum[i] * output_spectrum[i].conjugate() / size
        for i in range(size)
    ]
    relative_update_spectrum = [
        (lie_gradient_spectrum[i] - 1) * kernel_spectrum[i]
        for i in range(size)
    ]
    frequency_kernel = idft_1d(relative_update_spectrum)
    frequency_formula_error = math.sqrt(
        sum(
            abs(single_kernel[i] - frequency_kernel[i]) ** 2
            for i in range(size)
        )
    ) / max(
        math.sqrt(sum(abs(value) ** 2 for value in single_kernel)), 1e-15
    )

    shift_gradients = [
        data_gradient(matrix, vector_shift(sample, shift))
        for shift in range(size)
    ]
    shift_relative = relative_gradient(matrix, average_matrices(shift_gradients))
    shift_projected, shift_kernel = project_circulant(shift_relative)

    logdet_gradient = scale(transpose(inverse(matrix)), -1)
    logdet_relative = relative_gradient(matrix, logdet_gradient)

    stationary_gradient = add(matrix, transpose(inverse(matrix)), -1)
    stationary_relative = relative_gradient(matrix, stationary_gradient)
    stationary_projected, stationary_kernel = project_circulant(stationary_relative)

    support = {0, 1, 2, size - 1}
    total_energy = sum(abs(value) ** 2 for value in stationary_kernel)
    leakage_energy = sum(
        abs(value) ** 2
        for index, value in enumerate(stationary_kernel)
        if index not in support
    )

    return {
        "single_sample_relative_gradient_distance_from_circulant": (
            relative_matrix_error(single_relative, single_projected)
        ),
        "all_cyclic_shifts_relative_gradient_distance_from_circulant": (
            relative_matrix_error(shift_relative, shift_projected)
        ),
        "project_single_sample_vs_average_all_shifts_error": (
            relative_matrix_error(single_projected, shift_relative)
        ),
        "projected_dense_vs_frequency_formula_error": (
            frequency_formula_error
        ),
        "negative_logdet_relative_gradient_error_vs_minus_matrix": (
            relative_matrix_error(logdet_relative, scale(matrix, -1))
        ),
        "stationary_population_relative_gradient_distance_from_circulant": (
            relative_matrix_error(stationary_relative, stationary_projected)
        ),
        "stationary_population_update_energy_outside_original_support": (
            leakage_energy / total_energy
        ),
        "single_sample_projected_kernel": [
            round(value.real, 6) for value in single_kernel
        ],
        "all_shifts_projected_kernel": [
            round(value.real, 6) for value in shift_kernel
        ],
        "stationary_population_kernel": [
            round(value.real, 6) for value in stationary_kernel
        ],
    }


def project_block_circulant_1d(
    matrix: Matrix, channels: int, spatial_size: int
) -> Matrix:
    result = zeros(len(matrix), len(matrix))
    for out_channel in range(channels):
        for in_channel in range(channels):
            coefficients = []
            for offset in range(spatial_size):
                coefficients.append(
                    sum(
                        matrix[
                            out_channel * spatial_size + row
                        ][
                            in_channel * spatial_size
                            + (row - offset) % spatial_size
                        ]
                        for row in range(spatial_size)
                    )
                    / spatial_size
                )
            for out_position in range(spatial_size):
                out_index = out_channel * spatial_size + out_position
                for in_position in range(spatial_size):
                    in_index = in_channel * spatial_size + in_position
                    result[out_index][in_index] = coefficients[
                        (out_position - in_position) % spatial_size
                    ]
    return result


def shift_multichannel_vector(
    vector: list[float], channels: int, spatial_size: int, amount: int
) -> list[float]:
    shifted = []
    for channel in range(channels):
        values = vector[channel * spatial_size : (channel + 1) * spatial_size]
        shifted.extend(vector_shift(values, amount))
    return shifted


def multichannel_geometry_experiment() -> dict[str, float]:
    channels, spatial_size = 2, 7
    kernel = random_full_kernel(channels, 1, spatial_size, 901)
    matrix = circular_conv_matrix(kernel, 1, spatial_size)
    rng = random.Random(902)
    sample = [
        rng.gauss(0, 1) for _ in range(channels * spatial_size)
    ]

    single_relative = relative_gradient(matrix, data_gradient(matrix, sample))
    projected_single = project_block_circulant_1d(
        single_relative, channels, spatial_size
    )
    translated_gradients = [
        data_gradient(
            matrix,
            shift_multichannel_vector(
                sample, channels, spatial_size, shift
            ),
        )
        for shift in range(spatial_size)
    ]
    translated_relative = relative_gradient(
        matrix, average_matrices(translated_gradients)
    )
    projected_translated = project_block_circulant_1d(
        translated_relative, channels, spatial_size
    )
    return {
        "single_sample_distance_from_block_circulant": (
            relative_matrix_error(single_relative, projected_single)
        ),
        "all_shifts_distance_from_block_circulant": (
            relative_matrix_error(translated_relative, projected_translated)
        ),
        "project_single_sample_vs_average_all_shifts_error": (
            relative_matrix_error(projected_single, translated_relative)
        ),
    }


def determinant_experiments() -> list[dict[str, object]]:
    results = []
    cases = [(3, 3, 1), (4, 4, 1), (3, 3, 2), (3, 4, 2)]
    for case_index, (height, width, channels) in enumerate(cases):
        kernel = random_full_kernel(channels, height, width, 100 + case_index)
        matrix = circular_conv_matrix(kernel, height, width)
        blocks = frequency_blocks(kernel, height, width)
        direct = determinant(matrix)
        factored = determinant_product(blocks)
        results.append(
            {
                "height": height,
                "width": width,
                "channels": channels,
                "matrix_dimension": len(matrix),
                "determinant_relative_error": abs(direct - factored)
                / max(abs(direct), 1e-15),
                "logabsdet_absolute_error": abs(
                    logabsdet(matrix) - logabsdet_from_blocks(blocks)
                ),
            }
        )
    return results


def determinant_stress_test() -> dict[str, float | int]:
    relative_errors = []
    log_errors = []
    for seed in range(20):
        height = 3 + seed % 2
        width = 3 + (seed // 2) % 2
        channels = 1 + (seed % 3 == 0)
        kernel = random_full_kernel(channels, height, width, 1200 + seed)
        matrix = circular_conv_matrix(kernel, height, width)
        blocks = frequency_blocks(kernel, height, width)
        direct = determinant(matrix)
        factored = determinant_product(blocks)
        relative_errors.append(
            abs(direct - factored) / max(abs(direct), 1e-15)
        )
        log_errors.append(
            abs(logabsdet(matrix) - logabsdet_from_blocks(blocks))
        )
    return {
        "trials": len(relative_errors),
        "maximum_determinant_relative_error": max(relative_errors),
        "maximum_logabsdet_absolute_error": max(log_errors),
    }


def boundary_experiment() -> dict[str, float]:
    height, width = 5, 5
    kernel = centered_kernel(31)
    periodic = boundary_matrix(kernel, height, width, circular=True)
    zero_padded = boundary_matrix(kernel, height, width, circular=False)
    blocks = frequency_blocks(embedded_kernel(kernel, height, width), height, width)
    fft_logdet = logabsdet_from_blocks(blocks)
    return {
        "circular_direct_vs_fft_logabsdet_error": abs(
            logabsdet(periodic) - fft_logdet
        ),
        "zero_padded_direct_vs_circular_fft_logabsdet_error": abs(
            logabsdet(zero_padded) - fft_logdet
        ),
        "circular_logabsdet": logabsdet(periodic),
        "zero_padded_logabsdet": logabsdet(zero_padded),
        "periodic_fft_logabsdet": fft_logdet,
    }


def boundary_stress_test() -> list[dict[str, float | int]]:
    results = []
    for coefficient_scale in (0.1, 0.25, 0.5, 0.8):
        errors = []
        for seed in range(30):
            rng = random.Random(seed)
            kernel = {
                (drow, dcol): rng.uniform(
                    -coefficient_scale, coefficient_scale
                )
                for drow in (-1, 0, 1)
                for dcol in (-1, 0, 1)
            }
            kernel[(0, 0)] += 1.0
            circular = boundary_matrix(kernel, 5, 5, circular=True)
            zero_padded = boundary_matrix(kernel, 5, 5, circular=False)
            if (
                abs(determinant(circular)) < 1e-12
                or abs(determinant(zero_padded)) < 1e-12
            ):
                continue
            errors.append(
                abs(logabsdet(circular) - logabsdet(zero_padded))
            )
        results.append(
            {
                "off_center_coefficient_scale": coefficient_scale,
                "trials": len(errors),
                "median_logabsdet_error": statistics.median(errors),
                "maximum_logabsdet_error": max(errors),
            }
        )
    return results


def singularity_experiment() -> dict[str, object]:
    size = 8
    difference_kernel = [1.0, -1.0] + [0.0] * (size - 2)
    matrix = circulant_matrix(difference_kernel)
    spectra = [
        sum(
            difference_kernel[offset]
            * cmath.exp(-2j * math.pi * frequency * offset / size)
            for offset in range(size)
        )
        for frequency in range(size)
    ]
    return {
        "matrix_dimension": size,
        "matrix_rank": matrix_rank(matrix),
        "absolute_determinant": abs(determinant(matrix)),
        "minimum_absolute_frequency_response": min(abs(value) for value in spectra),
        "zero_frequency_count": sum(abs(value) < 1e-10 for value in spectra),
    }


def main() -> None:
    gradient_kernel = random_full_kernel(2, 3, 3, 211)
    results = {
        "hypothesis_1_determinant_factorization": determinant_experiments(),
        "hypothesis_1_determinant_stress_test": determinant_stress_test(),
        "hypothesis_1_gradient_factorization": gradient_checks(
            gradient_kernel, 3, 3, (1, 0, 1, 2)
        ),
        "hypothesis_2_boundary_conditions": boundary_experiment(),
        "hypothesis_2_boundary_stress_test": boundary_stress_test(),
        "hypothesis_3_frequency_invertibility": singularity_experiment(),
        "hypothesis_4_relative_gradient_geometry": (
            convolution_family_experiments()
        ),
        "hypothesis_4_multichannel_geometry": (
            multichannel_geometry_experiment()
        ),
    }
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
