#!/usr/bin/env python3
"""Focused tests for the multichannel FFT scale-up."""

from __future__ import annotations

import unittest

import torch
from torch import Tensor

import tutorial_fft_image_flow as experiment


class FrequencyBlockTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.set_default_dtype(torch.float64)
        torch.set_num_threads(1)
        self.config = experiment.ExperimentConfig(
            channels=2,
            image_height=4,
            image_width=4,
            training_samples=32,
            test_samples=16,
            seeds=1,
            maximum_steps=10,
            spatial_shift_strength=0.55,
        )
        self.kernel = experiment.make_true_whitening_kernel(self.config)

    def test_kernel_frequency_round_trip(self) -> None:
        blocks = experiment.kernel_to_frequency_blocks(self.kernel)
        reconstructed = experiment.frequency_blocks_to_kernel(blocks)
        self.assertLess(
            float(torch.linalg.vector_norm(reconstructed - self.kernel)),
            1e-12,
        )

    def test_convolution_inverse_round_trip(self) -> None:
        generator = torch.Generator().manual_seed(5)
        images = torch.randn(
            (8, 2, 4, 4),
            generator=generator,
            dtype=torch.float64,
        )
        error = experiment.inverse_round_trip_error(images, self.kernel)
        self.assertLess(error, 1e-12)

    def test_logdet_matches_explicit_dense_jacobian(self) -> None:
        # Autodiff constructs the full 32 x 32 Jacobian independently.  This is
        # small enough for a unit test and verifies the FFT factorization.
        one_image = torch.zeros(
            (1, 2, 4, 4),
            dtype=torch.float64,
            requires_grad=True,
        )

        def flattened_convolution(flattened_image: Tensor) -> Tensor:
            image = flattened_image.reshape_as(one_image)
            output = experiment.apply_circular_convolution(image, self.kernel)
            return output.flatten()

        dense_jacobian = torch.autograd.functional.jacobian(
            flattened_convolution, one_image.flatten()
        )
        _, dense_logabsdet = torch.linalg.slogdet(dense_jacobian)
        fft_logabsdet = experiment.convolution_logabsdet(self.kernel)
        self.assertAlmostEqual(float(dense_logabsdet), float(fft_logabsdet), places=10)

    def test_relative_direction_is_descent(self) -> None:
        images = experiment.generate_image_dataset(
            self.kernel, sample_count=64, random_seed=17
        )
        initial_kernel = experiment.identity_convolution_kernel(self.config)
        direction = experiment.relative_direction(images, initial_kernel)
        gradient = experiment.exact_kernel_gradient(images, initial_kernel)
        self.assertGreater(float((gradient * direction).sum()), 0.0)

    def test_frequency_relative_direction_matches_dense_formula(self) -> None:
        # This test independently constructs G A^T, projects it by averaging
        # translated matrix entries, and multiplies by A.  Agreement verifies
        # the complete Fourier implementation, not just that it is downhill.
        tiny_config = experiment.ExperimentConfig(
            channels=2,
            image_height=2,
            image_width=2,
            training_samples=7,
            test_samples=4,
            seeds=1,
            maximum_steps=2,
            spatial_shift_strength=0.35,
        )
        kernel = experiment.make_true_whitening_kernel(tiny_config)
        images = experiment.generate_image_dataset(
            kernel, sample_count=7, random_seed=23
        )

        def flattened_convolution(flattened_image: Tensor) -> Tensor:
            image = flattened_image.reshape(1, 2, 2, 2)
            return experiment.apply_circular_convolution(image, kernel).flatten()

        dense_matrix = torch.autograd.functional.jacobian(
            flattened_convolution,
            torch.zeros(8, dtype=torch.float64),
        )
        flattened_images = images.reshape(len(images), -1)
        sample_covariance = flattened_images.mT @ flattened_images / len(images)
        dense_gradient = (
            dense_matrix @ sample_covariance - torch.linalg.inv(dense_matrix).mT
        )
        dense_lie_gradient = dense_gradient @ dense_matrix.mT

        projected_lie_kernel = torch.zeros_like(kernel)
        for output_channel in range(2):
            for input_channel in range(2):
                for row_offset in range(2):
                    for column_offset in range(2):
                        translated_entries = []
                        for output_row in range(2):
                            for output_column in range(2):
                                input_row = (output_row - row_offset) % 2
                                input_column = (output_column - column_offset) % 2
                                output_index = (
                                    output_channel * 4 + output_row * 2 + output_column
                                )
                                input_index = (
                                    input_channel * 4 + input_row * 2 + input_column
                                )
                                translated_entries.append(
                                    dense_lie_gradient[output_index, input_index]
                                )
                        projected_lie_kernel[
                            output_channel,
                            input_channel,
                            row_offset,
                            column_offset,
                        ] = torch.stack(translated_entries).mean()

        projected_lie_matrix = torch.autograd.functional.jacobian(
            lambda flattened_image: experiment.apply_circular_convolution(
                flattened_image.reshape(1, 2, 2, 2),
                projected_lie_kernel,
            ).flatten(),
            torch.zeros(8, dtype=torch.float64),
        )
        dense_relative_direction = projected_lie_matrix @ dense_matrix

        frequency_direction_kernel = experiment.relative_direction(images, kernel)
        frequency_relative_direction = torch.autograd.functional.jacobian(
            lambda flattened_image: experiment.apply_circular_convolution(
                flattened_image.reshape(1, 2, 2, 2),
                frequency_direction_kernel,
            ).flatten(),
            torch.zeros(8, dtype=torch.float64),
        )
        relative_error = torch.linalg.vector_norm(
            dense_relative_direction - frequency_relative_direction
        ) / torch.linalg.vector_norm(dense_relative_direction)
        self.assertLess(float(relative_error), 1e-11)


if __name__ == "__main__":
    unittest.main()
