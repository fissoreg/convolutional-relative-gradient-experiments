#!/usr/bin/env python3
"""Numerical unit tests for modeling_experiments.py."""

from __future__ import annotations

import math
import unittest

import modeling_benchmarks as experiment


class LinearAlgebraTests(unittest.TestCase):
    def test_inverse_residual(self) -> None:
        matrix = experiment.circular_matrix(
            [1.2, -0.4, 0.1, 0.0, 0.0, 0.0]
        )
        self.assertLess(experiment.inverse_residual(matrix), 1e-12)

    def test_known_circular_condition_number(self) -> None:
        size = 12
        for coefficient in (0.2, 0.5, 0.75, 0.9):
            matrix = experiment.circular_matrix(
                [1.0, -coefficient] + [0.0] * (size - 2)
            )
            expected = (1.0 + coefficient) / (1.0 - coefficient)
            self.assertAlmostEqual(
                experiment.condition_number(matrix), expected, places=8
            )

    def test_projection_is_idempotent(self) -> None:
        matrix = [
            [math.sin(3 * row + column) for column in range(7)]
            for row in range(7)
        ]
        projected = experiment.circular_projection(matrix)
        projected_twice = experiment.circular_projection(projected)
        self.assertLess(
            experiment.relative_error(projected_twice, projected), 1e-13
        )


class GradientTests(unittest.TestCase):
    def setUp(self) -> None:
        self.size = 8
        self.matrix = experiment.circular_matrix(
            [1.1, -0.25, 0.08] + [0.0] * 5
        )
        self.sample_covariance = experiment.population_covariance(
            experiment.circular_matrix(
                [1.25, -0.55, 0.2] + [0.0] * 5
            )
        )

    def test_dense_gradient_matches_finite_difference(self) -> None:
        gradient = experiment.nll_gradient(
            self.matrix, self.sample_covariance
        )
        direction = experiment.circular_matrix(
            [0.03, -0.02, 0.01] + [0.0] * 5
        )
        epsilon = 1e-6
        plus = experiment.add(self.matrix, direction, epsilon)
        minus = experiment.add(self.matrix, direction, -epsilon)
        finite_difference = (
            experiment.nll_from_covariance(plus, self.sample_covariance)
            - experiment.nll_from_covariance(minus, self.sample_covariance)
        ) / (2.0 * epsilon)
        analytic = experiment.inner(gradient, direction)
        self.assertAlmostEqual(finite_difference, analytic, places=7)

    def test_group_relative_direction_is_descent(self) -> None:
        gradient = experiment.nll_gradient(
            self.matrix, self.sample_covariance
        )
        direction = experiment.group_relative_direction(
            self.matrix, self.sample_covariance, "circular"
        )
        self.assertGreater(experiment.inner(gradient, direction), 0.0)

    def test_compact_relative_direction_is_descent(self) -> None:
        gradient = experiment.nll_gradient(
            self.matrix, self.sample_covariance
        )
        direction = experiment.restricted_relative_direction(
            self.matrix, self.sample_covariance, (0, 1, 2)
        )
        self.assertGreater(experiment.inner(gradient, direction), 0.0)


if __name__ == "__main__":
    unittest.main()
