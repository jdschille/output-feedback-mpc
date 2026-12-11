"""Focused tests of the manuscript's prediction-form optimization problems."""

import json
import unittest
from pathlib import Path

import numpy as np

import model as m
from controllers import ShootingProblem, controller


class ControllerTests(unittest.TestCase):
    def test_prediction_form_objective(self):
        mhe = ShootingProblem("mhe", M=2)
        states = np.array([[0.1, -0.2], [0.2, 0.3], [0.4, -0.5]])
        disturbances = np.array([0.3, -0.1])
        prior = np.array([0.05, 0.1])
        inputs = np.array([-0.2, 0.1])
        measurements = np.array([0.07, 0.15])
        z = np.r_[states.ravel(), disturbances]
        p = np.r_[prior, inputs, measurements]
        error = states[0] - prior
        v0, v1 = measurements - (m.D[1] / m.output_scale) * states[:2, 1]
        expected = m.eta**2 * (error @ m.P @ error)
        expected += m.eta * (m.Q * 0.3**2 + m.R * v0**2) + m.Q * 0.1**2 + m.R * v1**2
        self.assertAlmostEqual(float(mhe.costs(z, p)[0]), expected)
        self.assertEqual(mhe.dimensions, (8, 4, 0))

    def test_equilibrium(self):
        for scheme in ("sequential", "hard", "soft"):
            with self.subTest(scheme=scheme):
                result = controller(scheme)(np.zeros(2), np.zeros(m.M), np.zeros(m.M))
                self.assertTrue(result["success"], result["status"])
                for key in ("X_hat", "d_hat", "X_bar", "U_bar"):
                    np.testing.assert_allclose(result[key], 0.0, atol=2e-6, rtol=0)
                self.assertLess(max(result[key] for key in ("J_e", "J_c", "J_s", "V_f")), 1e-11)
                self.assertLess(max(result["violations"].values()), 1e-8)

    def test_published_first_window(self):
        path = Path(__file__).with_name("data") / "initialization.json"
        samples = np.array(json.loads(path.read_text())["states"])
        window = m.normalized_state(samples[0]), np.zeros(m.M), m.normalized_output(samples[:-1, 1])
        sequential = controller("sequential")(*window)
        # This checks numerical solver behavior. The interval verifier proves infeasibility separately.
        self.assertFalse(sequential["success"])
        self.assertNotIn("u", sequential)
        estimate = sequential["x_hat"]
        self.assertLess(sequential["J_e"], 1e-12)
        np.testing.assert_allclose(estimate, [-0.52, -0.02], atol=1e-7, rtol=0)

        for scheme, N in (("sequential", 2), ("hard", 1), ("soft", 1)):
            with self.subTest(scheme=scheme):
                result = controller(scheme, N=N)(*window)
                self.assertTrue(result["success"], result["status"])
                self.assertLessEqual(max(result["violations"].values()), 1e-7)
                X, U = result["X_bar"], result["U_bar"]
                terminal = X[-1] @ m.P_f @ X[-1]
                self.assertLessEqual(terminal, m.c_f + 1e-7)
                self.assertAlmostEqual(result["J_c"], sum(x @ m.Q_c @ x for x in X[:-1])
                                       + m.R_c * (U @ U) + terminal)
                np.testing.assert_array_equal(result["x_hat"], result["X_hat"][-1])
                mismatch = result["x_hat"] - X[0]
                if scheme == "soft":
                    self.assertGreater(np.linalg.norm(mismatch), 0.1)
                    self.assertAlmostEqual(result["J_s"], m.lambda_s * (mismatch @ m.P_s @ mismatch))
                else:
                    np.testing.assert_allclose(mismatch, 0.0, atol=1e-7, rtol=0)
                if scheme == "hard":
                    self.assertGreater(np.linalg.norm(result["x_hat"] - estimate), 0.1)
                else:
                    np.testing.assert_allclose(result["x_hat"], estimate, atol=1e-4, rtol=0)

    def test_soft_primal_shift(self):
        soft = ShootingProblem("soft", M=2, N=2)
        estimate = np.array([[0.1, 0.2], [0.2, 0.3], [0.3, 0.4]])
        nominal = np.array([[0.2, -0.1], [0.3, -0.2], [0.4, -0.3]])
        previous = dict(X_hat=estimate, d_hat=np.array([0.1, 0.2]),
                        X_bar=nominal, U_bar=np.array([-0.1, 0.2]))
        last_input = 0.3
        guess = soft.unpack(soft.guess(np.zeros(2), [0.0, last_input], None, previous))
        np.testing.assert_array_equal(guess["X_hat"][:-1], estimate[1:])
        np.testing.assert_array_equal(guess["X_bar"][:-1], nominal[1:])
        np.testing.assert_array_equal(guess["d_hat"], [0.2, 0.0])
        terminal_input = m.K_f @ nominal[-1]
        np.testing.assert_allclose(guess["U_bar"], [0.2, terminal_input])
        np.testing.assert_allclose(guess["X_hat"][-1], np.asarray(m.f(estimate[-1], last_input, 0)).ravel())
        np.testing.assert_allclose(guess["X_bar"][-1], np.asarray(m.f(nominal[-1], terminal_input, 0)).ravel())


if __name__ == "__main__":
    unittest.main()
