"""Focused numerical checks for the supplied certificate replay."""

import unittest
from contextlib import redirect_stdout
from decimal import Decimal, localcontext
from fractions import Fraction
from io import StringIO

import numpy as np

import model
import verification
from enclosures import jacobian_cover, partition
from intervals import Interval


class CertificateTests(unittest.TestCase):
    def test_outward_rounding(self):
        a, b = 0.1, 0.3
        x, y = Interval.point(a), Interval.point(b)
        for enclosure, exact in (
            (x + y, Fraction(a) + Fraction(b)),
            (x * y, Fraction(a) * Fraction(b)),
            (x / y, Fraction(a) / Fraction(b)),
        ):
            self.assertLessEqual(Fraction(enclosure.lo.item()), exact)
            self.assertGreaterEqual(Fraction(enclosure.hi.item()), exact)
        root = y.sqrt()
        self.assertLessEqual(Fraction(root.lo.item())**2, Fraction(b))
        self.assertGreaterEqual(Fraction(root.hi.item())**2, Fraction(b))
        with localcontext() as context:
            context.prec = 70
            exact = Decimal(-24).exp()
        enclosed = Interval.point(-24).exp()
        self.assertLessEqual(Decimal(enclosed.lo.item()), exact)
        self.assertGreaterEqual(Decimal(enclosed.hi.item()), exact)

    def test_partition_and_rk4_jacobian(self):
        inputs = partition([305.0], [317.0], [128])
        np.testing.assert_array_equal(inputs.hi[:-1], inputs.lo[1:])
        self.assertEqual(inputs.lo[0, 0], 305.0)
        self.assertEqual(inputs.hi[-1, 0], 317.0)

        p, T_c, w = model.p_ss, model.T_c_ss, 0.0
        center = np.r_[p, T_c, w]
        width = [0.001, 0.2, 0.5, 1.0]
        J = jacobian_cover(Interval(center - width, center + width))
        # Smoke test against the executable Jacobian at the midpoint. The
        # certificate itself uses interval derivatives over the whole cell.
        blocks = model.physical_step.jacobian()(p, T_c, w, np.zeros(2))
        sampled = np.hstack([block.full() for block in blocks])
        sampled = sampled * np.r_[model.S, 1., 1.] / model.S[:, None]
        self.assertTrue(np.all(J.lo <= sampled) and np.all(sampled <= J.hi))

    def test_supplied_certificates(self):
        with redirect_stdout(StringIO()):
            verification.main()

    def test_rejects_invalid_candidate(self):
        candidate = {**model.certificate, "P_z": [[-1.0, 0.0], [0.0, 1.0]]}
        with redirect_stdout(StringIO()), self.assertRaisesRegex(ValueError, "P > 0"):
            verification.verify(candidate)


if __name__ == "__main__":
    unittest.main()
