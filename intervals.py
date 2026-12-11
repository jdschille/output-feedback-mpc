"""Binary64 intervals with outward rounding for real-valued verification."""

from dataclasses import dataclass

import numpy as np


def check_arithmetic_contract():
    """Probe the NumPy arithmetic used by the verifier in the calling thread."""
    info = np.finfo(np.float64)
    if (info.bits, info.nmant, info.minexp, info.maxexp) != (64, 52, -1022, 1024):
        raise ArithmeticError("Certificate verification requires IEEE binary64.")
    # Midpoints on either side of an odd significand distinguish ties-to-even
    # from directed rounding and ties-away. Run ufuncs on arrays at runtime.
    even = np.ones(8, dtype=np.float64)
    odd = np.nextafter(even, np.inf)
    half_ulp = info.eps / 2
    if not (np.all(even + half_ulp == even)
            and np.all(odd + half_ulp == np.nextafter(odd, np.inf))
            and np.all(-even - half_ulp == -even)):
        raise ArithmeticError("Certificate verification requires round-to-nearest, ties-to-even.")
    tiny = np.full(8, info.tiny)
    half = tiny * 0.5
    with np.errstate(under="ignore"):
        smallest = np.nextafter(np.zeros(8), 1.0)
    if not (np.all(half > 0) and np.all(half + half == tiny)
            and np.all(smallest > 0) and np.all(smallest + smallest > smallest)):
        raise ArithmeticError("Certificate verification requires gradual underflow.")


check_arithmetic_contract()


def _binary64(x):
    """Accept doubles and small exact integers, without lossy coercion."""
    if isinstance(x, (list, tuple)):
        # Check each element before NumPy can promote a mixed sequence.
        return np.asarray([_binary64(item) for item in x], dtype=np.float64)
    if isinstance(x, np.ma.MaskedArray):
        raise TypeError("Masked interval endpoints are unsupported.")
    values = np.asarray(x)
    if values.dtype == np.float64:
        return values
    if values.dtype.kind in "iu" and np.all(values <= 2**53) and np.all(values >= -2**53):
        return values.astype(np.float64)
    raise TypeError("Expected binary64 or integers in [-2**53, 2**53].")


def down(x):
    return np.nextafter(_binary64(x), -np.inf)


def up(x):
    return np.nextafter(_binary64(x), np.inf)


@dataclass(frozen=True)
class Interval:
    """Closed intervals with equal-shaped, finite binary64 endpoints.

    Operations assume round-to-nearest IEEE binary64 with gradual underflow.
    Each primitive operation is expanded by one representable number.
    """

    lo: np.ndarray
    hi: np.ndarray
    __array_priority__ = 1000

    def __post_init__(self):
        lo, hi = _binary64(self.lo), _binary64(self.hi)
        if lo.shape != hi.shape or not np.all(np.isfinite(lo) & np.isfinite(hi) & (lo <= hi)):
            raise ValueError("Interval endpoints must have equal shape, be finite and ordered.")
        # Own both arrays so mutation of caller-owned inputs cannot invalidate the check.
        for name, endpoint in (("lo", lo), ("hi", hi)):
            owned = endpoint.copy()
            owned.flags.writeable = False
            object.__setattr__(self, name, owned)

    @classmethod
    def point(cls, x):
        values = _binary64(x)
        return cls(values, values)

    def __getitem__(self, key):
        return Interval(self.lo[key], self.hi[key])

    def __neg__(self):
        return Interval(-self.hi, -self.lo)

    def __add__(self, other):
        other = as_interval(other)
        return Interval(down(self.lo + other.lo), up(self.hi + other.hi))

    __radd__ = __add__

    def __sub__(self, other):
        return self + (-as_interval(other))

    def __rsub__(self, other):
        return as_interval(other) - self

    def __mul__(self, other):
        other = as_interval(other)
        products = (self.lo * other.lo, self.lo * other.hi,
                    self.hi * other.lo, self.hi * other.hi)
        return Interval(down(np.minimum.reduce(products)), up(np.maximum.reduce(products)))

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = as_interval(other)
        if np.any((other.lo <= 0) & (other.hi >= 0)):
            raise ValueError("An interval divisor contains zero.")
        reciprocal = Interval(down(1.0 / other.hi), up(1.0 / other.lo))
        return self * reciprocal

    def __rtruediv__(self, other):
        return as_interval(other) / self

    def square(self):
        min_abs = np.maximum(0.0, np.maximum(self.lo, -self.hi))
        max_abs = np.maximum(-self.lo, self.hi)
        return Interval(np.maximum(0.0, down(min_abs * min_abs)), up(max_abs * max_abs))

    def sqrt(self):
        if np.any(self.lo < 0):
            raise ValueError("A square root interval extends below zero.")
        lower = np.maximum(0.0, down(np.sqrt(self.lo)))
        upper = up(np.sqrt(self.hi))
        # Confirm both endpoints by squaring. The sqrt implementation only
        # proposes endpoints and does not have to supply a rounding bound.
        lower = np.where(up(lower * lower) <= self.lo, lower, 0.0)
        upper = np.where(down(upper * upper) < self.hi, up(upper), upper)
        if np.any((self.hi > 0) & (down(upper * upper) < self.hi)):
            raise ArithmeticError("Could not verify an upper square-root endpoint.")
        return Interval(lower, np.where(self.hi == 0, 0.0, upper))

    def exp(self):
        """Enclose exp without assuming a rounding bound for system libm exp."""
        endpoints = Interval.point(np.stack((self.lo, self.hi))) * (1.0 / 32.0)
        if np.any((endpoints.lo < -1) | (endpoints.hi > 1)):
            raise ValueError("Validated exponential requires arguments in [-32, 32].")
        # For |t| <= 1, degree-18 Taylor remainder is at most e/19! < 3e-17.
        polynomial = Interval.point(1.0)
        for denominator in range(18, 0, -1):
            polynomial = 1.0 + endpoints * polynomial / denominator
        power = polynomial + Interval(np.asarray(-3e-17), np.asarray(3e-17))
        for _ in range(5):
            power = power.square()
        return Interval(power.lo[0], power.hi[1])

    def transpose(self):
        """Swap the final two axes of a batch of matrices."""
        return Interval(self.lo.swapaxes(-1, -2), self.hi.swapaxes(-1, -2))


def as_interval(value):
    return value if isinstance(value, Interval) else Interval.point(value)


def stack(values, axis=-1):
    return Interval(np.stack([v.lo for v in values], axis=axis),
                    np.stack([v.hi for v in values], axis=axis))


def matmul(left, right):
    """Interval matrix product with optional leading batch axes."""
    if left.lo.ndim < 2 or right.lo.ndim < 2 or left.lo.shape[-1] != right.lo.shape[-2]:
        raise ValueError("Incompatible interval matrix dimensions.")
    terms = [left[..., :, k, None] * right[..., None, k, :]
             for k in range(left.lo.shape[-1])]
    result = terms[0]
    for term in terms[1:]:
        result = result + term
    return result


def pd_pivots(matrix, *, margin=0.0):
    """Lower bounds on interval LDL pivots after subtracting margin times I.

    A batch member with a failed pivot receives -inf for later pivots.
    The input encloses a symmetric family and its lower triangle is used.
    """
    size = matrix.lo.shape[-1]
    matrix = matrix - margin * np.eye(size)
    entries = [[matrix[..., i, j] for j in range(i + 1)] for i in range(size)]
    pivots = []
    valid = np.ones(matrix.lo.shape[:-2], dtype=bool)
    for k in range(size):
        pivot = entries[k][k]
        pivots.append(np.where(valid, pivot.lo, -np.inf))
        valid = valid & (pivot.lo > 0) & np.isfinite(pivot.hi)
        safe_pivot = Interval(np.where(valid, pivot.lo, 1.0), np.where(valid, pivot.hi, 1.0))
        for i in range(k + 1, size):
            multiplier = entries[i][k] / safe_pivot
            for j in range(k + 1, i + 1):
                entries[i][j] = entries[i][j] - multiplier * entries[j][k]
    return np.stack(pivots, axis=-1)


def pd_margin(matrix, upper, iterations=25):
    """Find a certified lower eigenvalue bound in [0, upper] by LDL tests."""
    if not np.all(pd_pivots(matrix) > 0):
        return None
    lower = 0.0
    for _ in range(iterations):
        midpoint = (lower + upper) / 2
        if np.all(pd_pivots(matrix, margin=midpoint) > 0):
            lower = midpoint
        else:
            upper = midpoint
    return lower
