"""Vector arithmetic for the builders that rounds the same way on every processor.

`@`, np.dot, np.linalg.norm of a single vector and np.linalg's solvers go through OpenBLAS, which picks its routines by
processor. They round the last digit differently, and where a shape hangs on that digit the scene comes out different.
These go through NumPy's own loops instead. test_assets_portable keeps the library out of the builders."""
import math

import numpy as np


def dot(a, b):
    """a @ b, for `b` a vector or a matrix."""
    a, b = np.asarray(a), np.asarray(b)
    return np.einsum("...i,i->..." if b.ndim == 1 else "...i,ij->...j", a, b)


def norm(v):
    """The length of one vector."""
    return np.sqrt(dot(v, v))


def inverse(m):
    """The inverse of a 2 x 2 matrix."""
    (a, b), (c, d) = np.asarray(m, np.float64)
    return np.array([[d, -b], [-c, a]]) / (a * d - b * c)


def principal_axes(points):
    """The unit axes, one a row, along which `points` (n, 2 or 3), centred on their mean, spread: the widest first, by
    Jacobi's rotations of their scatter matrix."""
    k = points.shape[1]
    s, axes = dot(points.T, points).tolist(), np.eye(k).tolist()
    small = 1e-15 * sum(s[i][i] for i in range(k))
    for _ in range(30):
        i, j = max(((i, j) for i in range(k) for j in range(i + 1, k)), key=lambda at: abs(s[at[0]][at[1]]))
        if abs(s[i][j]) <= small:
            break
        half = (s[j][j] - s[i][i]) / (2.0 * s[i][j])
        t = math.copysign(1.0, half) / (abs(half) + math.sqrt(half * half + 1.0))
        cos = 1.0 / math.sqrt(t * t + 1.0)
        sin = t * cos
        for row in s:
            row[i], row[j] = cos * row[i] - sin * row[j], sin * row[i] + cos * row[j]
        s[i], s[j] = ([cos * a - sin * b for a, b in zip(s[i], s[j])], [sin * a + cos * b for a, b in zip(s[i], s[j])])
        axes[i], axes[j] = ([cos * a - sin * b for a, b in zip(axes[i], axes[j])],
                            [sin * a + cos * b for a, b in zip(axes[i], axes[j])])
    return np.array([axes[i] for i in sorted(range(k), key=lambda i: -s[i][i])])