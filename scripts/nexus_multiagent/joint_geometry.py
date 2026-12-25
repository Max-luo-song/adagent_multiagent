import numpy as np


def risk(p, q):
    # Separating axes of both oriented boxes.
    if p.shape[-2] == 10:

        def dense(a):
            return np.concatenate(
                [a]
                + [
                    a[..., 1:, :] * u + a[..., :-1, :] * (1 - u)
                    for u in [0.25, 0.5, 0.75]
                ],
                axis=-2,
            )

        return risk(dense(p), dense(q))
    dx, dy = p[..., 0] - q[..., 0], p[..., 1] - q[..., 1]
    c = np.abs(np.cos(p[..., 2] - q[..., 2]))
    s = np.abs(np.sin(p[..., 2] - q[..., 2]))

    def sep(a, b):
        u, v = np.cos(a[..., 2]), np.sin(a[..., 2])
        return np.maximum(
            abs(dx * u + dy * v) - 0.5 * (a[..., 5] + c * b[..., 5] + s * b[..., 6]),
            abs(dy * u - dx * v) - 0.5 * (a[..., 6] + s * b[..., 5] + c * b[..., 6]),
        )

    minimum = np.maximum(sep(p, q), sep(q, p)).min(-1)
    return (
        1e4 * np.maximum(0, 0.32 - minimum) ** 2 + 2 * np.maximum(0, 1.0 - minimum) ** 2
    )
