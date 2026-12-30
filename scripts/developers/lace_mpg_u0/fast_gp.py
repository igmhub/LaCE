"""Marginal likelihood of the lace_mpg_u0 kernel with its gradient, ~10 times faster than scikit-learn's, and closed-form
leave-one-box-out residuals. Kernel: amplitude * Matern(5/2, one length per input) + noise; point = ln(amplitude, lengths, noise),
the order of scikit-learn's ``theta``."""
import numpy as np
from scipy.linalg import cho_solve, cholesky
from scipy.optimize import minimize

JITTER = 1e-10  # GaussianProcessRegressor default alpha


def covariance(point, x, gradients=False):
    amplitude, lengths, noise = np.exp(point[0]), np.exp(point[1:-1]), np.exp(point[-1])
    scaled = x / lengths
    norm = np.sum(scaled**2, axis=1)
    r = np.sqrt(5 * np.maximum(norm[:, None] + norm[None] - 2 * scaled @ scaled.T, 0))
    decay = amplitude * np.exp(-r)
    smooth = decay * (1 + r + r**2 / 3)
    full = smooth.copy()
    full.flat[:: len(x) + 1] += noise + JITTER
    return (full, smooth, decay * (1 + r) * 5 / 3, scaled, noise) if gradients else full


def objective(point, x, y):
    """-ln L (summed over the outputs) and its gradient."""
    full, smooth, common, scaled, noise = covariance(point, x, True)
    factor = cholesky(full, lower=True, check_finite=False)
    alpha = cho_solve((factor, True), y, check_finite=False)
    n, m = y.shape
    value = 0.5 * np.sum(y * alpha) + m * np.sum(np.log(np.diag(factor))) + 0.5 * n * m * np.log(2 * np.pi)
    weight = alpha @ alpha.T - m * cho_solve((factor, True), np.eye(n), check_finite=False)
    gradient = [np.sum(weight * smooth)]
    product = weight * common
    total = product.sum(1)
    for column in scaled.T:  # d k / d ln(length) = common * (difference / length)^2
        gradient.append(2 * (total @ column**2 - column @ product @ column))
    gradient.append(noise * np.trace(weight))
    return value, -0.5 * np.array(gradient)


def optimize(x, y, start, bounds):
    result = minimize(objective, start, args=(x, y), jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 300})
    return result.x, -result.fun, result.nfev


def left_out_residuals(point, x, y, groups):
    """y - prediction of every row by the GP trained without its group (same kernel)."""
    inverse = np.linalg.inv(covariance(point, x))
    alpha, out = inverse @ y, np.empty_like(y)
    for group in np.unique(groups):
        rows = np.flatnonzero(groups == group)
        out[rows] = np.linalg.solve(inverse[np.ix_(rows, rows)], alpha[rows])
    return out
