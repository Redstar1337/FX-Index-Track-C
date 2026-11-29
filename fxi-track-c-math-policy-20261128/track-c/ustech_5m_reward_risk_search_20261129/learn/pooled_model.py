"""Date-balanced direct payout ridge for the frozen geometry grid."""

from dataclasses import dataclass
from itertools import product

import numpy as np


TARGETS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40)
FIXED_STOPS = (0.05, 0.10, 0.20)
GEOMETRIES = tuple(product(TARGETS, (*FIXED_STOPS, None), (30, 60)))
SIDES = (-1, 1)
RIDGE = 0.01
ORDINARY_COLUMNS = (
    "p_price", "p_price_up_minus_down", "return5", "return15", "volatility30",
    "prior_position", "current_range_bps", "prior_range_bps", "spread_bps",
    "elapsed_sin", "elapsed_cos",
)
FEATURE_NAMES = (*ORDINARY_COLUMNS, "adr_bps", "p_move")


def geometry_basis(config_id):
    target, stop, expiry = GEOMETRIES[config_id]
    target = (target - np.mean(TARGETS)) / np.std(TARGETS)
    is_structural = float(stop is None)
    stop = 0.0 if stop is None else (stop - np.mean(FIXED_STOPS)) / np.std(FIXED_STOPS)
    horizon = (expiry - 45) / 15
    basis = np.array([
        1, target, target**2, stop, stop**2, is_structural, horizon,
        target * stop, target * is_structural, target * horizon,
        stop * horizon, is_structural * horizon,
    ])
    return np.array([np.concatenate((basis, side * basis)) for side in SIDES])


@dataclass(frozen=True)
class PayoutFit:
    mean: np.ndarray
    scale: np.ndarray
    ordinary: np.ndarray
    plus: np.ndarray
    label_counts: np.ndarray

    def context(self, raw):
        centered = np.where(np.isfinite(raw), raw - self.mean, 0.0)
        return np.column_stack((np.ones(len(raw)), centered / self.scale))

    def predict(self, context, config_id):
        """Return ordinary and augmented predictions with columns short, long."""
        basis = geometry_basis(config_id)
        return context[:, :-1] @ (self.ordinary.T @ basis.T), context @ (self.plus.T @ basis.T)

    def receipt(self):
        return {
            "features": FEATURE_NAMES,
            "feature_means": self.mean.tolist(),
            "feature_scales": self.scale.tolist(),
            "ordinary_coefficients": self.ordinary.tolist(),
            "plus_coefficients": self.plus.tolist(),
            "ridge": RIDGE,
            "labels": int(self.label_counts.sum()),
            "dates_with_labels": int(np.count_nonzero(self.label_counts)),
            "min_labels_per_supported_date": int(self.label_counts[self.label_counts > 0].min()),
            "max_labels_per_supported_date": int(self.label_counts.max()),
        }


def fit_payout(raw, eligible, day_index, status, net_bps):
    """Use the same dated labels and ordinary context for both nested models."""
    clock_counts = np.bincount(day_index, weights=eligible)
    prefix_weight = np.zeros(len(raw))
    prefix_weight[eligible] = 1 / clock_counts[day_index[eligible]]
    finite = np.isfinite(raw)
    safe_raw = np.where(finite, raw, 0.0)
    scale_weight = (finite * prefix_weight[:, None]).sum(axis=0)
    if (scale_weight == 0).any():
        missing = [field for field, support in zip(FEATURE_NAMES, scale_weight) if not support]
        raise ValueError(f"no eligible finite training values for {missing}")
    mean = (safe_raw * prefix_weight[:, None]).sum(axis=0) / scale_weight
    observed_feature = finite & eligible[:, None]
    minimum = np.where(observed_feature, raw, np.inf).min(axis=0)
    maximum = np.where(observed_feature, raw, -np.inf).max(axis=0)
    constant = minimum == maximum
    mean[constant] = minimum[constant]
    centered = np.where(finite, raw - mean, 0.0)
    scale = np.sqrt(((centered**2) * prefix_weight[:, None]).sum(axis=0) / scale_weight)
    scale[constant | (scale == 0)] = 1.0
    context = np.column_stack((np.ones(len(raw)), centered / scale))

    observed = (status == 1) | (status == 4)
    labels_per_clock = observed.sum(axis=(1, 2))
    labels_per_date = np.bincount(day_index, weights=labels_per_clock).astype(np.int64)
    n_dates = np.count_nonzero(labels_per_date)
    if not n_dates:
        raise ValueError("no observed training payouts")
    row_weight = np.zeros(len(raw))
    has_label = labels_per_clock > 0
    row_weight[has_label] = 1 / labels_per_date[day_index[has_label]]

    n_geometry_terms = geometry_basis(0).shape[1]
    n_context_terms = context.shape[1]
    n_terms = n_geometry_terms * n_context_terms
    gram = np.zeros((n_terms, n_terms))
    rhs = np.zeros((n_geometry_terms, n_context_terms))
    for config_id in range(len(GEOMETRIES)):
        for side_idx, g in enumerate(geometry_basis(config_id)):
            supported = observed[:, side_idx, config_id]
            x = context[supported]
            w = row_weight[supported]
            y = net_bps[supported, side_idx, config_id]
            canceled = status[supported, side_idx, config_id] == 1
            y = np.where(canceled, 0.0, y)
            gram += np.kron(np.outer(g, g), x.T @ (w[:, None] * x))
            rhs += np.outer(g, x.T @ (w * y))
    gram /= n_dates
    rhs = rhs.ravel() / n_dates
    penalized = np.arange(1, n_terms)
    gram[penalized, penalized] += RIDGE
    ordinary_terms = np.arange(n_terms).reshape(n_geometry_terms, n_context_terms)[:, :-1].ravel()
    ordinary = np.linalg.solve(gram[np.ix_(ordinary_terms, ordinary_terms)], rhs[ordinary_terms])
    plus = np.linalg.solve(gram, rhs)
    return PayoutFit(
        mean, scale, ordinary.reshape(n_geometry_terms, n_context_terms - 1),
        plus.reshape(n_geometry_terms, n_context_terms), labels_per_date,
    )


def choose_actions(prediction):
    """Return signed actions, with cash for ties and nonpositive maximum EV."""
    short, long = prediction.T
    return np.select(
        [(long > 0) & (long > short), (short > 0) & (short > long)],
        [1, -1],
        default=0,
    ).astype(np.int8)
