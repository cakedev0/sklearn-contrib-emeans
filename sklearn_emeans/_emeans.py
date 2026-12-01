"""E-means clustering."""

# SPDX-License-Identifier: BSD-3-Clause

import ctypes
import itertools
import math
import os
import re
import warnings
from functools import cache, partial
from numbers import Integral, Real

import numpy as np
import scipy.sparse as sp
from joblib import cpu_count
from sklearn import get_config
from sklearn.base import (
    BaseEstimator,
    ClassNamePrefixFeaturesOutMixin,
    ClusterMixin,
    TransformerMixin,
)
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.utils import check_array, check_random_state
from sklearn.utils.extmath import row_norms
from sklearn.utils.validation import check_is_fitted, validate_data
from threadpoolctl import ThreadpoolController

from sklearn_emeans import _array_api
from sklearn_emeans._kernels import (
    _all_finite,
    _chunk_size,
    _emeans_steps,
    _emeans_steps_sparse,
    _emeans_steps_two_level,
    _labels_inertia,
    _labels_inertia_sparse,
    _labels_inertia_two_level,
    _omp_max_threads,
    _shuffle,
)
from sklearn_emeans._kmeans_parallel import _kmeans_parallel
from sklearn_emeans._kmeans_plusplus import _kmeans_plusplus

# The constants below are the ones of the reference implementation
# (faiss/contrib/e_means/base.py), which differ slightly from the paper.

# Ratio between the last and the first step size of the cosine schedule.
_MIN_STEP_SIZE_FACTOR = 0.1

# Dead clusters are revived every `_REVIVAL_PERIOD` steps.
_REVIVAL_PERIOD = 5

# `revival` of the reference implementation before faiss#5915: a cluster is
# dead when its EMA weight is below this fraction of the mean EMA weight.
_DEAD_CLUSTER_THRESHOLD = 0.1

# revival="cost-based": a cluster is cheap to remove when the EMA of its removal
# cost is below this fraction of the median over the clusters.
_REMOVAL_COST_THRESHOLD = 0.3

# revival="cost-based": variance of a half-normal distribution, relative to the
# normal one. A half of a split cluster keeps this fraction of the variance of
# the cluster along its axis.
_HALF_NORMAL_VARIANCE = 1 - 2 / math.pi

# revival="cost-based": squared mean of a half-normal distribution, relative to
# the variance of the normal one. Splitting a cluster along its axis lowers its
# inertia by this fraction of its variance along the axis.
_SPLIT_GAIN = 2 / math.pi

# revival="cost-based": number of rows that a cluster could get over the memory
# of its statistics without them showing it.
_UNSEEN_ROWS = 1

# Relative perturbation of the two halves of a split donor center.
_SPLIT_EPSILON = 1e-4

# Initial EMA weight of each center. Tiny, so that the first batch moves the
# centers to the mean of their rows.
_INIT_WEIGHT = 2.0**-16

# The reference implementation turns the revival of the dead clusters off for
# n_features <= 2, where it was found to hurt the held-out inertia.
_NO_REVIVAL_MAX_FEATURES = 2

# The "quality" batch law (8x smaller batches) is used for n_features <= 16,
# where more steps help more, and the "throughput" law otherwise.
_QUALITY_BATCH_MAX_FEATURES = 16

# Batch law: batch_size = c * n_clusters**a_k * n_samples**a_n * n_epochs**a_t,
# stored as (c, a_k, a_n, a_t).
_BATCH_LAWS = {
    "throughput": (0.035134, 0.134749, 0.876473, 0.813344),
    "quality": (0.00439175, 0.134749, 0.876473, 0.813344),
}

# Two-level assignment: the batch size is also at most
# max(_TWO_LEVEL_MIN_BATCH_SIZE, _TWO_LEVEL_BATCH_ROWS_PER_CLUSTER * n_clusters).
# Part of the time of a step doesn't depend on its batch, and grows with the
# number of clusters (the update of the cells is the largest piece): with
# smaller batches, the fit spends its time there and the inertia is not lower.
_TWO_LEVEL_MIN_BATCH_SIZE = 200_000
_TWO_LEVEL_BATCH_ROWS_PER_CLUSTER = 4

# Step law: step_size = c * n_clusters**a_k * batch_size**a_b * n_samples**a_n
# * n_epochs**a_t, stored as (c, a_k, a_b, a_n, a_t).
_STEP_LAW = (0.8244, -0.4617, 0.9003, -0.4498, -0.1057)

# Two-level assignment (`assignment="two-level"`). A sample probes at most
# `_TWO_LEVEL_MAX_PROBES` cells: its nearest one, and the ones whose distance
# to the sample is at most `_TWO_LEVEL_RATIO` times the distance of the nearest
# one, in the steps and in the pass that computes `labels_`.
_TWO_LEVEL_MAX_PROBES = 16
_TWO_LEVEL_RATIO = 1.2

# Number of epochs of the e-means of the initial centers that gives the
# initial cells.
_TWO_LEVEL_CELLS_N_EPOCHS = 10

# Below this number of clusters, the two-level assignment is not faster than
# the exact one, which is used instead.
_TWO_LEVEL_MIN_CLUSTERS = 1024

_CHUNK_SIZE = _chunk_size()

_THREADPOOL_CONTROLLER = None
_N_CPUS = None


def _threadpool_controller():
    # Creating a ThreadpoolController inspects the loaded libraries, which is
    # slow: do it once.
    global _THREADPOOL_CONTROLLER
    if _THREADPOOL_CONTROLLER is None:
        _THREADPOOL_CONTROLLER = ThreadpoolController()
    return _THREADPOOL_CONTROLLER


@cache
def _openblas_max_threads():
    """Smallest compiled thread limit of the loaded OpenBLAS, None without it.

    This is the `MAX_THREADS` of `openblas_get_config()`, 64 for the OpenBLAS of
    the SciPy wheels. It doesn't change with `OPENBLAS_NUM_THREADS` or
    threadpoolctl.
    """
    limits = []
    for controller in _threadpool_controller().lib_controllers:
        if controller.internal_api != "openblas":
            continue
        # The symbols of the OpenBLAS of the NumPy and SciPy wheels have a
        # prefix and a suffix.
        for prefix in ("", "scipy_"):
            for suffix in ("", "64_", "_64"):
                get_config = getattr(
                    controller.dynlib, f"{prefix}openblas_get_config{suffix}", None
                )
                if get_config is None:
                    continue
                get_config.restype = ctypes.c_char_p
                match = re.search(rb"MAX_THREADS=(\d+)", get_config() or b"")
                if match is not None:
                    limits.append(int(match.group(1)))
    return min(limits, default=None)


def _openmp_effective_n_threads(blas=True):
    """Number of OpenMP threads, as in scikit-learn.

    `omp_get_max_threads()` if `OMP_NUM_THREADS` is set, otherwise bounded by
    the number of physical cores (taking cgroups quotas into account).

    If `blas` is true, the threads call BLAS: their number is also bounded by
    the compiled thread limit of OpenBLAS. OpenBLAS up to 0.3.34 can crash when
    more threads than this limit call it at the same time, even with one BLAS
    thread each: https://github.com/OpenMathLib/OpenBLAS/issues/5958.
    """
    global _N_CPUS
    if os.getenv("OMP_NUM_THREADS"):
        n_threads = _omp_max_threads()
    else:
        if _N_CPUS is None:
            _N_CPUS = cpu_count(only_physical_cores=True)
        n_threads = max(1, min(_omp_max_threads(), _N_CPUS))
    if blas:
        try:
            openblas_max_threads = _openblas_max_threads()
        except Exception:
            openblas_max_threads = None
        if openblas_max_threads:
            n_threads = min(n_threads, openblas_max_threads)
    return n_threads


def _validate_data(estimator, X, reset=True):
    """`validate_data` for the NumPy and SciPy inputs of `EMeans`.

    scikit-learn checks that a dense X is finite with a sum on one thread,
    which takes 11 s for 500M samples with 96 features. The check is done in
    parallel here, and the one of scikit-learn only runs to raise its error.
    """
    kwargs = dict(
        accept_sparse="csr",
        dtype=[np.float64, np.float32],
        order="C",
        accept_large_sparse=False,
        reset=reset,
    )
    if sp.issparse(X) or get_config()["assume_finite"]:
        return validate_data(estimator, X, **kwargs)
    X_valid = validate_data(estimator, X, ensure_all_finite=False, **kwargs)
    if not _all_finite(X_valid, _openmp_effective_n_threads(blas=False)):
        validate_data(estimator, X, **kwargs)
    return X_valid


def _permutation(random_state, n_samples):
    """`random_state.permutation(n_samples)`, with the dtype intp.

    Same permutation and same state of `random_state` after the call, about
    twice as fast with 100M samples or more: see `_shuffle`.
    """
    bit_generator = getattr(random_state, "_bit_generator", None)
    if type(random_state) is np.random.RandomState and bit_generator is not None:
        permutation = np.arange(n_samples, dtype=np.intp)
        with bit_generator.lock:
            if _shuffle(bit_generator.capsule, permutation):
                return permutation
    # RandomState gives C longs, which are 32-bit on Windows with NumPy 1.
    return random_state.permutation(n_samples).astype(np.intp, copy=False)


def _labels_inertia_threadpool_limit(X, centers, n_threads):
    """Labels and inertia of X, with sequential BLAS inside the OpenMP loop."""
    labels = np.empty(X.shape[0], dtype=np.int32)
    labels_inertia = _labels_inertia_sparse if sp.issparse(X) else _labels_inertia
    with _threadpool_controller().limit(limits=1, user_api="blas"):
        inertia = labels_inertia(X, centers, labels, n_threads)
    return labels, inertia


def _round_power_of_two(value):
    """Round a positive value to the nearest power of two."""
    if value <= 1:
        return 1
    low = 2 ** math.floor(math.log2(value))
    return low if value / low < 2 * low / value else 2 * low


def _resolve_batch_size(n_samples, n_clusters, n_features, n_epochs, two_level=False):
    """Batch size given by the fitted batch law.

    With the two-level assignment, the batch of the law is the upper bound of
    a batch size that only depends on the number of clusters.
    """
    if n_features <= _QUALITY_BATCH_MAX_FEATURES:
        law = "quality"
        max_batch_size = n_samples // 2
    else:
        law = "throughput"
        max_batch_size = _round_power_of_two(n_samples / 2)
    c, a_k, a_n, a_t = _BATCH_LAWS[law]
    batch_size = _round_power_of_two(
        c * n_clusters**a_k * n_samples**a_n * n_epochs**a_t
    )
    if two_level:
        batch_size = min(
            batch_size,
            max(
                _TWO_LEVEL_MIN_BATCH_SIZE,
                _TWO_LEVEL_BATCH_ROWS_PER_CLUSTER * n_clusters,
            ),
        )
    return max(1, min(batch_size, max_batch_size, n_samples))


def _resolve_initial_step_size(n_samples, n_clusters, n_epochs, batch_size):
    """Initial EMA step size given by the fitted step law."""
    c, a_k, a_b, a_n, a_t = _STEP_LAW
    step_size = c * n_clusters**a_k * batch_size**a_b * n_samples**a_n * n_epochs**a_t
    return min(max(step_size, 1e-4), 1.0)


def _epochs_n_rows(n_samples, n_epochs):
    """Number of rows seen in each epoch.

    A fractional epoch only sees a prefix of its permutation. It comes before
    the last epoch, which is always complete since the final centers are the
    means of its assignments.
    """
    n_full = math.floor(n_epochs)
    remainder = round((n_epochs - n_full) * n_samples)
    if n_full == 0:
        return [max(remainder, 1)]
    return [n_samples] * (n_full - 1) + ([remainder] if remainder else []) + [n_samples]


def _scheduled_step_size(initial_step_size, step, n_steps):
    """Cosine annealing from `initial_step_size` to a tenth of it."""
    cosine = 0.5 * (1.0 + math.cos(math.pi * step / n_steps))
    return initial_step_size * (
        _MIN_STEP_SIZE_FACTOR + (1.0 - _MIN_STEP_SIZE_FACTOR) * cosine
    )


def _init_cells(centers, random_state):
    """Initial cells of the two-level assignment.

    The `round(sqrt(n_clusters))` coarse centers are an e-means of the
    centers, with the exact assignment. Returns the coarse centers and the
    cell of each center.
    """
    n_cells = max(1, round(math.sqrt(centers.shape[0])))
    coarse = EMeans(
        n_clusters=n_cells,
        n_epochs=_TWO_LEVEL_CELLS_N_EPOCHS,
        random_state=random_state,
    ).fit(centers)
    return coarse.cluster_centers_, coarse.labels_


def _revive_dead_clusters(
    centers,
    weight_ema,
    random_state,
    threshold=_DEAD_CLUSTER_THRESHOLD,
    cell_of_center=None,
):
    """Split heavy clusters to replace the dead ones, inplace.

    A cluster is dead when its EMA weight is below `threshold` times the mean
    EMA weight. Each dead cluster takes half of a donor cluster, drawn without
    replacement with a probability proportional to its EMA weight. The donor
    center is split into two centers moved by a tiny relative offset in
    opposite directions, and its EMA weight is shared between them. With the
    two-level assignment, the dead cluster also goes to the cell of its donor
    in `cell_of_center`.

    Returns the number of revived clusters.
    """
    indices = _revival_indices(weight_ema, random_state, threshold)
    if indices is None:
        return 0
    dead_indices, donor_indices = indices
    centers[dead_indices], centers[donor_indices] = _split_centers(
        centers[donor_indices]
    )
    weight_ema[donor_indices] /= 2
    weight_ema[dead_indices] = weight_ema[donor_indices]
    if cell_of_center is not None:
        cell_of_center[dead_indices] = cell_of_center[donor_indices]
    return len(dead_indices)


def _revival_indices(weight_ema, random_state, threshold=_DEAD_CLUSTER_THRESHOLD):
    """Indices of the dead clusters to revive and of their donors, or None."""
    dead = weight_ema < threshold * weight_ema.mean()
    donors = ~dead & (weight_ema > 0)
    n_revived = min(np.count_nonzero(dead), np.count_nonzero(donors))
    if n_revived == 0:
        return None

    # Gumbel top-k trick: the n_revived largest log(w) + Gumbel noise are a
    # sample without replacement with probabilities proportional to w.
    uniform = np.maximum(random_state.uniform(size=len(weight_ema)), 1e-300)
    keys = np.full(len(weight_ema), -np.inf)
    keys[donors] = np.log(weight_ema[donors]) - np.log(-np.log(uniform[donors]))
    donor_indices = np.argsort(keys)[::-1][:n_revived]
    dead_indices = np.flatnonzero(dead)[:n_revived]
    return dead_indices, donor_indices


def _split_centers(donor_centers):
    """The two halves of each donor center: for the dead cluster and the donor."""
    offset = np.full(donor_centers.shape[1], _SPLIT_EPSILON, dtype=donor_centers.dtype)
    offset[1::2] *= -1
    dead_centers = donor_centers * (1 + offset)
    donor_centers = donor_centers * (1 - offset)
    # A null center would give two identical halves.
    _separate_identical_halves(dead_centers, donor_centers)
    return dead_centers, donor_centers


def _separate_identical_halves(dead_centers, donor_centers):
    """Move the dead centers equal to their donor along the first feature."""
    same = (dead_centers == donor_centers).all(axis=1)
    if same.any():
        dead_centers[same, 0] = np.nextafter(
            dead_centers[same, 0], donor_centers.dtype.type(np.inf)
        )


def _revive_cheap_clusters(
    centers,
    weight_ema,
    removal_cost,
    axis_sums,
    axes,
    epoch_sums=None,
    epoch_counts=None,
    cell_of_center=None,
    unseen_rows=None,
):
    """Move the clusters that are cheap to remove to split the longest ones.

    The revival of `revival="cost-based"`, inplace. `removal_cost`,
    `axis_sums` and `axes` are the statistics that the steps keep for it, see
    `_removal_update` in `_kernels.pyx`.

    A cluster is cheap when its removal cost is null, or below
    `_REMOVAL_COST_THRESHOLD` times the median one. With `unseen_rows` (see
    `_unseen_rows`), this test is on an upper bound of the removal costs,
    which counts the rows that a cluster could get without its statistics
    showing it: see `_removal_cost_bounds`. The cheap clusters, the
    cheapest first, each take half of a donor: the other clusters, the one
    with the largest norm of the axis sums first. A cheap cluster only moves
    when the split of its donor is estimated to lower the inertia by at least
    its removal cost: `_SPLIT_GAIN` times the norm of the axis sums of the
    donor. The two halves of a donor
    are at its center -/+ s u, where u is its axis and s the mean of a
    half-normal distribution that has the variance of the cluster along its
    axis, estimated as ||U|| / N. They share its weight and its statistics,
    and their axis sums are scaled by `_HALF_NORMAL_VARIANCE`, the variance
    that is left along the axis in each half. With the two-level assignment,
    the cheap cluster also goes to the cell of its donor in `cell_of_center`.

    In the last epoch, `epoch_sums` and `epoch_counts` are given: the two
    halves forget the rows of the epoch that they got before the split, so
    that their final centers are the means of the rows they got after it.

    Returns the number of revived clusters.
    """
    bounds = None
    if unseen_rows is not None:
        unseen = _unseen_clusters(removal_cost, weight_ema)
        bounds = _removal_cost_bounds(
            removal_cost,
            weight_ema,
            unseen,
            _nearest_center_squared_distances(centers, unseen),
            unseen_rows,
        )
    indices = _cost_based_revival_indices(
        removal_cost, weight_ema, np.linalg.norm(axis_sums, axis=1), bounds
    )
    if indices is None:
        return 0
    cheap_indices, donor_indices = indices
    _split_donors(
        centers,
        weight_ema,
        removal_cost,
        axis_sums,
        axes,
        cheap_indices,
        donor_indices,
    )
    if epoch_sums is not None:
        for stats in (epoch_sums, epoch_counts):
            stats[cheap_indices] = 0
            stats[donor_indices] = 0
    if cell_of_center is not None:
        cell_of_center[cheap_indices] = cell_of_center[donor_indices]
    return len(cheap_indices)


def _split_donors(
    centers, weight_ema, removal_cost, axis_sums, axes, cheap_indices, donor_indices
):
    """Give half of each donor to a cheap cluster, inplace.

    See `_revive_cheap_clusters`.
    """
    norms = np.linalg.norm(axis_sums[donor_indices], axis=1)
    with np.errstate(over="ignore", invalid="ignore"):
        spread = np.sqrt(2 * norms / (np.pi * weight_ema[donor_indices]))
    spread[~np.isfinite(spread)] = 0
    offsets = spread[:, None] * axes[donor_indices]
    donor_centers = centers[donor_indices].astype(np.float64)
    cheap_centers = (donor_centers + offsets).astype(centers.dtype)
    donor_centers = (donor_centers - offsets).astype(centers.dtype)
    # A null offset would give two identical halves.
    _separate_identical_halves(cheap_centers, donor_centers)
    centers[cheap_indices] = cheap_centers
    centers[donor_indices] = donor_centers

    for stats in (weight_ema, removal_cost, axis_sums):
        stats[donor_indices] /= 2
    # This differs from the reference implementation, where the halves keep
    # the variance of the whole cluster along its axis. They then stay among
    # the longest clusters and are split again with the same offset, before
    # their axis sums follow their own rows. On heavy-tailed data (KDD Cup 99,
    # Shuttle), this leaves many centers far from all the samples.
    axis_sums[donor_indices] *= _HALF_NORMAL_VARIANCE
    for stats in (weight_ema, removal_cost, axis_sums):
        stats[cheap_indices] = stats[donor_indices]
    axes[cheap_indices] = axes[donor_indices]


def _with_revival_steps(revive, first_step, revival_period, unseen_rows):
    """`revive` without argument, called with the unseen rows of its steps.

    The first call is after `first_step` steps of the fit, the next ones every
    `revival_period` steps. `unseen_rows(n_steps_done)` is `_unseen_rows`.
    """
    n_steps_done = itertools.count(first_step, revival_period)

    def wrapper():
        return revive(unseen_rows=unseen_rows(next(n_steps_done)))

    return wrapper


def _without_call(function, skipped):
    """`function` with no argument, whose call number `skipped` does nothing.

    The calls are counted from 1.
    """
    calls = itertools.count(1)

    def wrapper():
        if next(calls) != skipped:
            function()

    return wrapper


def _nearest_center_squared_distances(centers, indices):
    """Squared distance of the centers `indices` to their nearest other center.

    inf with a single center.
    """
    if len(indices) == 0:
        return np.empty(0)
    centers = centers.astype(np.float64)
    squared_norms = np.einsum("ij,ij->i", centers, centers)
    distances = (
        squared_norms[indices, None]
        - 2 * centers[indices] @ centers.T
        + squared_norms[None, :]
    )
    distances[np.arange(len(indices)), indices] = np.inf
    return np.maximum(distances.min(axis=1, initial=np.inf), 0)


def _unseen_clusters(removal_cost, weight_ema):
    """Indices of the clusters whose statistics give no gap per row.

    They never got a row, or only rows as close to another center (a
    duplicated center).
    """
    return np.flatnonzero((removal_cost <= 0) | (weight_ema <= 0))


def _unseen_rows(n_steps_done, initial_step_size, n_steps, n_epoch_steps):
    """Rows per batch that a cluster could get without its statistics showing it.

    The removal cost and the weight of a cluster are EMAs over the batches,
    with the step size of the centers: they remember about
    `(2 - step_size) / step_size` batches. A cluster could get `_UNSEEN_ROWS`
    rows over this number of batches with a weight close to zero.

    Returns this number of rows per batch, then the one of the clusters that
    got no row since the start of the fit: `_UNSEEN_ROWS` over the
    `n_steps_done` batches so far, and none after a pass over the data
    (`n_epoch_steps` batches).
    """
    step_size = _scheduled_step_size(initial_step_size, n_steps_done - 1, n_steps)
    memory = min(n_steps_done, (2 - step_size) / step_size)
    without_row = _UNSEEN_ROWS / n_steps_done if n_steps_done < n_epoch_steps else 0.0
    return _UNSEEN_ROWS / memory, without_row


def _removal_cost_bounds(removal_cost, weight_ema, unseen, unseen_gaps, unseen_rows):
    """Upper bounds of the removal costs, for clusters that get few rows.

    A cluster that gets less than a row over the memory of its statistics has
    a removal cost close to zero most of the time, although its rows can be
    far from all the other centers. The ratio of its removal cost to its
    weight, its mean gap per row, does not have this problem. The bound is
    this gap times the weight of the cluster, or the rows it could get
    without its weight showing it if there are more: see `_unseen_rows`.

    The `unseen` clusters have no gap per row. `unseen_gaps` stands for it:
    the squared distance of their center to the nearest other center, the gap
    of a row at their center.
    """
    rows_floor, rows_without_row = unseen_rows
    seen = np.ones(len(removal_cost), dtype=bool)
    seen[unseen] = False
    gaps = np.empty(len(removal_cost))
    gaps[seen] = removal_cost[seen] / weight_ema[seen]
    gaps[unseen] = unseen_gaps
    rows = np.maximum(weight_ema, rows_floor)
    rows[unseen] = rows_without_row
    with np.errstate(invalid="ignore"):
        bounds = gaps * rows
    # inf * 0: a single cluster, which has no other center.
    bounds[np.isnan(bounds)] = np.inf
    return bounds


def _cost_based_revival_indices(removal_cost, weight_ema, axis_norms, bounds=None):
    """Indices of the cheap clusters to move and of their donors, or None.

    `axis_norms` are the norms of the axis sums of the clusters. `bounds` are
    the upper bounds of the removal costs that say which clusters are cheap,
    the removal costs themselves if None.
    """
    if bounds is None:
        bounds = removal_cost
        median = np.median(removal_cost)
    else:
        # Not the clusters without row, whose bounds decrease with the
        # number of steps: many of them would make all the others cheap.
        with_rows = removal_cost > 0
        median = np.median(bounds[with_rows]) if with_rows.any() else 0.0
    cheap = (bounds <= 0) | (bounds < _REMOVAL_COST_THRESHOLD * median)
    cheap_indices = np.flatnonzero(cheap)
    # A donor has rows to share: not a cluster that never got one.
    donor_indices = np.flatnonzero(~cheap & (weight_ema > 0) & (removal_cost > 0))
    n_revived = min(len(cheap_indices), len(donor_indices))
    cheap_indices = cheap_indices[
        np.argsort(removal_cost[cheap_indices], kind="stable")
    ][:n_revived]
    donor_indices = donor_indices[
        np.argsort(-axis_norms[donor_indices], kind="stable")
    ][:n_revived]
    # The two halves of a donor are at -/+ s of its center along its axis,
    # which lowers the inertia of its rows by s^2 each: `_SPLIT_GAIN` times
    # the norm of its axis sums, in the unit of the removal costs.
    worth_it = _SPLIT_GAIN * axis_norms[donor_indices] >= removal_cost[cheap_indices]
    if not worth_it.any():
        return None
    return cheap_indices[worth_it], donor_indices[worth_it]


class EMeans(
    ClassNamePrefixFeaturesOutMixin, TransformerMixin, ClusterMixin, BaseEstimator
):
    """E-means clustering.

    E-means is a mini-batch variant of K-means where each center is an
    exponential moving average (EMA) of the samples assigned to it. The EMA
    step size decreases along a cosine schedule, and clusters that are cheap
    to remove are revived by splitting other ones (see `revival`). It
    typically gets close to the inertia of :class:`~sklearn.cluster.KMeans` in
    a few passes over the data (epochs) instead of tens of iterations.

    The batch size and the initial step size are given by scaling laws fitted
    by the authors, as functions of the number of samples, of clusters and of
    epochs, so that the number of epochs is the only parameter to choose.

    The input can be dense or a sparse CSR matrix, in float32 or float64.

    With `sklearn.set_config(array_api_dispatch=True)`, dense array API inputs
    (PyTorch tensors, CuPy arrays...) are fitted on their device, e.g. a GPU,
    and the fitted attributes are arrays of the same library on that device.

    Parameters
    ----------
    n_clusters : int, default=8
        The number of clusters to form as well as the number of
        centroids to generate.

    init : {'random', 'k-means++', 'k-means||'}, callable or array-like of \
            shape (n_clusters, n_features), default='random'
        Method for initialization:

        'random': choose `n_clusters` observations (rows) at random from data
        for the initial centroids.

        'k-means++': greedy k-means++, as in
        :func:`sklearn.cluster.kmeans_plusplus`. Mostly for experimenting:
        'k-means||' gives a similar inertia much faster.

        'k-means||': scalable k-means++ [2]_. A few rounds sample candidates
        with probabilities proportional to their squared distance to the
        candidates so far, then a weighted k-means++ on the candidates gives
        the initial centroids. It costs about as much as 2 to 3 epochs.

        If an array is passed, it should be of shape (n_clusters, n_features)
        and gives the initial centers.

        If a callable is passed, it should take arguments X, n_clusters and a
        random state and return an initialization.

    n_epochs : float, default=5
        Number of passes over the data. Fractional values are supported: when
        `n_epochs > 1`, the fractional pass comes before the last epoch, which
        is always a full pass.

    revival : 'cost-based' or float in [0, 0.5], default='cost-based'
        How clusters are revived during the fit:

        'cost-based': every 5 steps, a cluster is replaced by half of another
        one when it is cheap to remove: its removal cost is null, or below
        0.3 times the median one. The removal cost of a cluster is how much
        the inertia would grow if its samples went to their second nearest
        center instead. The steps estimate it, and they also follow the
        direction in which each cluster is the longest: the clusters that are
        split are the longest ones, and they are split along this direction.
        A cheap cluster is only moved when the split it is moved to is
        estimated to lower the inertia by at least its removal cost. A
        cluster that gets a sample every few mini-batches only is not cheap
        when its samples are far from the other centers, although its
        removal cost is close to zero between two of its samples.
        A cluster split during the last epoch ends at the mean of the samples
        it got after its last split. This revival also applies when
        `n_features <= 2`. It is the default one of the reference
        implementation since `pull request 5915 of faiss
        <https://github.com/facebookresearch/faiss/pull/5915>`_, with five
        differences: the samples of the last epoch are not reassigned, there
        is no revival after the last step, the two halves of a split
        cluster are not as long as the cluster was, so that they are not
        split again right away, a cheap cluster stays in place when
        removing it costs more than the split gains, and the clusters that
        get few samples per mini-batch are not cheap from their removal cost
        alone: the reference removes the small clusters that are far from
        the others. With
        `assignment='two-level'`,
        the second nearest center of a sample is the one of the centers it is
        compared to. For a sample that is compared to a single center, the
        center of its second nearest cell stands for it.

        If a float, every 5 steps, a cluster is dead when its weight (an
        exponential moving average of the number of samples it gets per
        batch) is below `revival` times the mean weight of the clusters. Each
        dead cluster is replaced by half of a cluster drawn with a probability
        proportional to its weight. 0 turns the revival off. This revival is
        always off when `n_features <= 2`.

        0.1 was the default before 'cost-based', in the reference
        implementation too. It is a good choice to get clusters of
        homogeneous sizes, but it keeps
        removing the clusters that have less than about a tenth of the mean
        cluster size. When the data really has small clusters (e.g. groups of
        outliers in heavy-tailed data), the fit can then end far from the
        best clustering, whatever the number of epochs.

        .. versionchanged:: 0.6
            The default changed from 0.1 to 'cost-based', which now also
            supports array API inputs. `revival='greedy'` was removed: it
            now gives a warning and is the same as 'cost-based'.

        .. warning::
            'cost-based' is experimental: its algorithm may change from one
            version to the next, and its results with it.

    assignment : {'exact', 'two-level'}, default='exact'
        How the samples are assigned to their center during the fit:

        'exact': each sample is compared to all the centers, which costs
        `O(n_samples * n_clusters)` per epoch.

        'two-level': the centers are grouped in `round(sqrt(n_clusters))`
        cells, which follow the centers during the fit. A sample is compared
        to the cells, then to the centers of its nearest cells only (16 at
        most, fewer when the nearest one is clearly nearer than the others).
        An epoch costs about `O(n_samples * sqrt(n_clusters))`. The inertia
        is typically 0.05% to 0.15% higher than with 'exact'. See the Notes
        section.

        Below 1024 clusters, where it would not be faster, 'two-level' is the
        same as 'exact'. It only supports dense NumPy inputs.

        .. warning::
            'two-level' is experimental: its algorithm may change from one
            version to the next, and its results with it.

    random_state : int, RandomState instance or None, default=None
        Determines random number generation for centroid initialization, the
        order of the samples in each epoch and the revival of clusters.
        Use an int to make the randomness deterministic.

    Attributes
    ----------
    cluster_centers_ : ndarray of shape (n_clusters, n_features)
        Coordinates of cluster centers.

    labels_ : ndarray of shape (n_samples,)
        Labels of each point. With `assignment='two-level'`, a few samples
        don't get their closest center.

    inertia_ : float
        Sum of squared distances of samples to their closest cluster center.
        With `assignment='two-level'`, to the center of their label.

    batch_size_ : int
        Size of the mini-batches, given by the scaling law of the authors. It
        grows almost linearly with the number of samples and is smaller when
        `n_features <= 16`. With `assignment='two-level'`, it is also at most
        4 samples per cluster, or 200,000 samples if that is more.

    n_features_in_ : int
        Number of features seen during :term:`fit`.

    feature_names_in_ : ndarray of shape (`n_features_in_`,)
        Names of features seen during :term:`fit`. Defined only when `X`
        has feature names that are all strings.

    See Also
    --------
    sklearn.cluster.KMeans : The classic implementation of the clustering
        method based on the Lloyd's algorithm.
    sklearn.cluster.MiniBatchKMeans : Mini-batch K-means with per-center
        learning rates.

    Notes
    -----
    The algorithm is described in [1]_. For each mini-batch of samples, each
    sample is assigned to its nearest center, then each center :math:`c_j` is
    updated from the sum :math:`s_j` and the number :math:`n_j` of the samples
    assigned to it:

    .. math::

        N_j \\leftarrow (1 - \\alpha) N_j + \\alpha n_j, \\qquad
        c_j \\leftarrow \\frac{(1 - \\alpha) N_j c_j + \\alpha s_j}{N_j'}

    where :math:`N_j'` is the updated :math:`N_j` and :math:`\\alpha` the step
    size. The final centers are the means of the samples assigned to each
    center during the last epoch. `labels_` and `inertia_` are then computed
    with an extra pass over the data, so that they match the final centers.

    With `assignment='two-level'`, only the assignment changes. Before each
    mini-batch, each cell center moves to the weighted mean of the centers of
    its cell, then each center goes to the cell of its nearest cell center. A
    sample probes its nearest cell and the cells that are at most 1.2 times as
    far from it, up to 16 cells, and gets the nearest center of these cells.
    `labels_` and `inertia_` come from a last pass with the same assignment:
    `predict` and `score` give the exact ones, in
    `O(n_samples * n_clusters)`. The mini-batches are smaller than the ones
    of the scaling law when it gives more than 4 samples per cluster and more
    than 200,000 samples. See :ref:`many_clusters` for what else to know before
    using it.

    For array API inputs, the Cython kernels are replaced by array operations
    of the library of the input. The random numbers are drawn on the host in
    the same order, but the results are not identical since the rounding
    differs. On GPUs, two fits with the same `random_state` can also give
    different results. On devices without float64, the EMA weights and the
    sums of the last epoch are in float32. With `init="k-means||"`, the final
    k-means++ on the candidates runs on the host, and `init="k-means++"`
    copies the data to the host.
    `revival="cost-based"` keeps its statistics on the device, in float32 on
    the devices without float64, and splits the clusters on the host.

    References
    ----------
    .. [1] S. Bessa, P.-E. Mazaré, G. Szilvasy, H. Touvron, D. Picard,
       M. Douze and H. Jégou, "e-means: outperforming k-means (in one-tenth
       the epochs)", 2026. `arXiv:2611.09501 <https://arxiv.org/abs/2611.09501>`_

    .. [2] B. Bahmani, B. Moseley, A. Vattani, R. Kumar and S. Vassilvitskii,
       "Scalable K-Means++", Proceedings of the VLDB Endowment, 2012.
       `arXiv:1203.6402 <https://arxiv.org/abs/1203.6402>`_

    Examples
    --------
    >>> from sklearn_emeans import EMeans
    >>> import numpy as np
    >>> X = np.array([[1, 2], [1, 4], [1, 0],
    ...               [10, 2], [10, 4], [10, 0]])
    >>> emeans = EMeans(n_clusters=2, random_state=0).fit(X)
    >>> emeans.labels_
    array([1, 1, 1, 0, 0, 0], dtype=int32)
    >>> emeans.predict([[0, 0], [12, 3]])
    array([1, 0], dtype=int32)
    >>> emeans.cluster_centers_
    array([[10.,  2.],
           [ 1.,  2.]])
    """

    def __init__(
        self,
        n_clusters=8,
        *,
        init="random",
        n_epochs=5,
        revival="cost-based",
        assignment="exact",
        random_state=None,
    ):
        self.n_clusters = n_clusters
        self.init = init
        self.n_epochs = n_epochs
        self.revival = revival
        self.assignment = assignment
        self.random_state = random_state

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.sparse = True
        tags.transformer_tags.preserves_dtype = ["float64", "float32"]
        return tags

    def _check_params(self):
        if (
            not isinstance(self.n_clusters, Integral)
            or isinstance(self.n_clusters, bool)
            or self.n_clusters < 1
        ):
            raise ValueError(
                f"n_clusters must be an int >= 1, got {self.n_clusters!r}."
            )
        if (
            not isinstance(self.n_epochs, Real)
            or isinstance(self.n_epochs, bool)
            or not 0 < self.n_epochs < math.inf
        ):
            raise ValueError(
                f"n_epochs must be a finite float > 0, got {self.n_epochs!r}."
            )
        if isinstance(self.revival, str):
            valid_revival = self.revival in ("greedy", "cost-based")
            if self.revival == "greedy":
                warnings.warn(
                    "revival='greedy' was removed in version 0.6: the fit uses "
                    "revival='cost-based' instead.",
                    FutureWarning,
                )
        else:
            valid_revival = (
                isinstance(self.revival, Real)
                and not isinstance(self.revival, bool)
                and 0 <= self.revival <= 0.5
            )
        if not valid_revival:
            raise ValueError(
                "revival must be a float in [0, 0.5] or 'cost-based', got "
                f"{self.revival!r}."
            )
        if not isinstance(self.assignment, str) or self.assignment not in (
            "exact",
            "two-level",
        ):
            raise ValueError(
                f"assignment must be 'exact' or 'two-level', got {self.assignment!r}."
            )
        if isinstance(self.init, str):
            if self.init not in ("random", "k-means++", "k-means||"):
                raise ValueError(
                    "init must be 'random', 'k-means++', 'k-means||', a callable "
                    f"or an array-like, got {self.init!r}."
                )
        elif not callable(self.init) and not (
            hasattr(self.init, "__len__") or hasattr(self.init, "shape")
        ):
            raise ValueError(
                "init must be 'random', 'k-means++', 'k-means||', a callable "
                f"or an array-like, got {self.init!r}."
            )

    def _check_centers(self, centers, X, dtype=None):
        """Validate initial centers given as an array or by a callable."""
        centers = check_array(
            centers, dtype=X.dtype if dtype is None else dtype, copy=True, order="C"
        )
        if centers.shape[0] != self.n_clusters:
            raise ValueError(
                f"The shape of the initial centers {centers.shape} does not "
                f"match the number of clusters {self.n_clusters}."
            )
        if centers.shape[1] != X.shape[1]:
            raise ValueError(
                f"The shape of the initial centers {centers.shape} does not "
                f"match the number of features of the data {X.shape[1]}."
            )
        return centers

    def _init_centers(self, X, random_state):
        if isinstance(self.init, str) and self.init == "k-means++":
            sample_weight = np.ones(X.shape[0], dtype=X.dtype)
            x_squared_norms = row_norms(X, squared=True)
            with _threadpool_controller().limit(limits=1, user_api="blas"):
                centers, _ = _kmeans_plusplus(
                    X,
                    self.n_clusters,
                    x_squared_norms,
                    sample_weight,
                    random_state,
                    n_threads=_openmp_effective_n_threads(),
                )
            return centers
        if isinstance(self.init, str) and self.init == "k-means||":
            with _threadpool_controller().limit(limits=1, user_api="blas"):
                return _kmeans_parallel(
                    X, self.n_clusters, random_state, _openmp_effective_n_threads()
                )
        if isinstance(self.init, str):
            # Same draw as scikit-learn's KMeans with init="random" and unit
            # sample weights.
            n_samples = X.shape[0]
            weights = np.ones(n_samples, dtype=X.dtype)
            seeds = random_state.choice(
                n_samples,
                size=self.n_clusters,
                replace=False,
                p=weights / weights.sum(),
            )
            return X[seeds].toarray() if sp.issparse(X) else X[seeds]
        if callable(self.init):
            return self._check_centers(
                self.init(X, self.n_clusters, random_state=random_state), X
            )
        return self._check_centers(self.init, X)

    def _revival_period(self, n_features):
        """Number of steps between two revivals of the dead clusters, or 0."""
        if isinstance(self.revival, str):
            # Without a second center, there is no removal cost.
            return _REVIVAL_PERIOD if self.n_clusters > 1 else 0
        if self.revival == 0 or n_features <= _NO_REVIVAL_MAX_FEATURES:
            return 0
        return _REVIVAL_PERIOD

    def fit(self, X, y=None):
        """Compute e-means clustering.

        Parameters
        ----------
        X : {array-like, sparse matrix} of shape (n_samples, n_features)
            Training instances to cluster. It must be noted that the data
            will be converted to C ordering, which will cause a memory copy
            if the given data is not C-contiguous. If a sparse matrix is
            passed, a copy will be made if it's not in CSR format.

        y : Ignored
            Not used, present here for API consistency by convention.

        Returns
        -------
        self : object
            Fitted estimator.
        """
        self._check_params()
        xp = _array_api.get_namespace(X)
        if xp is not None:
            if self.assignment == "two-level":
                raise ValueError(
                    "assignment='two-level' is not supported for array API "
                    "inputs with array_api_dispatch=True."
                )
            return self._fit_array_api(xp, X)
        X = _validate_data(self, X)
        if self.assignment == "two-level" and sp.issparse(X):
            raise ValueError("assignment='two-level' is not supported for sparse X.")
        n_samples, n_features = X.shape
        n_clusters = self.n_clusters
        if n_samples < n_clusters:
            raise ValueError(
                f"n_samples={n_samples} should be >= n_clusters={n_clusters}."
            )
        random_state = check_random_state(self.random_state)
        # The kernels for sparse X don't call BLAS.
        max_n_threads = _openmp_effective_n_threads(blas=not sp.issparse(X))

        centers = np.array(
            self._init_centers(X, random_state), dtype=X.dtype, order="C", copy=True
        )

        two_level = (
            self.assignment == "two-level" and n_clusters >= _TWO_LEVEL_MIN_CLUSTERS
        )
        batch_size = _resolve_batch_size(
            n_samples, n_clusters, n_features, self.n_epochs, two_level=two_level
        )
        initial_step_size = _resolve_initial_step_size(
            n_samples, n_clusters, self.n_epochs, batch_size
        )
        # No more threads than chunks of a batch: small batches are faster on
        # fewer threads.
        n_threads = min(max_n_threads, math.ceil(batch_size / _CHUNK_SIZE))

        epochs_n_rows = _epochs_n_rows(n_samples, self.n_epochs)
        n_steps = sum(math.ceil(n_rows / batch_size) for n_rows in epochs_n_rows)
        revival_period = self._revival_period(n_features)

        weight_ema = np.full(n_clusters, _INIT_WEIGHT)
        epoch_sums = np.zeros((n_clusters, n_features), dtype=np.float64)
        epoch_counts = np.zeros(n_clusters, dtype=np.float64)

        if two_level:
            # The cells are updated inplace by the steps and the revivals.
            cells, cell_of_center = _init_cells(centers, random_state)

            def emeans_steps(*args, **kwargs):
                _emeans_steps_two_level(
                    *args,
                    cells,
                    cell_of_center,
                    _TWO_LEVEL_MAX_PROBES,
                    _TWO_LEVEL_RATIO,
                    **kwargs,
                )

        else:
            cell_of_center = None
            emeans_steps = _emeans_steps_sparse if sp.issparse(X) else _emeans_steps
        revive = partial(
            _revive_dead_clusters,
            centers,
            weight_ema,
            random_state,
            self.revival,
            cell_of_center,
        )
        cost_based = isinstance(self.revival, str) and revival_period > 0
        if cost_based:
            unseen_rows = partial(
                _unseen_rows,
                initial_step_size=initial_step_size,
                n_steps=n_steps,
                n_epoch_steps=math.ceil(n_samples / batch_size),
            )
            # The statistics that the steps keep for the revival: see
            # `_removal_update` in `_kernels.pyx`. The axes start from random
            # directions.
            removal_cost = np.zeros(n_clusters)
            axis_sums = np.zeros((n_clusters, n_features))
            axes = random_state.standard_normal((n_clusters, n_features))
            axes /= np.linalg.norm(axes, axis=1, keepdims=True)
            axes = axes.astype(X.dtype)
            emeans_steps = partial(
                emeans_steps,
                removal_cost=removal_cost,
                axis_sums=axis_sums,
                axes=axes,
            )

        step = 0
        with _threadpool_controller().limit(limits=1, user_api="blas"):
            for epoch, n_rows in enumerate(epochs_n_rows):
                is_last_epoch = epoch == len(epochs_n_rows) - 1
                permutation = _permutation(random_state, n_samples)
                n_epoch_steps = math.ceil(n_rows / batch_size)
                step_sizes = np.array(
                    [
                        _scheduled_step_size(initial_step_size, step + i, n_steps)
                        for i in range(n_epoch_steps)
                    ]
                )
                if cost_based:
                    revive = partial(
                        _revive_cheap_clusters,
                        centers,
                        weight_ema,
                        removal_cost,
                        axis_sums,
                        axes,
                        epoch_sums if is_last_epoch else None,
                        epoch_counts if is_last_epoch else None,
                        cell_of_center,
                    )
                    revive = _with_revival_steps(
                        revive,
                        (step // revival_period + 1) * revival_period,
                        revival_period,
                        unseen_rows,
                    )
                    if is_last_epoch and n_steps % revival_period == 0:
                        # No revival after the last step: the two halves of
                        # a split would get no row, and end at the center of
                        # their cluster -/+ the offset of the split. This
                        # differs from the reference implementation.
                        revive = _without_call(
                            revive, n_steps // revival_period - step // revival_period
                        )
                # All the steps of the epoch in one call, which revives the
                # clusters every `revival_period` steps: see `_run_steps` in
                # `_kernels.pyx`.
                emeans_steps(
                    X,
                    permutation[:n_rows],
                    batch_size,
                    centers,
                    weight_ema,
                    step_sizes,
                    epoch_sums if is_last_epoch else None,
                    epoch_counts if is_last_epoch else None,
                    step,
                    revival_period,
                    revive,
                    n_threads,
                )
                step += n_epoch_steps

        # The final centers are the means of the last epoch's assignments.
        # Centers that got no sample in the last epoch keep their EMA position.
        assigned = epoch_counts > 0
        centers[assigned] = epoch_sums[assigned] / epoch_counts[assigned, None]

        self.cluster_centers_ = centers
        self._n_features_out = n_clusters
        if two_level:
            self.labels_ = np.empty(n_samples, dtype=np.int32)
            with _threadpool_controller().limit(limits=1, user_api="blas"):
                self.inertia_ = _labels_inertia_two_level(
                    X,
                    centers,
                    weight_ema,
                    cells,
                    cell_of_center,
                    _TWO_LEVEL_MAX_PROBES,
                    _TWO_LEVEL_RATIO,
                    self.labels_,
                    max_n_threads,
                )
        else:
            self.labels_, self.inertia_ = _labels_inertia_threadpool_limit(
                X, centers, max_n_threads
            )
        self.batch_size_ = batch_size
        return self

    def _validate_array_api(self, xp, X, reset):
        """Validate an array API input, kept on its device."""
        if _array_api.dtype_name(xp, X) is None:
            # Not all the devices have float64.
            X = xp.astype(
                X, getattr(xp, _array_api.accumulator_dtype(xp, _array_api.device(X)))
            )
        return validate_data(
            self, X, dtype=[xp.float64, xp.float32], order="C", reset=reset
        )

    def _init_centers_array_api(self, xp, X, random_state):
        """Initial centers of an array API input, on its device."""
        dtype = _array_api.dtype_name(xp, X)
        device = _array_api.device(X)
        if isinstance(self.init, str) and self.init == "random":
            # Same draw as for NumPy inputs.
            n_samples = X.shape[0]
            weights = np.ones(n_samples, dtype=dtype)
            seeds = random_state.choice(
                n_samples,
                size=self.n_clusters,
                replace=False,
                p=weights / weights.sum(),
            )
            return xp.take(X, _array_api.index_array(xp, seeds, device), axis=0)
        if isinstance(self.init, str) and self.init == "k-means||":
            with _threadpool_controller().limit(limits=1, user_api="blas"):
                centers = _array_api.kmeans_parallel(
                    xp, X, self.n_clusters, random_state, _openmp_effective_n_threads()
                )
        elif isinstance(self.init, str):
            # The greedy k-means++ only runs on the host.
            centers = self._init_centers(_array_api.to_numpy(xp, X), random_state)
        else:
            centers = self.init
            if callable(centers):
                centers = centers(X, self.n_clusters, random_state=random_state)
            if _array_api.get_namespace(centers) is not None:
                centers = _array_api.to_numpy(
                    _array_api.get_namespace(centers), centers
                )
            centers = self._check_centers(centers, X, dtype=dtype)
        return _array_api.from_numpy(xp, centers, dtype, device)

    def _fit_array_api(self, xp, X):
        """Fit on an array API input, on its device.

        Same algorithm and same random numbers as in `fit`, with the array
        operations of `_array_api.py` in place of the Cython kernels.
        """
        X = self._validate_array_api(xp, X, reset=True)
        n_samples, n_features = X.shape
        n_clusters = self.n_clusters
        if n_samples < n_clusters:
            raise ValueError(
                f"n_samples={n_samples} should be >= n_clusters={n_clusters}."
            )
        random_state = check_random_state(self.random_state)
        device = _array_api.device(X)
        acc_dtype = getattr(xp, _array_api.accumulator_dtype(xp, device))

        centers = self._init_centers_array_api(xp, X, random_state)

        batch_size = _resolve_batch_size(
            n_samples, n_clusters, n_features, self.n_epochs
        )
        initial_step_size = _resolve_initial_step_size(
            n_samples, n_clusters, self.n_epochs, batch_size
        )
        epochs_n_rows = _epochs_n_rows(n_samples, self.n_epochs)
        n_steps = sum(math.ceil(n_rows / batch_size) for n_rows in epochs_n_rows)
        revival_period = self._revival_period(n_features)

        weight_ema = xp.full(n_clusters, _INIT_WEIGHT, dtype=acc_dtype, device=device)
        epoch_sums = epoch_counts = None
        removal_stats = None
        if isinstance(self.revival, str) and revival_period > 0:
            unseen_rows = partial(
                _unseen_rows,
                initial_step_size=initial_step_size,
                n_steps=n_steps,
                n_epoch_steps=math.ceil(n_samples / batch_size),
            )
            # Same statistics and same random axes as in `fit`.
            axes = random_state.standard_normal((n_clusters, n_features))
            axes /= np.linalg.norm(axes, axis=1, keepdims=True)
            removal_stats = (
                xp.zeros(n_clusters, dtype=acc_dtype, device=device),
                xp.zeros((n_clusters, n_features), dtype=acc_dtype, device=device),
                _array_api.from_numpy(xp, axes, _array_api.dtype_name(xp, X), device),
            )
            # No revival after the last step, as in `fit`.
            n_revive_calls = itertools.count(1)
            last_step_call = (
                n_steps // revival_period if n_steps % revival_period == 0 else 0
            )

            def revive(*arrays):
                n_calls = next(n_revive_calls)
                if n_calls == last_step_call:
                    return arrays
                return _array_api.revive_cheap_clusters(
                    xp, *arrays, unseen_rows(n_calls * revival_period)
                )

        else:
            revive = partial(
                _array_api.revive_dead_clusters,
                xp,
                random_state=random_state,
                threshold=self.revival,
            )
        step = 0
        for epoch, n_rows in enumerate(epochs_n_rows):
            if epoch == len(epochs_n_rows) - 1:
                epoch_sums = xp.zeros(
                    (n_clusters, n_features), dtype=acc_dtype, device=device
                )
                epoch_counts = xp.zeros(n_clusters, dtype=acc_dtype, device=device)
            permutation = _permutation(random_state, n_samples)[:n_rows]
            n_epoch_steps = math.ceil(n_rows / batch_size)
            step_sizes = [
                _scheduled_step_size(initial_step_size, step + i, n_steps)
                for i in range(n_epoch_steps)
            ]
            (
                centers,
                weight_ema,
                epoch_sums,
                epoch_counts,
                removal_stats,
            ) = _array_api.emeans_steps(
                xp,
                X,
                _array_api.index_array(xp, permutation, device),
                batch_size,
                centers,
                weight_ema,
                step_sizes,
                epoch_sums,
                epoch_counts,
                step,
                revival_period,
                revive,
                removal_stats,
            )
            step += n_epoch_steps

        # The final centers are the means of the last epoch's assignments.
        # Centers that got no sample in the last epoch keep their EMA position.
        assigned = epoch_counts > 0
        safe_counts = xp.where(assigned, epoch_counts, xp.ones_like(epoch_counts))
        centers = xp.where(
            assigned[:, None],
            xp.astype(epoch_sums / safe_counts[:, None], X.dtype),
            centers,
        )

        self.cluster_centers_ = centers
        self._n_features_out = n_clusters
        self.labels_, self.inertia_ = _array_api.labels_inertia(xp, X, centers)
        self.batch_size_ = batch_size
        return self

    def _check_test_data(self, X):
        """Validate X, and return its array namespace and the centers.

        The centers are converted to the dtype of X, and moved to its
        namespace and device if needed. The namespace is None for the inputs
        that go through the Cython kernels.
        """
        centers = self.cluster_centers_
        centers_xp = _array_api.get_namespace(centers)
        xp = _array_api.get_namespace(X)
        if xp is not None:
            X = self._validate_array_api(xp, X, reset=False)
            if centers_xp is not None and centers_xp is not xp:
                centers = _array_api.to_numpy(centers_xp, centers)
            if centers_xp is not xp:
                centers = np.asarray(centers)
            return (
                X,
                xp,
                xp.asarray(centers, dtype=X.dtype, device=_array_api.device(X)),
            )
        X = _validate_data(self, X, reset=False)
        if not isinstance(centers, np.ndarray):
            # Fitted on an array API input.
            centers = _array_api.to_numpy(
                _array_api.array_api_compat.array_namespace(centers), centers
            )
        return X, None, np.ascontiguousarray(centers, dtype=X.dtype)

    def predict(self, X):
        """Predict the closest cluster each sample in X belongs to.

        Parameters
        ----------
        X : {array-like, sparse matrix} of shape (n_samples, n_features)
            New data to predict.

        Returns
        -------
        labels : ndarray of shape (n_samples,)
            Index of the cluster each sample belongs to.
        """
        check_is_fitted(self)
        X, xp, centers = self._check_test_data(X)
        if xp is not None:
            return _array_api.labels_inertia(xp, X, centers)[0]
        labels, _ = _labels_inertia_threadpool_limit(
            X, centers, _openmp_effective_n_threads(blas=not sp.issparse(X))
        )
        return labels

    def transform(self, X):
        """Transform X to a cluster-distance space.

        In the new space, each dimension is the distance to the cluster
        centers.

        Parameters
        ----------
        X : {array-like, sparse matrix} of shape (n_samples, n_features)
            New data to transform.

        Returns
        -------
        X_new : ndarray of shape (n_samples, n_clusters)
            X transformed in the new space.
        """
        check_is_fitted(self)
        X, xp, centers = self._check_test_data(X)
        if xp is not None:
            return _array_api.euclidean_distances(xp, X, centers)
        return euclidean_distances(X, centers)

    def score(self, X, y=None):
        """Opposite of the value of X on the K-means objective.

        Parameters
        ----------
        X : {array-like, sparse matrix} of shape (n_samples, n_features)
            New data.

        y : Ignored
            Not used, present here for API consistency by convention.

        Returns
        -------
        score : float
            Opposite of the value of X on the K-means objective.
        """
        check_is_fitted(self)
        X, xp, centers = self._check_test_data(X)
        if xp is not None:
            return -_array_api.labels_inertia(xp, X, centers)[1]
        _, inertia = _labels_inertia_threadpool_limit(
            X, centers, _openmp_effective_n_threads(blas=not sp.issparse(X))
        )
        return -inertia
