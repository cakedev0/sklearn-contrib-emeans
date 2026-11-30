"""
=======================================
Initialization and revival on 2-D data
=======================================

E-means was mostly meant for embeddings: its authors report its results on
embedding datasets. Other real data can have many dense regions of very
different sizes, where two things matter for the inertia:

- the revival: random initial centers put several centers in some regions and
  none in others, and the steps alone don't move a center from one region to
  another. The default `revival="cost-based"` does.
- the initial centers: `init="k-means||"` spreads them out, which leaves less
  to fix.

This example shows both on 2-D blobs of very different sizes, with the
experimental `revival="greedy"` as a third option.

.. image:: /_static/emeans_init_revival.gif
   :alt: Animation of the four fits of this example, step by step: the centers
         of each fit and the inertia during the fit.

The animation shows the fits of this example step by step. It is made by
`build_tools/make_init_revival_gif.py`.

"""

# %%
# Generate the data
# -----------------
#
# We draw 64 Gaussian blobs, on a jittered 8 x 8 grid, of 20 to 1,000 points
# each, to be grouped in 64 clusters.

import numpy as np
from sklearn.datasets import make_blobs

rng = np.random.RandomState(3)
grid = np.array([(i, j) for i in range(8) for j in range(8)], dtype=float)
blob_centers = grid + rng.uniform(-0.25, 0.25, size=grid.shape)
blob_sizes = np.round(np.exp(rng.uniform(np.log(20), np.log(1_000), 64))).astype(int)
blob_stds = rng.uniform(0.07, 0.12, 64)
X, y = make_blobs(
    n_samples=blob_sizes, centers=blob_centers, cluster_std=blob_stds, random_state=rng
)
n_clusters = 64
print(f"{X.shape[0]} samples")

# %%
# The best clustering has one center in each blob. We take as reference the
# inertia of :class:`~sklearn.cluster.KMeans` started from the means of the
# blobs, and compare the inertia of the fits to it.

from sklearn.cluster import KMeans

blob_means = np.array([X[y == i].mean(axis=0) for i in range(n_clusters)])
reference_inertia = KMeans(n_clusters, init=blob_means, n_init=1).fit(X).inertia_

# %%
# Fit four variants
# -----------------
#
# We fit :class:`~sklearn_emeans.EMeans` with 3 epochs and:
#
# - no revival (`revival=0`), from the default random initial centers;
# - no revival, from `init="k-means||"`, which spreads out the initial centers;
# - the default: `init="random"` and `revival="cost-based"`, which moves the
#   clusters that are cheap to remove to split the longest ones;
# - `init="k-means||"` with `revival="greedy"`, which moves a center from one
#   cluster to another when this is estimated to lower the inertia.

from sklearn_emeans import EMeans

n_epochs = 3
variants = {
    "No revival": dict(revival=0),
    "k-means||, no revival": dict(init="k-means||", revival=0),
    "Default": dict(),
    "k-means||, greedy": dict(init="k-means||", revival="greedy"),
}
estimators = {
    name: EMeans(n_clusters, n_epochs=n_epochs, random_state=9, **params).fit(X)
    for name, params in variants.items()
}

# %%
# We plot the centers of each fit, with a dashed circle around the blobs that
# have no center, that is the blobs that are not the closest blob of any
# center.

import matplotlib.pyplot as plt
from sklearn.metrics import pairwise_distances_argmin

# Colors that remain distinct with a color vision deficiency.
colors = {
    "No revival": "#D55E00",
    "k-means||, no revival": "#0072B2",
    "Default": "#009E73",
    "k-means||, greedy": "#CC79A7",
}
blob_radii = np.array([3 * X[y == i].std(axis=0).mean() for i in range(n_clusters)])

fig, axes = plt.subplots(2, 2, figsize=(8, 8.4), constrained_layout=True)
for ax, (name, estimator) in zip(axes.ravel(), estimators.items()):
    centers = estimator.cluster_centers_
    empty = np.setdiff1d(
        np.arange(n_clusters), pairwise_distances_argmin(centers, blob_means)
    )
    ax.scatter(X[:, 0], X[:, 1], s=0.5, color="0.6", rasterized=True)
    for i in empty:
        ax.add_patch(
            plt.Circle(blob_means[i], blob_radii[i], fill=False, linestyle="--")
        )
    ax.scatter(
        centers[:, 0], centers[:, 1], s=20, color=colors[name], edgecolors="white"
    )
    ax.set_title(
        f"{name}\n{estimator.inertia_ / reference_inertia:.2f} x the reference "
        f"inertia, {len(empty)} empty blob{'s' if len(empty) != 1 else ''}",
        fontsize=10,
    )
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
plt.show()

# %%
# The random initial centers are samples, so the large blobs get several of
# them and many small blobs get none. Without revival, the centers stay in the
# blob where they started: many blobs end without a center, and the inertia
# more than twice the reference.
#
# `init="k-means||"` samples the initial centers with probabilities
# proportional to their squared distance to the centers so far, so most blobs
# get one, including the small ones far from the others. A few blobs still
# share a center.
#
# The default `revival="cost-based"` fixes the random initialization during
# the fit. Every 5 mini-batches, it looks for the clusters that are cheap to
# remove, such as one of two clusters that share a blob, and moves them to
# split the longest clusters, such as one that covers two blobs. A cluster only
# moves when the split is estimated to lower the inertia by more than its
# removal cost: the clusters of the small blobs are cheap, but they stay. The
# few blobs left without a center are among the smallest ones.
#
# `revival="greedy"` estimates the cost of removing each cluster and the gain
# of splitting each cluster on a sample of the data, and moves centers while
# this lowers the inertia. From the k-means|| initialization, each blob ends
# with one center here.
#
# In the animation at the top, the inertia jumps up after some revivals: the
# two halves of a split start close to each other, and the rows of the removed
# cluster go to a center that is not yet in the right place. The next steps
# bring the inertia below where it was before the jump.
#
# Repeat with other random states
# -------------------------------
#
# A single fit can be lucky or unlucky: we repeat the fits with 10 random
# states, and compare with :class:`~sklearn.cluster.KMeans` with its default
# k-means++ initialization, with 1 and 10 initializations.

import time

random_states = range(10)
inertias, fit_times = {}, {}
for name, params in variants.items():
    inertias[name], fit_times[name] = [], []
    for random_state in random_states:
        estimator = EMeans(
            n_clusters, n_epochs=n_epochs, random_state=random_state, **params
        )
        tic = time.perf_counter()
        estimator.fit(X)
        fit_times[name].append(time.perf_counter() - tic)
        inertias[name].append(estimator.inertia_ / reference_inertia)

kmeans_inertias = {
    n_init: np.mean(
        [
            KMeans(n_clusters, n_init=n_init, random_state=random_state).fit(X).inertia_
            for random_state in random_states
        ]
    )
    / reference_inertia
    for n_init in (1, 10)
}

fig, ax = plt.subplots(figsize=(6, 3.5), constrained_layout=True)
for position, name in enumerate(variants):
    ax.scatter(
        inertias[name],
        np.full(len(random_states), position)
        + rng.uniform(-0.15, 0.15, len(random_states)),
        color=colors[name],
        alpha=0.8,
    )
for n_init, linestyle in [(1, ":"), (10, "--")]:
    ax.axvline(
        kmeans_inertias[n_init],
        color="0.4",
        linestyle=linestyle,
        label=f"KMeans, n_init={n_init} (mean)",
    )
ax.set_xscale("log")
ax.set_xticks([1, 1.5, 2, 3, 4], ["1", "1.5", "2", "3", "4"])
ax.minorticks_off()
ax.set_yticks(range(len(variants)), list(variants))
ax.invert_yaxis()
ax.grid(axis="x", alpha=0.3)
ax.set_xlabel("Inertia relative to the reference")
ax.set_title("Inertia of 10 fits of each EMeans variant")
ax.legend(loc="lower right", fontsize=9)
plt.show()

# %%
# The mean inertia and fit time of each variant:

for name in variants:
    print(
        f"{name:<22} relative inertia {np.mean(inertias[name]):.3f}, "
        f"fit time {1000 * np.mean(fit_times[name]):.0f} ms"
    )

# %%
# On this data, the default ends within 4% of the reference, below
# :class:`~sklearn.cluster.KMeans` with 10 k-means++ initializations (6% above
# on average), where the fits without revival end 2 to 4 times above from
# random initial centers and 5 to 22% above from k-means||. With
# `init="k-means||"` and `revival="greedy"`, all the fits end within 1.5% of the
# reference.
#
# Both options make the fit longer: `init="k-means||"` costs about as much as 2
# to 3 epochs, and `revival="greedy"` runs its estimates on a sample of the
# data.
#
# `revival="cost-based"` and `revival="greedy"` are experimental. See the
# documentation of `revival` in :class:`~sklearn_emeans.EMeans` for the other
# options.
