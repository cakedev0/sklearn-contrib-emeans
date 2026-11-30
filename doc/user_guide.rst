.. _user_guide:

User guide
==========

:class:`~sklearn_emeans.EMeans` minimizes the inertia, the sum of the squared
distances of the samples to their closest center, like
:class:`~sklearn.cluster.KMeans` and :class:`~sklearn.cluster.MiniBatchKMeans`
(see :ref:`k_means`). It implements e-means [1]_, which typically gets close to
the inertia of Lloyd's algorithm in a few passes over the data instead of tens
of iterations.

What e-means does
-----------------

E-means is a mini-batch variant of k-means in which each center is the ratio of
two exponential moving averages, computed over the mini-batches: the running sum
:math:`S_j` and the running weight :math:`N_j` of the samples assigned to
cluster :math:`j`. With :math:`s_j` and :math:`n_j` the sum and the number of
the samples of a mini-batch assigned to the cluster, and :math:`\alpha` the step
size, each mini-batch updates them as:

.. math::

    S_j \leftarrow (1 - \alpha) S_j + \alpha s_j, \qquad
    N_j \leftarrow (1 - \alpha) N_j + \alpha n_j, \qquad
    c_j = S_j / N_j.

With a single mini-batch holding all the samples and :math:`\alpha = 1`, this is
an iteration of Lloyd's algorithm. Around this update:

- The step size is shared by all the centers and follows a cosine decay, from
  its initial value to a tenth of it. In
  :class:`~sklearn.cluster.MiniBatchKMeans`, each center has its own learning
  rate, the inverse of the number of samples it has seen.
- Every 5 mini-batches, the clusters that are cheap to remove are revived:
  each takes half of one of the longest clusters, which is split in two along
  its longest direction. A cluster is cheap to remove when its samples have
  another center almost as close, and it only moves when the split is
  estimated to lower the inertia by more than its removal cost. This is the
  default `revival="cost-based"`.
  With a float, the `revival` parameter selects the rule of the paper
  instead: the clusters whose running weight is below this fraction of the
  mean one take half of a heavier cluster (0 for no revival). `"greedy"` is a
  third rule (see :ref:`this example
  <sphx_glr_auto_examples_plot_init_and_revival.py>`). `"cost-based"` and
  `"greedy"` are experimental.
- At the end of the last epoch, each center is set to the mean of the samples
  assigned to it during that epoch.
- `labels_` and `inertia_` are then computed with one more pass over the data,
  so that they match the final centers and `predict`.

The batch size and the initial step size are not parameters. They are given by
scaling laws that the authors of e-means fitted as functions of the number of
samples, of clusters and of epochs. The batch size grows almost linearly with
the number of samples, and is 8 times smaller for data with up to 16 features.
With `assignment="two-level"` it is smaller on large data (see
:ref:`many_clusters`). It is stored in `batch_size_` after a fit.

Choosing `n_epochs`
-------------------

`n_epochs`, the number of passes over the data, is the parameter that trades
fit time for inertia. The authors report that e-means goes below the loss of
Lloyd's algorithm after 25 iterations in 1.4 to 2.6 passes over the data, on
embedding datasets.

.. figure:: auto_examples/images/sphx_glr_plot_emeans_comparison_001.png
   :target: auto_examples/plot_emeans_comparison.html
   :align: center
   :scale: 75

In :ref:`this example <sphx_glr_auto_examples_plot_emeans_comparison.py>`, 2 to
3 epochs reach the inertia that `KMeans` reaches after tens of iterations, and
the default of 5 epochs reaches its inertia after 100 iterations.

- Start from the default, `n_epochs=5`. Lower it to 2 or 3 when the fit time
  matters more than the last fraction of a percent of inertia, and raise it to
  compare: more epochs usually give a lower inertia, but not always.
- `n_epochs` can be fractional. With `n_epochs=2.5`, the half pass comes before
  the last epoch, which is always a full pass. With `n_epochs=0.5`, the fit sees
  half of the samples once.
- `n_epochs` is a fixed budget: there is no convergence criterion and no early
  stopping. The batch size and the schedule of the step size depend on it, so a
  fit with more epochs is not the continuation of a fit with fewer.

When to use `EMeans`
--------------------

**Rather than** `KMeans`, when an iteration of Lloyd's algorithm is expensive,
that is with many samples. An epoch of `EMeans` has the complexity of an
iteration of Lloyd's algorithm, and a few epochs do the work of tens of
iterations. Prefer `KMeans`:

- on small datasets, which it fits in a negligible time;
- with sample weights, which `EMeans` does not support yet;
- when the best clustering has many small clusters, far from the others.
  `EMeans` can end above the inertia of `KMeans` on such data. Try
  `init="k-means||"` and the experimental `revival="greedy"` first: they
  often close the gap;
- when the centers must be a local minimum of the inertia, where an iteration of
  Lloyd's algorithm no longer moves them. `EMeans` stops after its budget, and
  its centers are not such a minimum. Iterations of Lloyd's algorithm from
  them, with `KMeans(n_clusters, init=emeans.cluster_centers_)`, can only lower
  the inertia.

**Rather than** `MiniBatchKMeans`, when the data fits in memory: for the same
number of passes, `EMeans` reaches a lower inertia in the example above.
`MiniBatchKMeans` remains the choice for data that arrives as a stream or does
not fit in memory, with its `partial_fit`. Each epoch of `EMeans` goes through
a permutation of the whole dataset.

Initialization
--------------

`init` can be:

- `"random"`, the default: `n_clusters` samples drawn at random;
- `"k-means||"`: scalable k-means++ [2]_. A few rounds over the data sample
  candidates far from the candidates so far, then a weighted k-means++ on the
  candidates gives the centers. It costs about as much as 2 to 3 epochs;
- `"k-means++"`: greedy k-means++, as in
  :func:`sklearn.cluster.kmeans_plusplus`. It draws the centers one after the
  other and is mostly there for experimenting: `"k-means||"` gives a similar
  inertia much faster;
- an array of centers, or a callable returning one.

The time of a better initialization can also be spent on more epochs: compare
both on your data.

.. _many_clusters:

Many clusters
-------------

With the default `assignment="exact"`, each sample is compared to all the
centers: an epoch costs `O(n_samples * n_clusters)`. With a given number of
samples per cluster, the fit time is then quadratic in the number of samples.

`assignment="two-level"` groups the centers in `round(sqrt(n_clusters))`
cells. A sample is compared to the centers of the cells, then only to the
centers of its nearest cells, and an epoch costs about
`O(n_samples * sqrt(n_clusters))`::

    EMeans(n_clusters=10_000, assignment="two-level").fit(X)

The rest of the algorithm is unchanged. The cells follow the centers during the
fit: before each mini-batch, each cell center moves to the mean of its
centers, and each center goes to the cell of its nearest cell center. A sample
probes its nearest cell, and the cells that are at most 1.2 times as far from
it, up to 16 cells. The pass that computes `labels_` does the same.

The mini-batches are also smaller than with `"exact"` on large data: at most 4
samples per cluster, or 200,000 samples if that is more, when the scaling law
gives more. Part of the time of a mini-batch doesn't depend on its size and
grows with the number of clusters, the update of the cells first: with smaller
mini-batches the fit spends its time there, and with the larger ones of the
scaling law the centers are updated too rarely (60 times in 5 epochs for 100M
samples and 100,000 clusters).

Fit times on the first `n_samples` of DEEP 1B (96 features), with 5 epochs, on
one socket of a Xeon 6787P server (MKL, 86 threads, one per core):

.. list-table::
   :header-rows: 1

   * - `n_samples`
     - `n_clusters`
     - `"exact"`
     - `"two-level"`
     - inertia of `labels_`
   * - 1M
     - 10,000
     - 4.3 s
     - 0.9 s
     - +0.10%
   * - 5M
     - 50,000
     - 124 s
     - 4.3 s
     - +0.01%
   * - 20M
     - 20,000
     - 176 s
     - 11.9 s
     - +0.02%
   * - 100M
     - 10,000
     - 385 s
     - 53 s
     - -0.06%
   * - 100M
     - 1,000,000
     - not run
     - 294 s
     -
   * - 500M
     - 500,000
     - not run
     - 18 min
     -
   * - 500M
     - 5,000,000
     - not run
     - 60 min
     -

The last column is the inertia of `labels_` relative to the one of `"exact"`.
In the first row, both fits have the same mini-batches. In the next three,
the mini-batches of `"two-level"` are 2.6 to 21 times smaller, which makes up
for the samples that don't get their closest center.

At the rate of the exact fits of this table, the last one would take more than
a week with `"exact"`.

This is the two-level assignment of o-means [3]_, a variant of e-means for
NVIDIA GPUs: one e-means on all the centers, where cells that are rebuilt
during the fit select the centers each sample is compared to. `EMeans` runs it
on CPUs, with three differences:

- It has `sqrt(n_clusters)` cells, where o-means has cells of about 128
  centers. Both have 128 cells with 16,384 clusters. With more clusters, the
  number of cells of o-means grows like `n_clusters`, and so does the cost of
  comparing each sample to them. o-means was evaluated up to 65,536 clusters.
- The number of cells probed by a sample depends on the sample, where o-means
  probes a fixed number of cells (12 to 24). A sample that is clearly nearer
  to one cell is compared to fewer centers. In the experiments behind this
  implementation, this halved the loss of inertia of a fixed number of probes
  on three datasets out of four, for the same number of comparisons.
- The cells are updated before each mini-batch, and `labels_` comes from a
  pass on the final centers. o-means rebuilds its cells at each revival during
  the first epoch, then every half epoch, and returns the labels of the last
  epoch, during which the centers still move.

We have not compared the two on the same hardware. On a GPU, use o-means:
`assignment="two-level"` does not support array API inputs.

What to know before using it:

- With mini-batches of the same size, the inertia is typically 0.05% to 0.15%
  higher than with `"exact"`, on embedding datasets with 100 to 10,000 samples
  per cluster. On large data, the smaller mini-batches can make up for it, as
  in the table above.
- `labels_` and `inertia_` come from a two-level assignment too: a fraction of
  a percent of the samples don't get their closest center, and `inertia_` is
  the inertia of these labels. `predict` and `score` stay exact, in
  `O(n_samples * n_clusters)`.
- Below 1024 clusters it is not faster, and `"two-level"` is the same as
  `"exact"`.
- It only supports dense NumPy inputs: sparse and array API inputs raise an
  error.
- `init="k-means||"`, `init="k-means++"` and `revival="greedy"` still compare
  samples to all the centers. With many clusters they take most of the fit
  time: prefer `init="random"`.
- The fit needs more memory than with `"exact"`: a copy of each mini-batch
  (`batch_size_` samples), about 400 bytes per sample of the mini-batch for
  the cells it probes, and a copy of the centers.
- It is experimental: its algorithm may change from one version to the next,
  and its results with it.

Input data
----------

`X` is a dense array or a sparse CSR matrix. The other sparse formats are
converted to CSR. float32 and float64 data are used as they are, and float32
is faster. The other dtypes are converted to float64.

.. _array_api_inputs:

GPU and array API inputs
------------------------

`EMeans` also fits on PyTorch tensors and CuPy arrays (and on the arrays of
other libraries that follow the `array API
<https://data-apis.org/array-api/>`_), on their device. As for the scikit-learn
estimators, this must be enabled with `array_api_dispatch=True`, and with
`SCIPY_ARRAY_API=1` in the environment (see :ref:`array_api`):

.. code-block:: python

    import sklearn
    import torch
    from sklearn_emeans import EMeans

    X = torch.asarray(X_numpy, device="mps")  # or "cuda", "xpu"
    with sklearn.config_context(array_api_dispatch=True):
        emeans = EMeans(n_clusters=1024).fit(X)
        labels = emeans.predict(X)
    emeans.cluster_centers_  # a tensor on the device of X

- Only dense inputs are supported.
- The random numbers are drawn on the host, in the same order as for NumPy
  inputs, but the results are not identical: the rounding differs, and a
  sample that changes cluster changes the next steps. On devices without
  float64 (Apple GPUs), all the computations are in float32.
- On GPUs, two fits with the same `random_state` can give different results
  (seen with PyTorch on CUDA, where the inertia changed by up to 1%): the sums
  of the samples of each cluster are added in an order that changes from one
  run to the next. With PyTorch, `torch.use_deterministic_algorithms(True)`
  makes the fits reproducible. They were 10-60% slower with it on an NVIDIA
  L4.
- With `init="k-means||"`, the sampling rounds run on the device and the final
  k-means++ on the candidates runs on the host. `init="k-means++"` copies the
  data to the host.

Complexity and parallelism
--------------------------

This section is about NumPy and SciPy inputs. Array API inputs are computed by
their library, on their device.

A fit makes `n_epochs` passes over the data, each with the complexity of an
iteration of Lloyd's algorithm, :math:`O(n_{samples} \, n_{clusters} \,
n_{features})` on dense data, and a last one to compute `labels_` and
`inertia_`. C-contiguous data is not copied, and the additional memory is
:math:`O(n_{clusters} \, n_{features} + n_{samples})`.

The samples of a mini-batch are assigned to their closest center in chunks of
256 samples, in parallel with OpenMP, then the centers are updated in parallel.
`EMeans` uses all the physical cores, or the number of threads set by the
`OMP_NUM_THREADS` environment variable or by
`threadpoolctl.threadpool_limits(limits=n_threads, user_api="openmp")`, and at most
one thread per chunk of a mini-batch: small mini-batches run on few threads.
The result does not depend on the number of threads.

References
----------

.. [1] S. Bessa, P.-E. Mazaré, G. Szilvasy, H. Touvron, D. Picard, M. Douze and
   H. Jégou, "e-means: outperforming k-means (in one-tenth the epochs)", 2026.
   `arXiv:2611.09501 <https://arxiv.org/abs/2611.09501>`_. The reference
   implementation is in `faiss/contrib/e_means
   <https://github.com/facebookresearch/faiss/tree/main/contrib/e_means>`_.

.. [2] B. Bahmani, B. Moseley, A. Vattani, R. Kumar and S. Vassilvitskii,
   "Scalable K-Means++", Proceedings of the VLDB Endowment, 2012.
   `arXiv:1203.6402 <https://arxiv.org/abs/1203.6402>`_

.. [3] "o-means: e-means with a two-level assignment", `pull request 5917 of
   faiss <https://github.com/facebookresearch/faiss/pull/5917>`_, 2026.
