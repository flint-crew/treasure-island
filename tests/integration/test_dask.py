"""
The fit of the islands on a cluster of dask.

The workers of dask are daemons unless it is told otherwise, and a daemon
cannot start processes. A pool of processes inside BANE is what once kept the
source finder from running on a worker. The fit is therefore given an executor
and makes none, and on a cluster the executor is that of dask.
"""

from __future__ import annotations

import collections
import multiprocessing
import os
import sys

import numpy as np
import pytest

from AegeanTools import _island_fit as island_fit
from AegeanTools import source_finder as sf

distributed = pytest.importorskip("distributed")
cloudpickle = pytest.importorskip("cloudpickle")

# The workers cannot import this file, so its functions are sent to them whole
cloudpickle.register_pickle_by_value(sys.modules[__name__])

# The workers are in another directory than the tests
FILES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "test_files")
IMAGE = os.path.join(FILES, "1904-66_SIN.fits")
OPTIONS = dict(
    rmsin=os.path.join(FILES, "1904-66_SIN_rms.fits"),
    bkgin=os.path.join(FILES, "1904-66_SIN_bkg.fits"),
    doislandflux=True,
    nonegative=False,
    cores=1,
    progress=False,
)
# The peak of a component that shares its island can differ by this part of its
# uncertainty, which is what a pinned catalogue allows a blend. A worker of dask
# has one thread for linear algebra where this process has several, and the
# matrix that weights the pixels then differs in its last digits. The fit of a
# blend that is close to degenerate makes more of that. See tests/pinning.py
BLENDED_TOLERANCE = 2e-2


@pytest.fixture(scope="module")
def client():
    """Two workers, each a process, as dask starts them if it is not told how"""
    with (
        distributed.LocalCluster(
            n_workers=2, threads_per_worker=1, processes=True, dashboard_address=None
        ) as cluster,
        distributed.Client(cluster) as client,
    ):
        yield client


def find(executor=None):
    """
    What identifies the sources of the test image, and their peaks with the
    uncertainties that they have
    """
    sources = sf.SourceFinder().find_sources_in_image(
        IMAGE, executor=executor, **OPTIONS
    )
    return [
        (
            type(s).__name__,
            s.island,
            getattr(s, "source", None),
            s.flags,
            s.peak_flux,
            getattr(s, "err_peak_flux", None),
        )
        for s in sources
    ]


def check(sources, expected):
    """
    The same sources, with peaks that agree to their last digits. A component
    that shares its island agrees to BLENDED_TOLERANCE of its uncertainty.
    """
    if [s[:4] for s in sources] != [s[:4] for s in expected]:
        raise AssertionError("not the sources of a fit without an executor")
    components = collections.Counter(s[1] for s in expected if s[2] is not None)
    for found, wanted in zip(sources, expected):
        _, island, source, _, peak, error = wanted
        blended = source is not None and components[island] > 1
        if blended and error is not None and error > 0:
            same = abs(found[4] - peak) < BLENDED_TOLERANCE * error
        else:
            same = np.isclose(found[4], peak, rtol=1e-9, atol=0)
        if not same:
            raise AssertionError(
                f"island {island}, source {source}: a peak of {found[4]} and not "
                f"{peak}, as a fit without an executor gives"
            )


@pytest.fixture(scope="module")
def expected():
    sources = find()
    if len(sources) < 100:
        raise AssertionError(f"only {len(sources)} sources")
    return sources


def is_daemon():
    return multiprocessing.current_process().daemon


def find_from_inside_a_task():
    with distributed.worker_client() as client:
        return find(client.get_executor())


def find_with_a_pool_of_processes():
    pool = island_fit.process_pool(2)
    return pool is None, find(pool)


def test_the_workers_are_daemons(client):
    """Or the tests below would not show that the fit works on a daemon"""
    if not client.submit(is_daemon).result():
        raise AssertionError("the workers are not daemons")


def test_the_executor_of_dask_fits_the_islands(client, expected):
    """From the process that has the client"""
    check(find(client.get_executor()), expected)


def test_a_task_fits_the_islands_as_other_tasks(client, expected):
    """From a task on a worker, which gives its islands to the same cluster"""
    check(client.submit(find_from_inside_a_task).result(), expected)


def test_a_worker_gets_no_pool_of_processes(client, expected):
    """It is told so, and fits the islands itself"""
    no_pool, sources = client.submit(find_with_a_pool_of_processes).result()
    if not no_pool:
        raise AssertionError("a pool of processes on a worker of dask")
    check(sources, expected)
