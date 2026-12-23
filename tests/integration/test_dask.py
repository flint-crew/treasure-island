"""
The fit of the islands on a cluster of dask.

The workers of dask are daemons unless it is told otherwise, and a daemon
cannot start processes. A pool of processes inside BANE is what once kept the
source finder from running on a worker. The fit is therefore given an executor
and makes none, and on a cluster the executor is that of dask.
"""

from __future__ import annotations

import multiprocessing
import os
import sys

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
    """What identifies the sources of the test image, and their peaks"""
    sources = sf.SourceFinder().find_sources_in_image(
        IMAGE, executor=executor, **OPTIONS
    )
    return [
        (type(s).__name__, s.island, getattr(s, "source", None), s.flags, s.peak_flux)
        for s in sources
    ]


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
    if find(client.get_executor()) != expected:
        raise AssertionError("not the sources of a fit without an executor")


def test_a_task_fits_the_islands_as_other_tasks(client, expected):
    """From a task on a worker, which gives its islands to the same cluster"""
    if client.submit(find_from_inside_a_task).result() != expected:
        raise AssertionError("not the sources of a fit without an executor")


def test_a_worker_gets_no_pool_of_processes(client, expected):
    """It is told so, and fits the islands itself"""
    no_pool, sources = client.submit(find_with_a_pool_of_processes).result()
    if not no_pool:
        raise AssertionError("a pool of processes on a worker of dask")
    if sources != expected:
        raise AssertionError("not the sources of a fit without an executor")
