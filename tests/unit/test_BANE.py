#! /usr/bin/env python
"""
Test BANE.py
"""
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits

from AegeanTools import BANE

__author__ = "Paul Hancock"


def test_sigmaclip():
    """Test the sigmaclipping"""
    # normal usage case
    data = np.ones(100)
    if not BANE.sigmaclip(data, 3, 4, reps=4)[0] == 1.0:
        raise AssertionError()

    data[13] = np.nan
    if not BANE.sigmaclip(data, 3, 4, reps=4)[0] == 1.0:
        raise AssertionError()

    # test empty list
    if not np.isnan(BANE.sigmaclip(np.array([]), 0, 3)[0]):
        raise AssertionError()


def simple_sigmaclip(arr, lo, hi, reps=10):
    """A simple but slow version of sigma clipping, to compare with"""
    arr = arr[np.isfinite(arr)]
    if len(arr) < 1:
        return np.nan, np.nan
    mean, std = np.mean(arr), np.std(arr)
    for _ in range(reps):
        clipped = arr[(arr > mean - std * lo) & (arr < mean + std * hi)]
        if len(clipped) < 1 or len(clipped) == len(arr):
            break
        arr = clipped
        mean, std = np.mean(arr), np.std(arr)
    return mean, std


def test_clip_box():
    """Test that clipping within a box agrees with the simple version"""
    rng = np.random.default_rng(0)
    image = rng.normal(size=(60, 70))
    sources = image + 50 * (rng.random(image.shape) > 0.97)
    blanks = np.where(rng.random(image.shape) > 0.5, np.nan, sources)
    infinite = np.where(rng.random(image.shape) > 0.9, np.inf, blanks)
    images = {
        "noise": image,
        "sources": sources,
        "blanks": blanks,
        "infinite": np.where(rng.random(image.shape) > 0.9, -np.inf, infinite),
        "tiny values": sources * 1e-9,
        "large offset": sources + 1e6,
        "skewed": np.exp(2 * image),
        "constant": np.full(image.shape, 0.1),
        "all blank": np.full(image.shape, np.nan),
        "one pixel": np.where(np.arange(70) == 30, 5.0, np.nan) * np.ones((60, 1)),
    }
    boxes = [(0, 60, 0, 70), (10, 40, 25, 33), (5, 6, 0, 70), (59, 60, 69, 70)]
    boxes += [(20, 20, 0, 70), (0, 60, 30, 30)]  # these are empty
    for name, data in images.items():
        for box in boxes:
            for lo, hi, reps in [(3, 3, 10), (2, 4, 10), (1.5, 1.5, 2), (3, 3, 0)]:
                found = BANE.clip_box(data, *box, float(lo), float(hi), reps)
                pixels = data[box[0] : box[1], box[2] : box[3]]
                expected = simple_sigmaclip(pixels, lo, hi, reps)
                scale = np.nanmax(np.abs([1e-300, *expected]))
                if not np.allclose(
                    found, expected, rtol=1e-9, atol=1e-12 * scale, equal_nan=True
                ):
                    raise AssertionError(f"{name} {box}: {found} != {expected}")


def test_filter_image():
    """Test filter image"""
    # data = np.random.random((30, 30), dtype=np.float32)
    fname = "tests/test_files/1904-66_SIN.fits"
    outbase = "dlme"
    rms = outbase + "_rms.fits"
    bkg = outbase + "_bkg.fits"
    # hdu = fits.getheader(fname)
    # shape = hdu[0]['NAXIS1'], hdu[0]['NAXIS2']
    BANE.filter_image(
        fname, step_size=(10, 10), box_size=(100, 100), cores=2, out_base=outbase
    )
    if not os.path.exists(rms):
        raise AssertionError()

    os.remove(rms)
    if not os.path.exists(bkg):
        raise AssertionError()

    os.remove(bkg)
    BANE.filter_image(fname, cores=2, out_base=outbase, twopass=True, compressed=True)
    if not os.path.exists(rms):
        raise AssertionError()

    os.remove(rms)
    if not os.path.exists(bkg):
        raise AssertionError()

    os.remove(bkg)


def test_ND_images():
    """Test that ND images are treated correctly"""
    fbase = "tests/test_files/small_{0}D.fits"
    outbase = "dlme"
    rms = outbase + "_rms.fits"
    bkg = outbase + "_bkg.fits"
    # this should work just fine, but trigger different NAXIS checks
    for fname in [fbase.format(n) for n in [3, 4]]:
        BANE.filter_image(fname, out_base=outbase)
        os.remove(rms)
        os.remove(bkg)

    fname = fbase.format(5)
    try:
        BANE.filter_image(fname, out_base=outbase)
    except Exception as e:
        pass
    else:
        raise AssertionError("BANE failed on 5d image in unexpected way")


def test_slice():
    """
    Test the BANE will give correct results when run with the slice option
    """
    fname = "tests/test_files/1904-66_SIN_3d.fits"
    # don't crash and die
    try:
        for index in [0, 1, 2]:
            BANE.filter_image(fname, out_base=None, nslice=1, cube_index=0)
    except Exception as e:
        raise AssertionError("Error on cube_index {0}:\n{1}".format(index, e))

    # die niecely when using an invalid cube_index
    try:
        BANE.filter_image(fname, out_base=None, nslice=1, cube_index=3)
    except Exception as e:
        raise AssertionError("BANE didn't die safely with cube_index=3")


def test_quantitative():
    """Test that the images are equal to a pre-calculated version"""
    fbase = "tests/test_files/1904-66_SIN"
    outbase = "dlme"
    BANE.filter_image(fbase + ".fits", out_base=outbase, cores=2, nslice=2)

    rms = outbase + "_rms.fits"
    bkg = outbase + "_bkg.fits"
    ref_rms = fbase + "_rms.fits"
    ref_bkg = fbase + "_bkg.fits"

    r1 = fits.getdata(rms)
    r2 = fits.getdata(ref_rms)
    b1 = fits.getdata(bkg)
    b2 = fits.getdata(ref_bkg)
    os.remove(rms)
    os.remove(bkg)
    if not np.allclose(r1, r2, atol=0.01, equal_nan=True):
        raise AssertionError("rms is wrong {0}".format(np.nanmax(np.abs(r1 - r2))))

    if not np.allclose(b1, b2, atol=0.01, equal_nan=True):
        raise AssertionError("bkg is wrong {0}".format(np.nanmax(np.abs(b1 - b2))))

    return


def test_BSCALE():
    """Test that BSCALE present and not 1.0 is handled properly"""
    fbase = "tests/test_files/1904-66_SIN"
    outbase = "dlme"
    hdu = fits.open(fbase + ".fits")
    hdu[0].header["BSCALE"] = 1.0
    hdu.writeto("dlme.fits")
    try:
        BANE.filter_image(outbase + ".fits", out_base=outbase, cores=1, nslice=1)
    except ValueError:
        raise AssertionError("BSCALE=1.0 causes crash")
    finally:
        os.remove("dlme.fits")

    hdu[0].header["BSCALE"] = 2.0
    hdu.writeto("dlme.fits")
    try:
        BANE.filter_image(outbase + ".fits", out_base=outbase, cores=1, nslice=1)
    except ValueError:
        raise AssertionError("BSCALE=2.0 causes crash")
    finally:
        os.remove("dlme.fits")
    return


def test_sigma_filter_barrier_race():
    """
    A worker that is slow to leave the first barrier must not disturb one that
    is already waiting at the second. This used to leave BANE hanging forever.
    """
    shape = (40, 40)
    fits.writeto("race.fits", np.random.default_rng(0).normal(size=shape))

    class SlowFirstBarrier(threading.Barrier):
        """Hold back one worker until the other is at the second barrier"""

        held = False

        def wait(self, timeout=None):
            i = super().wait(timeout)
            if i == 0 and not self.held:
                self.held = True
                deadline = time.monotonic() + 10
                while self.n_waiting == 0 and time.monotonic() < deadline:
                    time.sleep(0.01)
            return i

    # run the workers as threads, with plain buffers as the shared memory
    nbytes = int(np.prod(shape)) * 8
    buffers = {"ibkg_race": bytearray(nbytes), "irms_race": bytearray(nbytes)}
    errors = []

    def work(region):
        try:
            BANE.sigma_filter("race.fits", region, (4, 4), (20, 20), shape, True, 0)
        except Exception as e:
            errors.append(repr(e))

    workers = [
        threading.Thread(target=work, args=(r,), daemon=True)
        for r in [(0, 20), (20, 40)]
    ]
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            BANE,
            "SharedMemory",
            lambda name, create: SimpleNamespace(buf=buffers[name]),
        )
        mp.setattr(BANE, "memory_id", "race")
        # the timeout turns a hang into a failure
        mp.setattr(BANE, "barrier", SlowFirstBarrier(2, timeout=30))
        for w in workers:
            w.start()
        for w in workers:
            w.join(timeout=90)
    os.remove("race.fits")

    if any(w.is_alive() for w in workers):
        raise AssertionError("workers are stuck")
    if errors:
        raise AssertionError(f"workers failed: {errors}")
    rms = np.frombuffer(buffers["irms_race"], dtype=np.float64)
    if not np.all(rms > 0):
        raise AssertionError("rms was not computed for the whole image")


def run_bane(code):
    """
    Run some python code that uses BANE in a separate process, so that if it
    hangs it can be stopped along with its workers. Return (exit code, output)
    """
    env = dict(os.environ, PYTHONPATH=str(Path(BANE.__file__).parents[1]))
    proc = subprocess.Popen(
        [sys.executable, "-c", "from AegeanTools import BANE\n" + code],
        env=env,
        start_new_session=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        output, _ = proc.communicate(timeout=60)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.communicate()
        raise AssertionError("BANE is stuck")
    return proc.returncode, output


def test_more_stripes_than_cores():
    """
    BANE must finish when the image is split into more stripes than cores
    """
    fits.writeto("stripes.fits", np.random.default_rng(0).normal(size=(51, 40)))
    try:
        returncode, output = run_bane(
            "bkg, rms = BANE.filter_mc_sharemem("
            "'stripes.fits', (4, 4), (20, 20), cores=2, shape=(51, 40), nslice=3)\n"
            "assert (rms > 0).all()\n"
        )
    finally:
        os.remove("stripes.fits")
    if not returncode == 0:
        raise AssertionError(f"BANE failed: {output}")


def test_stripes_do_not_change_result():
    """
    The maps must not depend on the number of stripes. There used to be lines
    in the rms map along the edges of the stripes, when there was a background
    """
    data = np.random.default_rng(0).normal(size=(103, 40))
    data += 2 + np.sin(np.arange(103) / 15)[:, None]
    fits.writeto("edges.fits", data)
    try:
        returncode, output = run_bane(
            "maps = [BANE.filter_mc_sharemem('edges.fits', (4, 4), (20, 20),"
            " cores=n, shape=(103, 40), nslice=n) for n in (1, 2, 3, 5)]\n"
            "for bkg, rms in maps[1:]:\n"
            "    assert (bkg == maps[0][0]).all(), 'the background differs'\n"
            "    assert (rms == maps[0][1]).all(), 'the rms differs'\n"
        )
    finally:
        os.remove("edges.fits")
    if not returncode == 0:
        raise AssertionError(f"BANE failed: {output}")


def test_failed_worker_stops_bane():
    """
    When one worker fails the others must not wait for it forever, and the
    error that is raised must be the one that caused the failure
    """
    # the file has fewer rows than we claim, so only the last stripe fails
    fits.writeto("short.fits", np.random.default_rng(0).normal(size=(52, 40)))
    try:
        returncode, output = run_bane(
            "BANE.filter_mc_sharemem("
            "'short.fits', (4, 4), (20, 20), cores=3, shape=(60, 40))\n"
        )
    finally:
        os.remove("short.fits")
    if returncode == 0:
        raise AssertionError("BANE should have failed")
    if "sigma_filter" not in output or "BrokenBarrierError" in output:
        raise AssertionError(f"the cause of the failure is not reported: {output}")


def test_interpolator_diagnostics():
    """A rejected grid should keep scipy's message and add the details"""
    try:
        BANE._interpolator([0, 2, 1], [0, 1, 2], np.zeros((3, 3)))
    except ValueError as e:
        # other software looks for this text in the output of BANE
        for text in ["must be strictly ascending or descending", "rows=[0, 2, 1]"]:
            if text not in str(e):
                raise AssertionError(f"'{text}' is missing from: {e}")
    else:
        raise AssertionError("a bad grid should not be accepted")


if __name__ == "__main__":
    # introspect and run all the functions starting with 'test'
    for f in dir():
        if f.startswith("test"):
            print(f)
            globals()[f]()
