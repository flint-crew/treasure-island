"""BANE, the background and noise estimator, computed with FFTs.

Unlike the original BANE, ``step`` is a downsampling factor and ``box`` the
size of the smoothing kernel. Cubes are measured a plane at a time.
"""

from __future__ import annotations

__author__ = ["Alec Thomson", "Tim Galvin"]

import logging
import multiprocessing as mp
import os
import threading
from collections.abc import Callable
from multiprocessing.pool import ThreadPool
from pathlib import Path
from typing import Any, NamedTuple

import astropy.units as u
import numba as nb
import numpy as np
import rocket_fft  # noqa: F401  (teaches numba numpy.fft)
from astropy.io import fits
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales
from numpy import fft
from numpy.typing import NDArray
from radio_beam import Beam
from radio_beam.beam import NoBeamException
from scipy import ndimage

from AegeanTools import __version__
from AegeanTools.logging import logger

# numba's workqueue threading layer aborts if two threads run parallel kernels
# at once. Global so every thread shares the one lock.
PARALLEL_KERNEL_LOCK = threading.Lock()


class FFTBANEOptions(NamedTuple):
    """Options for ``robust_bane``"""

    step_size: int | None = None
    """Downsampling factor in pixels. None uses 3 beams; a negative value sets the beams per step"""
    box_size: int | None = None
    """Convolution kernel size in pixels. None uses 10 beams; a negative value sets the beams per box"""
    clip_sigma: float = 5.0
    """Pixels above this SNR are replaced by noise before the background is fitted"""
    seed: int = 1234
    """Seeds the noise clipped pixels are filled with, so a rerun reproduces the maps"""
    invalidate_zeros: bool = True
    """Treat pixels of exactly 0.0 as blank"""
    kernel: str = "gauss"
    """Shape of the smoothing kernel, sized by ``box_size``: ``gauss`` or ``tophat``"""


def header_beam_is_usable(header: fits.Header | dict[str, Any]) -> bool:
    """Whether the header records a beam with a real, finite size"""
    try:
        beam = Beam.from_fits_header(header)
    except (NoBeamException, KeyError, ValueError):
        return False
    # A blank channel is marked with a beam of zero, or the smallest positive float32
    blank = float(np.finfo(np.float32).tiny)
    major, minor = beam.major.to_value(u.arcsec), beam.minor.to_value(u.arcsec)
    finite = np.isfinite([major, minor, beam.pa.value]).all()
    return bool(finite and major > blank and minor > blank)


@nb.njit(fastmath=True, cache=True)
def _ft_kernel(kernel: NDArray[np.float64], shape: tuple) -> NDArray[np.complex128]:
    """FFT of `kernel`, zero-padded out to `shape`"""
    return fft.rfft2(kernel, s=shape)


@nb.njit(
    nb.float64[:, :](
        nb.float64[:, :],
        nb.types.UniTuple(nb.int64, 2),
    ),
    fastmath=True,
    cache=True,
)
def pad_reflect(
    array: NDArray[np.float64],
    pad_width: tuple[int, int],
) -> NDArray[np.float64]:
    """``np.pad(array, pad_width, mode="reflect")``, in a form numba can compile"""
    nx, ny = array.shape
    px, py = pad_width

    padded = np.empty((nx + 2 * px, ny + 2 * py), dtype=array.dtype)
    padded[px : px + nx, py : py + ny] = array

    for i in range(px):
        padded[px - 1 - i, py : py + ny] = array[i + 1, :]
        padded[nx + px + i, py : py + ny] = array[nx - 2 - i, :]

    for j in range(py):
        padded[:, py - 1 - j] = padded[:, py + j + 1]
        padded[:, ny + py + j] = padded[:, ny + py - 2 - j]

    return padded


@nb.njit(
    nb.float64[:, :](nb.float64[:, :], nb.float64[:, :]),
    fastmath=True,
    cache=True,
)
def fft_average(
    image: NDArray[np.float64], kernel: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Convolve `image` by `kernel`, normalised so a flat image is unchanged"""
    pad_x, pad_y = kernel.shape
    image_padded = pad_reflect(array=image, pad_width=(pad_x, pad_y))

    image_fft = fft.rfft2(image_padded)
    kernel_fft = _ft_kernel(kernel, shape=image_padded.shape)
    smooth = fft.irfft2(image_fft * kernel_fft, s=image_padded.shape) / kernel.sum()

    # The kernel is padded from index zero, so the result is shifted half a kernel
    nx, ny = image.shape
    start_x, start_y = pad_x + pad_x // 2, pad_y + pad_y // 2
    return smooth[start_x : start_x + nx, start_y : start_y + ny]


@nb.njit(
    nb.types.UniTuple(nb.float32[:, :], 2)(
        nb.float32[:, :], nb.float32[:, :], nb.float32[:, :]
    ),
    # Not fastmath, which may assume no NaNs, as they mark what is blank here
    cache=True,
)
def bane_fft(
    image: NDArray[np.float32],
    kernel: NDArray[np.float32],
    valid: NDArray[np.float32],
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Background and RMS of `image`, which must be zero wherever `valid` is"""
    # An FFT's rounding error spreads from the loudest region across the whole
    # image, which in float32 can exceed the variance of the quiet parts
    image64, kernel64 = image.astype(np.float64), kernel.astype(np.float64)

    weight = fft_average(valid.astype(np.float64), kernel64)
    # Half the least a single valid node can add, as anything below is rounding error
    least = np.where(kernel64 > 0, kernel64, np.inf).min()
    weight_floor = 0.5 * least / kernel64.sum()
    weight = np.where(weight > weight_floor, weight, np.nan)

    mean = fft_average(image64, kernel64) / weight
    # Selected rather than multiplied by `valid`, as NaN * 0 is NaN
    resid = np.where(valid > 0, (image64 - mean) ** 2, 0.0)
    rms = np.sqrt(fft_average(resid, kernel64) / weight)

    return mean.astype(np.float32), rms.astype(np.float32)


def tophat_kernel(diameter: int) -> NDArray[np.float32]:
    """Circular tophat kernel of `diameter` pixels"""
    radius = diameter // 2
    kernel = np.zeros((radius * 2 + 1, radius * 2 + 1), dtype=np.float32)
    xx = np.arange(-radius, radius + 1)
    X, Y = np.meshgrid(xx, xx)
    kernel[radius**2 >= X**2 + Y**2] = 1
    return kernel


def gaussian_kernel(fwhm: int) -> NDArray[np.float32]:
    """Gaussian kernel of `fwhm` pixels"""
    xx = np.arange(-fwhm, fwhm + 1)
    X, Y = np.meshgrid(xx, xx)
    kernel = np.exp(-4 * np.log(2) * (X**2 + Y**2) / fwhm**2)
    return kernel.astype(np.float32)


def get_kernel(
    header: fits.Header | dict[str, Any],
    step_size: int | None = None,
    box_size: int | None = None,
    kernel_func: Callable[[int], NDArray[np.float32]] = gaussian_kernel,
) -> tuple[NDArray[np.float32], int]:
    """The convolution kernel and downsampling factor, in pixels.

    A size that is None or negative is taken from the beam: 3 beams for the
    step and 10 for the box, or ``abs(value)`` beams when negative.

    Args:
        header (fits.Header | dict[str, Any]): Header of the image, for the beam and pixel scale
        step_size (int | None, optional): Downsampling factor in pixels. Defaults to 3 beams.
        box_size (int | None, optional): Kernel size in pixels. Defaults to 10 beams.
        kernel_func (Callable, optional): Kernel shape. Defaults to ``gaussian_kernel``.

    Returns:
        tuple[NDArray[np.float32], int]: The kernel, peak-normalised, and the step size in pixels
    """
    if step_size is None or step_size < 0 or box_size is None or box_size < 0:
        try:
            beam = Beam.from_fits_header(header)
            scales = proj_plane_pixel_scales(WCS(header)) * u.deg / u.pixel
            pix_per_beam = beam.minor / scales.min()
        except (ValueError, NoBeamException) as error:
            msg = "Could not parse beam from header - try specifying step size"
            raise ValueError(msg) from error
        logger.info(f"{beam!r}, {pix_per_beam:0.1f} pixels per beam")

    if step_size is None or step_size < 0:
        nbeam_step = 3 if step_size is None else abs(step_size)
        step_size_pix = int(np.ceil((nbeam_step * pix_per_beam).to(u.pix).value))
    else:
        step_size_pix = step_size

    if box_size is None or box_size < 0:
        nbeam_box = 10 if box_size is None else abs(box_size)
        scaler = step_size_pix if step_size_pix > 0 else 1
        box_size_pix = abs(int(np.ceil(pix_per_beam.value * nbeam_box / scaler)))
    else:
        box_size_pix = box_size

    logger.info(f"BANE {step_size_pix=} {box_size_pix=} (box is post-downsampling)")

    kernel = kernel_func(box_size_pix)
    kernel /= kernel.max()

    return kernel, step_size_pix


def _downsample_slices(
    shape: tuple[int, int], step_size_pix: int
) -> tuple[slice, slice]:
    """Slices taking every `step_size_pix` pixel from `step_size_pix` on, an even count"""
    slices = []
    for length in (shape[0], shape[1]):
        stop = length - step_size_pix
        while (stop // step_size_pix) % 2 != 0:
            stop -= 1
        slices.append(slice(step_size_pix, stop, step_size_pix))
    return slices[0], slices[1]


@nb.njit(parallel=True, cache=True)
def bilinear_upsample(
    grid: NDArray[np.float32], start: float, step: float, shape: tuple[int, int]
) -> NDArray[np.float32]:
    """Interpolate `grid`, sampled at pixels `start + k * step`, onto `shape`"""
    axes = []
    for axis in range(2):
        n = grid.shape[axis]
        position = (np.arange(shape[axis]) - start) / step
        position = np.minimum(np.maximum(position, 0.0), n - 1)
        lower = np.minimum(position.astype(np.int64), max(n - 2, 0))
        axes.append((lower, np.minimum(lower + 1, n - 1), position - lower))
    (y0, y1, wy), (x0, x1, wx) = axes[0], axes[1]

    out = np.empty(shape, dtype=np.float32)
    n_chunks = 64
    for chunk in nb.prange(n_chunks):
        # Rows between the same two grid rows share their interpolation along x
        top, bottom = np.empty(shape[1]), np.empty(shape[1])
        previous = -1
        for i in range(
            shape[0] * chunk // n_chunks, shape[0] * (chunk + 1) // n_chunks
        ):
            a, b, fy = y0[i], y1[i], wy[i]
            if a != previous:
                for j in range(shape[1]):
                    c, d, fx = x0[j], x1[j], wx[j]
                    # As weights, since the difference of two large values can
                    # overflow float32
                    top[j] = (1 - fx) * grid[a, c] + fx * grid[a, d]
                    bottom[j] = (1 - fx) * grid[b, c] + fx * grid[b, d]
                previous = a
            for j in range(shape[1]):
                out[i, j] = (1 - fy) * top[j] + fy * bottom[j]
    return out


@nb.njit(cache=True)
def clipped_stats(values: NDArray[np.float32]) -> tuple[float, float]:
    """Median and MAD-based sigma of sorted `values`, clipped at 3 sigma until stable"""
    lo, hi = 0, len(values)
    centre, spread = np.nan, np.nan
    for _ in range(5):
        n = hi - lo
        mid = lo + n // 2
        centre = values[mid] if n % 2 else 0.5 * (values[mid - 1] + values[mid])

        # The MAD, walking outward from the centre through the sorted window
        left = np.searchsorted(values[lo:hi], centre) + lo - 1
        right = left + 1
        distances = np.empty(n // 2 + 1, dtype=np.float64)
        for k in range(n // 2 + 1):
            if right >= hi or (
                left >= lo and centre - values[left] <= values[right] - centre
            ):
                distances[k] = centre - values[left]
                left -= 1
            else:
                distances[k] = values[right] - centre
                right += 1
        mad = (
            distances[n // 2]
            if n % 2
            else 0.5 * (distances[n // 2 - 1] + distances[n // 2])
        )
        spread = 1.4826 * mad

        new_lo = np.searchsorted(values, centre - 3 * spread, side="left")
        new_hi = np.searchsorted(values, centre + 3 * spread, side="right")
        new_lo, new_hi = max(new_lo, lo), min(new_hi, hi)
        if (new_lo == lo and new_hi == hi) or new_hi - new_lo < 2:
            break
        lo, hi = new_lo, new_hi
    return centre, spread


@nb.njit(parallel=True, cache=True)
def box_stats(
    image: NDArray[np.float32],
    nan_mask: NDArray[np.bool_],
    step: int,
    box: int,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Clipped median and sigma of a `box`-wide square every `step` pixels.

    About 20 by 20 pixels are sampled from each box. NaN where fewer than 30
    of them are valid.
    """
    n_y, n_x = max(image.shape[0] // step, 1), max(image.shape[1] // step, 1)
    half, stride = box // 2, max(1, box // 20)
    median = np.full((n_y, n_x), np.nan, dtype=np.float32)
    sigma = np.full((n_y, n_x), np.nan, dtype=np.float32)
    for row in nb.prange(n_y):
        values = np.empty((box // stride + 1) ** 2, dtype=np.float32)
        centre_y = row * step + step // 2
        for col in range(n_x):
            centre_x = col * step + step // 2
            count = 0
            for y in range(
                max(centre_y - half, 0),
                min(centre_y + half + 1, image.shape[0]),
                stride,
            ):
                for x in range(
                    max(centre_x - half, 0),
                    min(centre_x + half + 1, image.shape[1]),
                    stride,
                ):
                    if not nan_mask[y, x]:
                        values[count] = image[y, x]
                        count += 1
            if count >= 30:
                median[row, col], sigma[row, col] = clipped_stats(
                    np.sort(values[:count])
                )
    return median, sigma


def local_seed(
    image: NDArray[np.float32],
    nan_mask: NDArray[np.bool_],
    step: int,
    box: int,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Background and RMS every `step` pixels, from the clipped statistics of
    overlapping boxes.

    What the first round clips against. Anything of either sign covering a
    small part of a box is clipped as a source, and a loud region filling most
    of one is measured as noise.
    """
    with PARALLEL_KERNEL_LOCK:
        median, sigma = box_stats(image, nan_mask, step, box)

    unmeasured = ~np.isfinite(sigma)
    if unmeasured.all():
        median[:], sigma[:] = clipped_stats(np.sort(image[~nan_mask]))
    elif unmeasured.any():
        _, nearest = ndimage.distance_transform_edt(unmeasured, return_indices=True)
        median, sigma = median[tuple(nearest)], sigma[tuple(nearest)]

    return median, sigma


def bane_round(
    image: NDArray[np.float32],
    nan_mask: NDArray[np.bool_],
    background: NDArray[np.float32],
    rms: NDArray[np.float32],
    kernel: NDArray[np.float32],
    clip_sigma: float,
    rng: np.random.Generator,
    round_number: int,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Clip sources against `background` and `rms`, refill them with noise, smooth"""
    with np.errstate(invalid="ignore", divide="ignore"):
        # In place, to hold one temporary rather than three
        deviation = image - background
        np.abs(deviation, out=deviation)
        deviation /= rms
        source_mask = deviation > clip_sigma
    del deviation
    source_mask[nan_mask] = False

    n_source = int(source_mask.sum())
    logger.info(
        f"BANE round {round_number}: refilling {n_source} "
        f"({n_source / image.size * 100:0.1f}%) source pixels with noise"
    )

    clipped = np.where(nan_mask, np.float32(0.0), image)
    clipped[source_mask] = (
        background[source_mask]
        + rng.normal(loc=0, scale=1, size=n_source) * rms[source_mask]
    )

    smooth_background, smooth_rms = bane_fft(
        clipped, kernel, (~nan_mask).astype(np.float32)
    )

    # An RMS of zero makes every pixel there look infinitely significant, so a node
    # with nothing usable keeps what this round was given
    unmeasured = ~(smooth_rms > 0)
    smooth_background[unmeasured] = background[unmeasured]
    smooth_rms[unmeasured] = rms[unmeasured]

    return smooth_background, smooth_rms


def _needs_a_beam(fft_bane_options: FFTBANEOptions) -> bool:
    """Whether ``get_kernel`` will read the beam, rather than take both sizes as given"""
    step_size, box_size = fft_bane_options.step_size, fft_bane_options.box_size
    return step_size is None or step_size < 0 or box_size is None or box_size < 0


def robust_bane(
    image: NDArray[np.float32],
    header: fits.Header | dict[str, Any],
    fft_bane_options: FFTBANEOptions | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Background and RMS maps of a single image plane.

    Two rounds: the first clips against ``local_seed``, the second against the
    first's maps. Non-finite pixels are blank, as are zeros unless
    ``invalidate_zeros`` is unset. A plane that is all blank, or has no usable
    beam when one is needed, gets blank maps. The RMS is blank wherever it has
    nothing to measure, as with a plane of one value, and is otherwise positive.

    Peaks at roughly three times the plane in memory.

    Args:
        image (NDArray[np.float32]): The image plane to measure
        header (fits.Header | dict[str, Any]): Its header, for the beam and pixel scale
        fft_bane_options (FFTBANEOptions | None, optional): Step, box, kernel, clip, seed and zero blanking. Defaults to ``FFTBANEOptions()``.

    Returns:
        tuple[NDArray[np.float32], NDArray[np.float32]]: Background and RMS, shaped like `image`
    """
    fft_bane_options = fft_bane_options or FFTBANEOptions()

    if _needs_a_beam(fft_bane_options) and not header_beam_is_usable(header=header):
        logger.warning("No usable beam to size the BANE kernel, returning blank maps")
        blank = np.full_like(image, np.nan, dtype=np.float32)
        return blank, blank.copy()

    kernel, step_size_pix = get_kernel(
        header=header,
        step_size=fft_bane_options.step_size,
        box_size=fft_bane_options.box_size,
        kernel_func=(
            tophat_kernel if fft_bane_options.kernel == "tophat" else gaussian_kernel
        ),
    )

    image = np.asarray(image, dtype=np.float32)

    nan_mask = ~np.isfinite(image)
    if fft_bane_options.invalidate_zeros:
        # Mosaics made by linmos are padded with zeros, not NaNs
        nan_mask |= image == 0.0

    if nan_mask.all():
        logger.warning("Every pixel of the plane is blank, returning blank maps")
        blank = np.full_like(image, np.nan, dtype=np.float32)
        return blank, blank.copy()

    # Only the pixels that are smoothed are clipped, so the rounds never see the rest
    y_slice, x_slice = (
        _downsample_slices(image.shape, step_size_pix)
        if step_size_pix > 0
        else (slice(None), slice(None))
    )
    downsampled = np.ascontiguousarray(image[y_slice, x_slice])
    downsampled_nan_mask = np.ascontiguousarray(nan_mask[y_slice, x_slice])

    # pad_reflect has no bounds checks, so would read off the end instead
    if any(pad >= length for pad, length in zip(kernel.shape, downsampled.shape)):
        msg = (
            f"A {kernel.shape} kernel does not fit the {downsampled.shape} image it "
            "smooths. Lower step_size so less is downsampled away, or box_size "
            "for a smaller kernel."
        )
        raise ValueError(msg)

    # Four seeds across a box are enough, however small the step is. With fewer,
    # the maps change around sources that are nearly too large to clip
    seed_box = kernel.shape[0] * max(step_size_pix, 1) // 2
    seed_step = max(
        step_size_pix if step_size_pix > 0 else kernel.shape[0] // 2, seed_box // 4
    )
    seed = local_seed(image=image, nan_mask=nan_mask, step=seed_step, box=seed_box)

    # From the seed grid to the downsampled one, in units of downsampled pixels
    node_step = max(step_size_pix, 1)
    first_node = max(step_size_pix, 0)
    with PARALLEL_KERNEL_LOCK:
        background, rms = [
            bilinear_upsample(
                grid,
                (seed_step // 2 - first_node) / node_step,
                seed_step / node_step,
                downsampled.shape,
            )
            for grid in seed
        ]

    rng = np.random.default_rng(fft_bane_options.seed)
    for round_number in (1, 2):
        background, rms = bane_round(
            image=downsampled,
            nan_mask=downsampled_nan_mask,
            background=background,
            rms=rms,
            kernel=kernel,
            clip_sigma=fft_bane_options.clip_sigma,
            rng=rng,
            round_number=round_number,
        )

    if step_size_pix > 0:
        with PARALLEL_KERNEL_LOCK:
            background, rms = [
                bilinear_upsample(
                    grid, float(step_size_pix), float(step_size_pix), image.shape
                )
                for grid in (background, rms)
            ]

    background[nan_mask] = np.nan
    rms[nan_mask | (rms <= 0)] = np.nan

    return background, rms


def init_outputs(
    fits_file: Path,
    ext: int = 0,
) -> list[Path]:
    """Create empty ``_rms.fits`` and ``_bkg.fits`` files shaped like `fits_file`

    Args:
        fits_file (Path): Input FITS file
        ext (int, optional): HDU extension. Defaults to 0.

    Returns:
        list[Path]: The RMS and background files
    """
    logger.info("Initializing output files")
    out_files: list[Path] = []
    with fits.open(fits_file, memmap=True, mode="denywrite") as hdul:
        header = hdul[ext].header
    # Create an arbitrarily large file without holding it in memory
    for suffix in ("rms", "bkg"):
        out_file = Path(fits_file.as_posix().replace(".fits", f"_{suffix}.fits"))
        if out_file.exists():
            logger.warning(f"Removing existing {out_file}")
            os.remove(out_file)

        header.tofile(out_file)
        shape = tuple(header[f"NAXIS{ii}"] for ii in range(1, header["NAXIS"] + 1))
        with open(out_file, "rb+") as fobj:
            fobj.seek(
                len(header.tostring())
                + (np.prod(shape) * np.abs(header["BITPIX"] // 8))
                - 1
            )
            fobj.write(b"\0")

        logger.info(f"Created {out_file}")
        out_files.append(out_file)
    return out_files


def write_outputs(
    out_files: list[Path],
    mean: NDArray[np.float32],
    rms: NDArray[np.float32],
) -> None:
    """Write the background and RMS maps to the files from ``init_outputs``"""
    rms_file, bkg_file = out_files
    for path, data in ((rms_file, rms), (bkg_file, mean)):
        with fits.open(path, memmap=True, mode="update") as hdul:
            hdul[0].data = data.reshape(hdul[0].data.shape)
            hdul.flush()
        logger.info(f"Wrote {path}")


def bane_2d(
    image: NDArray[np.float32],
    header: fits.Header | dict[str, Any],
    out_files: list[Path],
    fft_bane_options: FFTBANEOptions | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Measure a single image plane and write its maps"""
    logger.info(f"Running BANE on image {image.shape}")
    bkg, rms = robust_bane(
        image=np.squeeze(image), header=header, fft_bane_options=fft_bane_options
    )
    write_outputs(out_files, bkg, rms)

    return bkg, rms


def bane_3d_loop(
    plane: NDArray[np.float32],
    idx: int,
    header: fits.Header | dict[str, Any],
    out_files: list[Path],
    ext: int = 0,
    fft_bane_options: FFTBANEOptions | None = None,
) -> None:
    """Measure plane `idx` of a cube and write it into the output files"""
    rms_file, bkg_file = out_files
    with (
        fits.open(rms_file, memmap=True, mode="update") as rms_hdul,
        fits.open(bkg_file, memmap=True, mode="update") as bkg_hdul,
    ):
        # Flattened to planes, as the files may carry a Stokes axis the cube does not
        rms, bkg = [
            hdul[ext].data.reshape((-1, *hdul[ext].data.shape[-2:]))
            for hdul in (rms_hdul, bkg_hdul)
        ]
        logger.info(f"Running BANE on plane {idx}")
        bkg[idx], rms[idx] = robust_bane(
            image=plane, header=header, fft_bane_options=fft_bane_options
        )
        rms_hdul.flush()
        bkg_hdul.flush()
    logger.info(f"Finished BANE on plane {idx}")


def bane_3d(
    cube: NDArray[np.float32],
    header: fits.Header | dict[str, Any],
    out_files: list[Path],
    ext: int = 0,
    ncores: int | None = None,
    fft_bane_options: FFTBANEOptions | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Measure every plane of a cube, in parallel, and write the maps"""
    logger.info(f"Running BANE on cube {cube.shape}")
    ncores = ncores if ncores else mp.cpu_count()
    logger.info(f"Running BANE with {ncores} cores")
    with ThreadPool(ncores) as pool:
        pool.starmap(
            bane_3d_loop,
            [
                (cube[ii], ii, header, out_files, ext, fft_bane_options)
                for ii in range(cube.shape[0])
            ],
        )

    logger.info("Finished BANE on cube")
    rms_file, bkg_file = out_files
    with (
        fits.open(rms_file, memmap=True, mode="denywrite") as rms_hdul,
        fits.open(bkg_file, memmap=True, mode="denywrite") as bkg_hdul,
    ):
        rms = rms_hdul[ext].data
        bkg = bkg_hdul[ext].data
    return bkg, rms


def fits_idx_to_np(
    fits_idx: int,
    header: fits.Header | dict[str, Any],
) -> int:
    """Convert a 1-based FITS axis number to a numpy axis index"""
    return header["NAXIS"] - fits_idx


def find_stokes_axis(header: fits.Header | dict[str, Any]) -> int:
    """The numpy index of the Stokes axis"""
    for ii in range(1, header["NAXIS"] + 1):
        if header[f"CTYPE{ii}"] == "STOKES":
            return fits_idx_to_np(ii, header)
    msg = "No Stokes axis found"
    raise ValueError(msg)


def main(
    fits_file: Path,
    ext: int = 0,
    ncores: int | None = None,
    all_in_mem: bool = False,
    fft_bane_options: FFTBANEOptions | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Write ``_bkg.fits`` and ``_rms.fits`` maps beside a FITS image or cube.

    Args:
        fits_file (Path): FITS image or cube to measure
        ext (int, optional): HDU extension. Defaults to 0.
        ncores (int | None, optional): Planes of a cube measured at once. Defaults to all cores.
        all_in_mem (bool, optional): Read the whole image into memory first. Defaults to False.
        fft_bane_options (FFTBANEOptions | None, optional): Step, box, kernel, clip, seed and zero blanking. Defaults to ``FFTBANEOptions()``.

    Returns:
        tuple[NDArray[np.float32], NDArray[np.float32]]: Background and RMS maps
    """
    logger.info("Starting BANE (tools will be compiled...)")
    out_files = init_outputs(fits_file, ext=ext)
    logger.info(f"Opening FITS file {fits_file}")
    with fits.open(fits_file, memmap=True, mode="denywrite") as hdul:
        data = hdul[ext].data
        header = hdul[ext].header

    if all_in_mem:
        logger.warning("Loading entire image into memory!")
        data = np.array(data, dtype=np.float32)

    is_stokes_cube = len(data.shape) > 3 and data.shape[-1] > 1
    is_cube = len(data.shape) == 3

    if is_stokes_cube:
        logger.info("Detected Stokes cube")

        stokes_axis = find_stokes_axis(header)
        if data.shape[stokes_axis] != 1:
            msg = "Stokes cube not implemented"
            raise NotImplementedError(msg)

        slices: list[slice | int] = [slice(None)] * len(data.shape)
        slices[stokes_axis] = 0
        data = data[tuple(slices)]
        is_cube = True

    if is_cube:
        logger.info("Detected cube")
        bkg, rms = bane_3d(
            cube=data,
            header=header,
            out_files=out_files,
            ext=ext,
            ncores=ncores,
            fft_bane_options=fft_bane_options,
        )

    else:
        logger.info("Detected 2D image")
        bkg, rms = bane_2d(
            image=data,
            header=header,
            out_files=out_files,
            fft_bane_options=fft_bane_options,
        )

    logger.info("Done")

    return bkg, rms


def cli() -> int:
    """Command line entry point"""
    import argparse

    parser = argparse.ArgumentParser(
        description=__doc__,
    )
    parser.add_argument(
        "fits_file",
        type=str,
        help="Input FITS file",
    )
    parser.add_argument(
        "--ext",
        type=int,
        default=0,
        help="HDU extension",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Debug mode",
    )
    parser.add_argument(
        "--step-size",
        type=int,
        default=None,
        help="Step size for BANE (i.e. downsampling factor). Negative values will be interpreted as number of beams per step. Set to 0 for no downsampling.",
    )
    parser.add_argument(
        "--box-size",
        type=int,
        default=None,
        help="Box size for BANE (i.e. kernel size). Negative values will be interpreted as number of beams per box.",
    )
    parser.add_argument(
        "--ncores",
        type=int,
        default=None,
        help="Number of cores to use (only speeds up cube processing). Default is all cores.",
    )
    parser.add_argument(
        "--kernel",
        type=str,
        default="gauss",
        choices=["gauss", "tophat"],
        help="Kernel to use for convolution",
    )
    parser.add_argument(
        "--clip-sigma",
        type=float,
        default=5.0,
        help="Pixels above this SNR are replaced by noise before the background is fitted",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1234,
        help="Seed for the noise that replaces clipped pixels",
    )
    parser.add_argument(
        "--keep-zeros",
        action="store_true",
        help="Measure pixels of exactly 0.0 as data, rather than as blank",
    )
    parser.add_argument(
        "--all-in-mem",
        action="store_true",
        help="Load entire image into memory",
    )
    parser.add_argument(
        "-v",
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    args = parser.parse_args()

    logger.setLevel(logging.DEBUG if args.debug else logging.INFO)
    logger.info(f"This is BANE_fft {__version__}")

    _ = main(
        Path(args.fits_file),
        ext=args.ext,
        ncores=args.ncores,
        all_in_mem=args.all_in_mem,
        fft_bane_options=FFTBANEOptions(
            step_size=args.step_size,
            box_size=args.box_size,
            clip_sigma=args.clip_sigma,
            seed=args.seed,
            invalidate_zeros=not args.keep_zeros,
            kernel=args.kernel,
        ),
    )

    return 0


if __name__ == "__main__":
    cli()
