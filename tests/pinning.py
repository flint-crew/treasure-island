"""
Pinned references: what the programs produced when the references were last
updated, kept in ``tests/pinned/reference`` as text.

A pinned test does not say that the numbers are right, which is what the truth
tests are for. It says that they have not moved. A change that is meant to move
them updates the references in the same pull request, with

    pytest tests/pinned tests/invariants --update-pinned

so that the diff of ``tests/pinned/reference`` shows what changed and by how much.

The tolerances are above the differences between machines and below a change of
method: turning the covariance of the pixels off moves the values by 0.2 to 0.5
of their uncertainty. They were set from the catalogues of the test images as
made on macOS (arm64) with five builds of the linear algebra library, and on
Linux (x86_64) with numpy 2.2 to 2.5:

- A component that is alone in its island was the same to 1e-3 of its
  uncertainty everywhere, and to 3e-9 on one machine. Its uncertainties were the
  same to 4e-10 on one machine, and to 1e-4 between macOS and Linux.
- A component that shares its island was not. The fit of a blend inverts a
  matrix that is close to singular, so its values moved by up to 4e-3 of their
  uncertainty and its uncertainties by up to 7e-3 of their value. These get
  looser tolerances.
- The fit of a few blends ends somewhere else altogether on another machine.
  Those islands are listed where the test is, and are only checked to be there.
  When another one turns up, list it too: do not loosen the tolerances for it.
"""

from __future__ import annotations

import collections
import difflib
from pathlib import Path

import numpy as np
import pytest
from astropy.table import Table

REFERENCE = Path(__file__).parent / "pinned" / "reference"

# A value that has an uncertainty may move by this fraction of it
VALUE_TOLERANCE = 1e-3
# and everything else by this fraction of itself
RELATIVE_TOLERANCE = 1e-3
# The same, for a component that shares its island with others
BLENDED_VALUE_TOLERANCE = 2e-2
BLENDED_RELATIVE_TOLERANCE = 5e-2

# Not pinned: uuid is random, and the strings are made from ra and dec, which are
# lon and lat in galactic coordinates
EXCLUDED = ("uuid", "ra_str", "dec_str", "lon_str", "lat_str")
# These are close to zero, so they are compared with the noise as well
FLUX_COLUMNS = ("background", "residual_mean", "residual_std")

HINT = (
    "\nIf the change is intended, update the references with\n"
    "    pytest tests/pinned tests/invariants --update-pinned\n"
    "and describe the change in CHANGELOG.md."
)


def _fail(name, problems):
    lines = [f"{name} differs from its pinned reference:"]
    lines += [f"  {p}" for p in problems]
    pytest.fail("\n".join(lines) + HINT, pytrace=False)


def _missing(path):
    pytest.fail(f"There is no pinned reference {path.name}." + HINT, pytrace=False)


def _has_uncertainty(table, column):
    return "err_" + column in table.colnames


def _is_text(values):
    return values.dtype.kind in "USO"


def _write_table(table, path):
    # enough digits for the tolerances, and no more, so that the references
    # don't change in their last digits from one machine to the next
    table = table.copy()
    for column in table.colnames:
        if table[column].dtype.kind == "f":
            digits = 13 if _has_uncertainty(table, column) else 9
            table[column] = [float(f"{value:.{digits}g}") for value in table[column]]
    path.parent.mkdir(parents=True, exist_ok=True)
    table.write(path, format="ascii.ecsv", overwrite=True)


def _show(key, row):
    return ", ".join(f"{k}={row[k]}" for k in key)


def _blended(table):
    """Which rows are components that share their island with others"""
    if "island" not in table.colnames or "source" not in table.colnames:
        return np.zeros(len(table), dtype=bool)
    islands = table["island"].tolist()
    count = collections.Counter(islands)
    return np.array([count[island] > 1 for island in islands], dtype=bool)


def _compare_tables(new, ref, key, atol=0.0, unstable=()):
    if new.colnames != ref.colnames:
        added = [c for c in new.colnames if c not in ref.colnames]
        removed = [c for c in ref.colnames if c not in new.colnames]
        if added or removed:
            return [f"the columns changed: added {added}, removed {removed}"]
        return [f"the order of the columns changed: {new.colnames}"]

    new_keys = list(zip(*[new[k].tolist() for k in key]))
    ref_keys = list(zip(*[ref[k].tolist() for k in key]))
    if new_keys != ref_keys:
        # a key can be there more than once, so count them
        gained = list(
            (collections.Counter(new_keys) - collections.Counter(ref_keys)).elements()
        )
        lost = list(
            (collections.Counter(ref_keys) - collections.Counter(new_keys)).elements()
        )
        if not gained and not lost:
            return ["the order of the rows changed"]
        return [
            f"the rows changed: {len(ref_keys)} in the reference, {len(new_keys)} now",
            f"gained {len(gained)} {key}: {gained[:8]}",
            f"lost {len(lost)} {key}: {lost[:8]}",
        ]

    noise = 0.0
    if "local_rms" in ref.colnames:
        noise = float(np.nanmedian(np.abs(np.asarray(ref["local_rms"], dtype=float))))
    blended = _blended(ref)
    skipped = np.zeros(len(ref), dtype=bool)
    if len(unstable) > 0:
        skipped = np.isin(np.asarray(ref["island"]), list(unstable))
        absent = [island for island in unstable if island not in ref["island"]]
        if absent:
            return [f"the islands {absent} are listed as unstable, but are not there"]
    value_tolerance = np.where(blended, BLENDED_VALUE_TOLERANCE, VALUE_TOLERANCE)
    relative_tolerance = np.where(
        blended, BLENDED_RELATIVE_TOLERANCE, RELATIVE_TOLERANCE
    )

    problems = []
    for column in ref.colnames:
        if column in key:
            continue
        a, b = np.asarray(new[column]), np.asarray(ref[column])
        size, unit = None, ""
        if _is_text(a) != _is_text(b):
            problems.append(f"{column}: was {b.dtype}, is now {a.dtype}")
            continue
        if _is_text(a) or (a.dtype.kind != "f" and b.dtype.kind != "f"):
            bad = (a != b) & ~skipped
        else:
            a, b = a.astype(float), b.astype(float)
            with np.errstate(invalid="ignore", divide="ignore"):
                delta = np.abs(a - b)
                if column == "pa":
                    # 90 and -90 are the same angle
                    delta = np.minimum(delta, np.abs(180 - delta))
                relative = relative_tolerance * np.abs(b)
                if _has_uncertainty(ref, column):
                    err = np.asarray(ref["err_" + column], dtype=float)
                    known = err > 0
                    tolerance = np.where(known, value_tolerance * err, relative)
                    # the references are not written to more digits than this
                    tolerance = tolerance + 1e-11 * np.abs(b)
                    size = np.where(known, delta / np.where(known, err, 1), np.nan)
                    unit = " of its uncertainty"
                else:
                    tolerance = relative + atol
                    if column in FLUX_COLUMNS:
                        tolerance = tolerance + relative_tolerance * noise
                    size = delta / np.abs(b)
                    unit = " of its value"
                # a == b is for infinities, whose difference is not a number
                same = (a == b) | (np.isnan(a) & np.isnan(b)) | (delta <= tolerance)
            if column == "err_pa":
                # The angle of a round source is not known, and how unknown
                # depends on the last digits of the fit: 1e3 or 1e13 degrees
                same |= (a >= 180) & (b >= 180)
            bad = ~same & ~skipped
        if not np.any(bad):
            continue
        worst = int(np.flatnonzero(bad)[0])
        text = f"{column}: {int(np.sum(bad))} of {len(ref)} rows changed"
        if size is not None and np.any(np.isfinite(size[bad])):
            finite = np.where(np.isfinite(size) & bad, size, -1.0)
            worst = int(np.argmax(finite))
            text += f", by up to {size[worst]:.2g}{unit}"
        text += f" ({_show(key, ref[worst])}: {b[worst]} -> {a[worst]}"
        text += ", in an island of several components)" if blended[worst] else ")"
        problems.append(text)
    return problems


def check_table(table, name, update, key=("island", "source"), atol=0.0, unstable=()):
    """
    Compare a table with its pinned reference, or write the reference.

    A table that has the columns island and source is a catalogue of components.
    Those that share their island with others are compared more loosely: see the
    top of this file.

    Parameters
    ----------
    table : astropy.table.Table
        What the program produced.
    name : str
        The name of the reference, which is kept in ``<name>.ecsv``.
    update : bool
        Write the reference instead of comparing with it.
    key : tuple
        The columns that identify a row. The rows have to be the same ones, in
        the same order.
    atol : float
        How far a number that has no uncertainty may move, as well as by
        RELATIVE_TOLERANCE of itself, for numbers that are close to zero.
    unstable : tuple
        Islands whose fit depends on the machine. Their rows have to be there,
        and are not compared.
    """
    table = table[[c for c in table.colnames if c not in EXCLUDED]]
    table.meta.clear()
    path = REFERENCE / f"{name}.ecsv"
    if update:
        _write_table(table, path)
        return
    if not path.exists():
        _missing(path)
    reference = Table.read(path, format="ascii.ecsv")
    problems = _compare_tables(table, reference, key, atol, unstable)
    if problems:
        _fail(path.name, problems)


def check_array(array, name, update, atol=0.0):
    """
    Compare a 2d array with its pinned reference in ``<name>.txt``, or write the
    reference. atol is how far values that are close to zero may move.
    """
    array = np.asarray(array, dtype=float)
    path = REFERENCE / f"{name}.txt"
    if update:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savetxt(path, array, fmt="%.9g")
        return
    if not path.exists():
        _missing(path)
    ref = np.loadtxt(path, ndmin=2)
    if ref.shape != array.shape:
        _fail(path.name, [f"the shape changed from {ref.shape} to {array.shape}"])
    with np.errstate(invalid="ignore"):
        delta = np.abs(array - ref)
        same = (
            (array == ref)
            | (np.isnan(array) & np.isnan(ref))
            | (delta <= RELATIVE_TOLERANCE * np.abs(ref) + atol)
        )
    if np.all(same):
        return
    problems = []
    blank = np.isnan(array) != np.isnan(ref)
    moved = ~same & np.isfinite(delta)
    other = ~same & ~blank & ~moved
    if np.any(moved):
        worst = np.unravel_index(np.argmax(np.where(moved, delta, -1.0)), ref.shape)
        problems.append(
            f"{int(np.sum(moved))} of {ref.size} values changed, by up to "
            f"{delta[worst]:.3g} (at {worst}: {ref[worst]} -> {array[worst]})"
        )
    for what, where in (
        ("are blank in one and not in the other", blank),
        ("are infinite", other),
    ):
        if np.any(where):
            first = tuple(int(i) for i in np.argwhere(where)[0])
            problems.append(
                f"{int(np.sum(where))} of {ref.size} values {what}, the first at "
                f"{first}: {ref[first]} -> {array[first]}"
            )
    _fail(path.name, problems)


def check_lines(lines, name, update):
    """
    Compare some lines of text with their pinned reference in ``<name>.txt``,
    which have to be the same, or write the reference.
    """
    path = REFERENCE / f"{name}.txt"
    text = "\n".join(lines) + "\n"
    if update:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return
    if not path.exists():
        _missing(path)
    reference = path.read_text()
    if text != reference:
        diff = difflib.unified_diff(
            reference.splitlines(),
            text.splitlines(),
            "reference",
            "now",
            lineterm="",
            n=0,
        )
        _fail(path.name, list(diff))
