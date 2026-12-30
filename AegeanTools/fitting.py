#! /usr/bin/env python
"""
Provide fitting routines and helper functions to Aegean
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import lmfit
import numpy as np
from numpy.typing import NDArray
from scipy.linalg import cholesky, eigh, inv, lapack

from AegeanTools.logging import logger

from . import flags
from .angle_tools import bear, gcd
from .exceptions import AegeanNaNModelError

# Only for the annotations: these are not names of this module
if TYPE_CHECKING:
    from .models import ComponentSource
    from .wcs_helpers import WCSHelper

# don't freak out if numba isn't installed
try:
    from numba import njit
except ImportError:

    def njit(f: Any) -> Any:  # type: ignore[no-redef]
        return f


__author__ = "Paul Hancock"

# ERR_MASK is used to indicate that the err_x value can't be determined
ERR_MASK = -1.0

# One coordinate or an array of them. The integers of numpy are not floats to a
# type checker, so they are named.
Coord = float | np.number[Any] | NDArray[Any]


# Modelling and fitting functions
@njit
def elliptical_gaussian(
    x: Coord,
    y: Coord,
    amp: Coord,
    xo: float,
    yo: float,
    sx: float,
    sy: float,
    theta: float,
) -> Any:
    """
    Generate a model 2d Gaussian with the given parameters.
    Evaluate this model at the given locations x,y.

    Parameters
    ----------
    x, y : numeric or array-like
        locations at which to evaluate the gaussian
    amp : float
        Peak value.
    xo, yo : float
        Center of the gaussian.
    sx, sy : float
        major/minor axes in sigmas
    theta : float
        position angle (degrees) CCW from x-axis

    Returns
    -------
    data : numeric or array-like
        Gaussian function evaluated at the x,y locations.
    """
    if not np.isfinite(theta):
        sint = np.nan
        cost = np.nan
    else:
        sint = math.sin(np.radians(theta))
        cost = math.cos(np.radians(theta))

    xxo = x - xo
    yyo = y - yo
    exp = (xxo * cost + yyo * sint) ** 2 / sx**2 + (
        xxo * sint - yyo * cost
    ) ** 2 / sy**2
    exp *= -1.0 / 2
    return amp * np.exp(exp)


def elliptical_gaussian_with_alpha(
    x: Coord,
    y: Coord,
    v: Coord,
    amp: float,
    xo: float,
    yo: float,
    vo: float,
    sx: float,
    sy: float,
    theta: float,
    alpha: float,
    beta: float | None = None,
) -> Any:
    """
    Generate a model 2d Gaussian with spectral terms.
    Evaluate this model at the given locations x,y,dv.

    amp is the amplitude at the reference frequency vo

    The model is:
    S(x,v) = amp (v/vo) ^ (alpha + beta x log(v/vo))

    When beta is none it is ignored.

    Parameters
    ----------
    x, y, v : numeric or array-like
        locations at which to evaluate the gaussian
    amp : float
        Peak value.
    xo, yo, vo: float
        Center of the gaussian.
    sx, sy : float
        major/minor axes in sigmas
    theta : float
        position angle (degrees) CCW from x-axis

    alpha, beta: float
        The spectral terms of the fit.

    Returns
    -------
    data : numeric or array-like
        Gaussian function evaluated at the x,y locations.
    """
    exponent: Coord = alpha
    if beta is not None:
        exponent += beta * np.log10(v / vo)
    snu = amp * (v / vo) ** (exponent)
    gauss = elliptical_gaussian(x, y, snu, xo, yo, sx, sy, theta)
    return gauss


def Cmatrix(
    x: NDArray[Any], y: NDArray[Any], sx: float, sy: float, theta: float
) -> NDArray[np.float64]:
    """
    Construct a correlation matrix corresponding to the data.
    The matrix assumes a gaussian correlation function.

    Parameters
    ----------
    x, y : array-like
        locations at which to evaluate the correlation matrix
    sx, sy : float
        major/minor axes of the gaussian correlation function (sigmas)

    theta : float
        position angle of the gaussian correlation function (degrees)

    Returns
    -------
    data : array-like
        The C-matrix.
    """
    C = np.vstack(
        [elliptical_gaussian(x, y, 1, i, j, sx, sy, theta) for i, j in zip(x, y)]
    )
    return C


def Bmatrix(C: NDArray[np.float64]) -> NDArray[np.float64]:
    """
    Calculate a matrix which is effectively the square root of the inverse of
    the correlation matrix C.

    The fit multiplies its residuals by B. If the noise is correlated between
    pixels as C says, what comes out is noise that is not correlated at all,
    which is what a least squares fit is for.

    Parameters
    ----------
    C : 2d array
        A covariance matrix

    Returns
    -------
    B : 2d array
        A matrix B such the B.dot(B') = inv(C)

    Notes
    -----
    There are many such matrices, and they all give the same fit. The one that
    is made here is from the Cholesky factor of C, which is the triangular
    matrix L with L.dot(L') = C. Then inv(C) = inv(L)'.dot(inv(L)), so that B
    is inv(L)'. This takes a tenth of the time of the eigenvalues of C, which
    B was made from before.

    A matrix has a Cholesky factor if none of its eigenvalues is zero or less,
    to the precision of the numbers. The matrix that the fit of an island
    makes, which has a floor, always has one. A correlation without a floor
    does not for a beam of many pixels, and then B is made from the
    eigenvalues, as it was. See `_bmatrix_eigen`, which gives the smallest
    eigenvalues a minimum. A matrix that has a Cholesky factor gets no such
    minimum, however small its eigenvalues are.
    """
    try:
        L = cholesky(C, lower=True)
    except np.linalg.LinAlgError:
        return _bmatrix_eigen(C)
    # The inverse of a triangular matrix is written over it, if it is in the
    # order of Fortran. Whichever order L is in, its transpose is in the other
    if L.flags.f_contiguous:
        inverse, info = lapack.dtrtri(L, lower=1, overwrite_c=1)
        B: NDArray[np.float64] = inverse.T
    else:
        B, info = lapack.dtrtri(L.T, lower=0, overwrite_c=1)
    if info != 0:
        return _bmatrix_eigen(C)
    return B


def _bmatrix_eigen(C: NDArray[np.float64]) -> NDArray[np.float64]:
    """
    Calculate a matrix which is effectively the square root of the inverse of
    the correlation matrix C, from its eigenvalues. This works for any matrix,
    and is what `AegeanTools.fitting.Bmatrix` does for one that has no
    Cholesky factor.

    Parameters
    ----------
    C : 2d array
        A covariance matrix

    Returns
    -------
    B : 2d array
        A matrix B such the B.dot(B') = inv(C), if no eigenvalue of C is less
        than 1e-9 of the largest. Those that are less are taken to be that, so
        that the inverse exists.
    """
    # this version of finding the square root of the inverse matrix
    # suggested by Cath Trott
    L, Q = eigh(C)
    # force very small eigenvalues to have some minimum non-zero value
    minL = 1e-9 * L[-1]
    L[L < minL] = minL
    S = np.diag(1 / np.sqrt(L))
    B = Q.dot(S)
    return B


def jacobian(
    pars: lmfit.Parameters, x: NDArray[Any], y: NDArray[Any]
) -> NDArray[np.float64]:
    """
    Analytical calculation of the Jacobian for an elliptical gaussian
    Will work for a model that contains multiple Gaussians, and for which
    some components are not being fit (don't vary).

    Parameters
    ----------
    pars : lmfit.Model
        The model parameters
    x, y : list
        Locations at which the jacobian is being evaluated

    Returns
    -------
    j : 2d array
        The Jacobian.

    See Also
    --------
    :func:`AegeanTools.fitting.emp_jacobian`
    """

    rad_per_deg = np.deg2rad(1)
    matrix = []

    for i in range(int(pars["components"].value)):
        prefix = f"c{i}_"
        amp = pars[prefix + "amp"].value
        xo = pars[prefix + "xo"].value
        yo = pars[prefix + "yo"].value
        sx = pars[prefix + "sx"].value
        sy = pars[prefix + "sy"].value
        theta_deg = pars[prefix + "theta"].value

        # The derivative with respect to component i
        # doesn't depend on any other components thus
        # the model should not contain the other components
        model = elliptical_gaussian(x, y, amp, xo, yo, sx, sy, theta_deg)

        # precompute for speed
        sint = np.sin(np.deg2rad(theta_deg))
        cost = np.cos(np.deg2rad(theta_deg))
        xxo = x - xo
        yyo = y - yo
        xcos, ycos = xxo * cost, yyo * cost
        xsin, ysin = xxo * sint, yyo * sint

        if pars[prefix + "amp"].vary:
            dmds = model / amp
            matrix.append(dmds)

        if pars[prefix + "xo"].vary:
            dmdxo = cost * (xcos + ysin) / sx**2 + sint * (xsin - ycos) / sy**2
            dmdxo *= model
            matrix.append(dmdxo)

        if pars[prefix + "yo"].vary:
            dmdyo = sint * (xcos + ysin) / sx**2 - cost * (xsin - ycos) / sy**2
            dmdyo *= model
            matrix.append(dmdyo)

        if pars[prefix + "sx"].vary:
            dmdsx = model / sx**3 * (xcos + ysin) ** 2
            matrix.append(dmdsx)

        if pars[prefix + "sy"].vary:
            dmdsy = model / sy**3 * (xsin - ycos) ** 2
            matrix.append(dmdsy)

        if pars[prefix + "theta"].vary:
            dmdtheta_per_rad = (
                model * (sy**2 - sx**2) * (xsin - ycos) * (xcos + ysin) / sx**2 / sy**2
            )
            # this has to be per degree, as that is the unit of the parameter
            matrix.append(dmdtheta_per_rad * rad_per_deg)

    return np.array(matrix)


def emp_jacobian(
    pars: lmfit.Parameters, x: NDArray[Any], y: NDArray[Any]
) -> NDArray[np.float64]:
    """
    An empirical calculation of the Jacobian
    Will work for a model that contains multiple Gaussians, and for which
    some components are not being fit (don't vary).

    Parameters
    ----------
    pars : lmfit.Model
        The model parameters
    x, y : list
        Locations at which the jacobian is being evaluated

    Returns
    -------
    j : 2d array
        The Jacobian.

    See Also
    --------
    :func:`AegeanTools.fitting.jacobian`
    """
    eps = 1e-5
    matrix = []
    model = ntwodgaussian_lmfit(pars)(x, y)
    for i in range(pars["components"].value):
        prefix = f"c{i}_"
        for p in ["amp", "xo", "yo", "sx", "sy", "theta"]:
            if pars[prefix + p].vary:
                pars[prefix + p].value += eps
                dmdp = ntwodgaussian_lmfit(pars)(x, y) - model
                matrix.append(dmdp / eps)
                pars[prefix + p].value -= eps
    return np.array(matrix)


def lmfit_jacobian(
    pars: lmfit.Parameters,
    x: NDArray[Any],
    y: NDArray[Any],
    errs: NDArray[Any] | float | None = None,
    B: NDArray[np.float64] | None = None,
    emp: bool = False,
) -> NDArray[np.float64]:
    r"""
    Wrapper around `AegeanTools.fitting.jacobian` and
    `AegeanTools.fitting.emp_jacobian` which gives the output in a format
    that is required for lmfit.

    Parameters
    ----------
    pars : lmfit.Model
        The model parameters

    x, y : list
        Locations at which the jacobian is being evaluated

    errs : list
        a vector of 1\sigma errors (optional). Default = None

    B : 2d-array
        a B-matrix (optional) see `AegeanTools.fitting.Bmatrix`

    emp : bool
        If true the use empirical Jacobian, otherwise use analytical Default =
        False.

    Returns
    -------
    j : 2d-array
        A Jacobian.

    See Also
    --------
    `AegeanTools.fitting.Bmatrix`
    `AegeanTools.fitting.jacobian`
    `AegeanTools.fitting.emp_jacobian`

    """
    if emp:
        matrix = emp_jacobian(pars, x, y)
    else:
        # calculate in the normal way
        matrix = jacobian(pars, x, y)
    # now munge this to be as expected for lmfit
    # numpy stacks the rows of the array
    matrix = np.vstack(matrix)  # type: ignore[call-overload]

    if errs is not None:
        matrix /= errs
        # matrix = matrix.dot(errs)

    if B is not None:
        matrix = matrix.dot(B)

    matrix = np.transpose(matrix)
    return matrix


def hessian(
    pars: lmfit.Parameters, x: NDArray[Any], y: NDArray[Any]
) -> NDArray[np.float64]:
    """
    Create a hessian matrix corresponding to the source model 'pars'
    Only parameters that vary will contribute to the hessian.
    Thus there will be a total of nvar x nvar entries, each of which is a
    len(x) x len(y) array.

    Parameters
    ----------
    pars : lmfit.Parameters
        The model
    x, y : list
        locations at which to evaluate the Hessian

    Returns
    -------
    h : np.array
        Hessian. Shape will be (nvar, nvar, len(x), len(y))

    See Also
    --------
    :func:`AegeanTools.fitting.emp_hessian`
    """
    # The derivatives with respect to theta are calculated per radian, but have to
    # be per degree, as that is the unit of the parameter
    rad_per_deg = np.deg2rad(1)

    j = 0  # keeping track of the number of variable parameters
    # total number of variable parameters
    ntvar = np.sum([pars[k].vary for k in pars.keys() if k != "components"])
    # construct an empty matrix of the correct size
    hmat = np.zeros((ntvar, ntvar, x.shape[0], x.shape[1]))
    npvar = 0

    for i in range(pars["components"].value):
        prefix = f"c{i}_"
        amp = pars[prefix + "amp"].value
        xo = pars[prefix + "xo"].value
        yo = pars[prefix + "yo"].value
        sx = pars[prefix + "sx"].value
        sy = pars[prefix + "sy"].value
        theta_deg = pars[prefix + "theta"].value

        amp_var = pars[prefix + "amp"].vary
        xo_var = pars[prefix + "xo"].vary
        yo_var = pars[prefix + "yo"].vary
        sx_var = pars[prefix + "sx"].vary
        sy_var = pars[prefix + "sy"].vary
        theta_var = pars[prefix + "theta"].vary

        # precomputed for speed
        model = elliptical_gaussian(x, y, amp, xo, yo, sx, sy, theta_deg)
        sint = np.sin(np.deg2rad(theta_deg))
        sin2t = np.sin(np.deg2rad(2 * theta_deg))
        cost = np.cos(np.deg2rad(theta_deg))
        cos2t = np.cos(np.deg2rad(2 * theta_deg))
        sx2 = sx**2
        sy2 = sy**2
        xxo = x - xo
        yyo = y - yo
        xcos, ycos = xxo * cost, yyo * cost
        xsin, ysin = xxo * sint, yyo * sint

        if amp_var:
            k = npvar  # second round of keeping track of variable params
            # H(amp,amp)/G =  0
            hmat[j][k] = 0
            k += 1

            if xo_var:
                # H(amp,xo)/G =  1.0*(sx**2*((x - xo)*sin(t) + (-y + yo)*cos(t))*sin(t) + sy**2*((x - xo)*cos(t) + (y - yo)*sin(t))*cos(t))/(amp*sx**2*sy**2)
                hmat[j][k] = (xsin - ycos) * sint / sy2 + (xcos + ysin) * cost / sx2
                hmat[j][k] *= model
                k += 1

            if yo_var:
                # H(amp,yo)/G =  1.0*(-sx**2*((x - xo)*sin(t) + (-y + yo)*cos(t))*cos(t) + sy**2*((x - xo)*cos(t) + (y - yo)*sin(t))*sin(t))/(amp*sx**2*sy**2)
                hmat[j][k] = -(xsin - ycos) * cost / sy2 + (xcos + ysin) * sint / sx2
                hmat[j][k] *= model / amp
                k += 1

            if sx_var:
                # H(amp,sx)/G =  1.0*((x - xo)*cos(t) + (y - yo)*sin(t))**2/(amp*sx**3)
                hmat[j][k] = (xcos + ysin) ** 2
                hmat[j][k] *= model / (amp * sx**3)
                k += 1

            if sy_var:
                # H(amp,sy) =  1.0*((x - xo)*sin(t) + (-y + yo)*cos(t))**2/(amp*sy**3)
                hmat[j][k] = (xsin - ycos) ** 2
                hmat[j][k] *= model / (amp * sy**3)
                k += 1

            if theta_var:
                # H(amp,t) =  (-1.0*sx**2 + sy**2)*((x - xo)*sin(t) + (-y + yo)*cos(t))*((x - xo)*cos(t) + (y - yo)*sin(t))/(amp*sx**2*sy**2)
                hmat[j][k] = (xsin - ycos) * (xcos + ysin)
                hmat[j][k] *= sy2 - sx2
                hmat[j][k] *= model / (amp * sx2 * sy2) * rad_per_deg
                # k += 1
            j += 1

        if xo_var:
            k = npvar
            if amp_var:
                # H(xo,amp)/G = H(amp,xo)
                hmat[j][k] = hmat[k][j]
                k += 1

            # if xo_var:
            # H(xo,xo)/G =  1.0*(-sx**2*sy**2*(sx**2*sin(t)**2 + sy**2*cos(t)**2) + (sx**2*((x - xo)*sin(t) + (-y + yo)*cos(t))*sin(t) + sy**2*((x - xo)*cos(t) + (y - yo)*sin(t))*cos(t))**2)/(sx**4*sy**4)
            hmat[j][k] = -sx2 * sy2 * (sx2 * sint**2 + sy2 * cost**2)
            hmat[j][k] += (sx2 * (xsin - ycos) * sint + sy2 * (xcos + ysin) * cost) ** 2
            hmat[j][k] *= model / (sx2**2 * sy2**2)
            k += 1

            if yo_var:
                # H(xo,yo)/G =  1.0*(sx**2*sy**2*(sx**2 - sy**2)*sin(2*t)/2 - (sx**2*((x - xo)*sin(t) + (-y + yo)*cos(t))*sin(t) + sy**2*((x - xo)*cos(t) + (y - yo)*sin(t))*cos(t))*(sx**2*((x - xo)*sin(t) + (-y + yo)*cos(t))*cos(t) - sy**2*((x - xo)*cos(t) + (y - yo)*sin(t))*sin(t)))/(sx**4*sy**4)
                hmat[j][k] = sx2 * sy2 * (sx2 - sy2) * sin2t / 2
                hmat[j][k] -= (
                    sx2 * (xsin - ycos) * sint + sy2 * (xcos + ysin) * cost
                ) * (sx2 * (xsin - ycos) * cost - sy2 * (xcos + ysin) * sint)
                hmat[j][k] *= model / (sx**4 * sy**4)
                k += 1

            if sx_var:
                # H(xo,sx) =  ((x - xo)*cos(t) + (y - yo)*sin(t))*(-2.0*sx**2*sy**2*cos(t) + 1.0*((x - xo)*cos(t) + (y - yo)*sin(t))*(sx**2*((x - xo)*sin(t) + (-y + yo)*cos(t))*sin(t) + sy**2*((x - xo)*cos(t) + (y - yo)*sin(t))*cos(t)))/(sx**5*sy**2)
                hmat[j][k] = xcos + ysin
                hmat[j][k] *= -2 * sx2 * sy2 * cost + (xcos + ysin) * (
                    sx2 * (xsin - ycos) * sint + sy2 * (xcos + ysin) * cost
                )
                hmat[j][k] *= model / (sx**5 * sy2)
                k += 1

            if sy_var:
                # H(xo,sy) =  ((x - xo)*sin(t) + (-y + yo)*cos(t))*(-2.0*sx**2*sy**2*sin(t) + 1.0*((x - xo)*sin(t) + (-y + yo)*cos(t))*(sx**2*((x - xo)*sin(t) + (-y + yo)*cos(t))*sin(t) + sy**2*((x - xo)*cos(t) + (y - yo)*sin(t))*cos(t)))/(sx2*sy**5)
                hmat[j][k] = xsin - ycos
                hmat[j][k] *= -2 * sx2 * sy2 * sint + (xsin - ycos) * (
                    sx2 * (xsin - ycos) * sint + sy2 * (xcos + ysin) * cost
                )
                hmat[j][k] *= model / (sx2 * sy**5)
                k += 1

            if theta_var:
                # H(xo,t) =  1.0*(sx**2*sy**2*(sx**2 - sy**2)*(x*sin(2*t) - xo*sin(2*t) - y*cos(2*t) + yo*cos(2*t)) + (-sx**2 + 1.0*sy**2)*((x - xo)*sin(t) + (-y + yo)*cos(t))*((x - xo)*cos(t) + (y - yo)*sin(t))*(sx**2*((x - xo)*sin(t) + (-y + yo)*cos(t))*sin(t) + sy**2*((x - xo)*cos(t) + (y - yo)*sin(t))*cos(t)))/(sx**4*sy**4)
                # second part
                hmat[j][k] = (sy2 - sx2) * (xsin - ycos) * (xcos + ysin)
                hmat[j][k] *= sx2 * (xsin - ycos) * sint + sy2 * (xcos + ysin) * cost
                # first part
                hmat[j][k] += sx2 * sy2 * (sx2 - sy2) * (xxo * sin2t - yyo * cos2t)
                hmat[j][k] *= model / (sx**4 * sy**4) * rad_per_deg
                # k += 1
            j += 1

        if yo_var:
            k = npvar
            if amp_var:
                # H(yo,amp)/G = H(amp,yo)
                hmat[j][k] = hmat[0][2]
                k += 1

            if xo_var:
                # H(yo,xo)/G = H(xo,yo)/G
                hmat[j][k] = hmat[1][2]
                k += 1

            # if yo_var:
            # H(yo,yo)/G = 1.0*(-sx**2*sy**2*(sx**2*cos(t)**2 + sy**2*sin(t)**2) + (sx**2*((x - xo)*sin(t) + (-y + yo)*cos(t))*cos(t) - sy**2*((x - xo)*cos(t) + (y - yo)*sin(t))*sin(t))**2)/(sx**4*sy**4)
            hmat[j][k] = (
                sx2 * (xsin - ycos) * cost - sy2 * (xcos + ysin) * sint
            ) ** 2 / (sx2**2 * sy2**2)
            hmat[j][k] -= cost**2 / sy2 + sint**2 / sx2
            hmat[j][k] *= model
            k += 1

            if sx_var:
                # H(yo,sx)/G =  -((x - xo)*cos(t) + (y - yo)*sin(t))*(2.0*sx**2*sy**2*sin(t) + 1.0*((x - xo)*cos(t) + (y - yo)*sin(t))*(sx**2*((x - xo)*sin(t) - (y - yo)*cos(t))*cos(t) - sy**2*((x - xo)*cos(t) + (y - yo)*sin(t))*sin(t)))/(sx**5*sy**2)
                hmat[j][k] = -1 * (xcos + ysin)
                hmat[j][k] *= 2 * sx2 * sy2 * sint + (xcos + ysin) * (
                    sx2 * (xsin - ycos) * cost - sy2 * (xcos + ysin) * sint
                )
                hmat[j][k] *= model / (sx**5 * sy2)
                k += 1

            if sy_var:
                # H(yo,sy)/G =  ((x - xo)*sin(t) + (-y + yo)*cos(t))*(2.0*sx**2*sy**2*cos(t) - 1.0*((x - xo)*sin(t) + (-y + yo)*cos(t))*(sx**2*((x - xo)*sin(t) + (-y + yo)*cos(t))*cos(t) - sy**2*((x - xo)*cos(t) + (y - yo)*sin(t))*sin(t)))/(sx**2*sy**5)
                hmat[j][k] = xsin - ycos
                hmat[j][k] *= 2 * sx2 * sy2 * cost - (xsin - ycos) * (
                    sx2 * (xsin - ycos) * cost - sy2 * (xcos + ysin) * sint
                )
                hmat[j][k] *= model / (sx2 * sy**5)
                k += 1

            if theta_var:
                # H(yo,t)/G =  1.0*(sx**2*sy**2*(sx**2*(-x*cos(2*t) + xo*cos(2*t) - y*sin(2*t) + yo*sin(2*t)) + sy**2*(x*cos(2*t) - xo*cos(2*t) + y*sin(2*t) - yo*sin(2*t))) + (1.0*sx**2 - sy**2)*((x - xo)*sin(t) + (-y + yo)*cos(t))*((x - xo)*cos(t) + (y - yo)*sin(t))*(sx**2*((x - xo)*sin(t) + (-y + yo)*cos(t))*cos(t) - sy**2*((x - xo)*cos(t) + (y - yo)*sin(t))*sin(t)))/(sx**4*sy**4)
                hmat[j][k] = (sx2 - sy2) * (xsin - ycos) * (xcos + ysin)
                hmat[j][k] *= sx2 * (xsin - ycos) * cost - sy2 * (xcos + ysin) * sint
                hmat[j][k] += (
                    sx2
                    * sy2
                    * (sx2 - sy2)
                    * (-x * cos2t + xo * cos2t - y * sin2t + yo * sin2t)
                )
                hmat[j][k] *= model / (sx**4 * sy**4) * rad_per_deg
                # k += 1
            j += 1

        if sx_var:
            k = npvar
            if amp_var:
                # H(sx,amp)/G = H(amp,sx)/G
                hmat[j][k] = hmat[k][j]
                k += 1

            if xo_var:
                # H(sx,xo)/G = H(xo,sx)/G
                hmat[j][k] = hmat[k][j]
                k += 1

            if yo_var:
                # H(sx,yo)/G = H(yo/sx)/G
                hmat[j][k] = hmat[k][j]
                k += 1

            # if sx_var:
            # H(sx,sx)/G =  (-3.0*sx**2 + 1.0*((x - xo)*cos(t) + (y - yo)*sin(t))**2)*((x - xo)*cos(t) + (y - yo)*sin(t))**2/sx**6
            hmat[j][k] = -3 * sx2 + (xcos + ysin) ** 2
            hmat[j][k] *= (xcos + ysin) ** 2
            hmat[j][k] *= model / sx**6
            k += 1

            if sy_var:
                # H(sx,sy)/G =  1.0*((x - xo)*sin(t) + (-y + yo)*cos(t))**2*((x - xo)*cos(t) + (y - yo)*sin(t))**2/(sx**3*sy**3)
                hmat[j][k] = (xsin - ycos) ** 2 * (xcos + ysin) ** 2
                hmat[j][k] *= model / (sx**3 * sy**3)
                k += 1

            if theta_var:
                # H(sx,t)/G =  (-2.0*sx**2*sy**2 + 1.0*(-sx**2 + sy**2)*((x - xo)*cos(t) + (y - yo)*sin(t))**2)*((x - xo)*sin(t) + (-y + yo)*cos(t))*((x - xo)*cos(t) + (y - yo)*sin(t))/(sx**5*sy**2)
                hmat[j][k] = -2 * sx2 * sy2 + (sy2 - sx2) * (xcos + ysin) ** 2
                hmat[j][k] *= (xsin - ycos) * (xcos + ysin)
                hmat[j][k] *= model / (sx**5 * sy**2) * rad_per_deg
                # k += 1
            j += 1

        if sy_var:
            k = npvar
            if amp_var:
                # H(sy,amp)/G = H(amp,sy)/G
                hmat[j][k] = hmat[k][j]
                k += 1
            if xo_var:
                # H(sy,xo)/G = H(xo,sy)/G
                hmat[j][k] = hmat[k][j]
                k += 1
            if yo_var:
                # H(sy,yo)/G = H(yo/sy)/G
                hmat[j][k] = hmat[k][j]
                k += 1
            if sx_var:
                # H(sy,sx)/G = H(sx,sy)/G
                hmat[j][k] = hmat[k][j]
                k += 1

            # if sy_var:
            # H(sy,sy)/G =  (-3.0*sy**2 + 1.0*((x - xo)*sin(t) + (-y + yo)*cos(t))**2)*((x - xo)*sin(t) + (-y + yo)*cos(t))**2/sy**6
            hmat[j][k] = -3 * sy2 + (xsin - ycos) ** 2
            hmat[j][k] *= (xsin - ycos) ** 2
            hmat[j][k] *= model / sy**6
            k += 1

            if theta_var:
                # H(sy,t)/G =  (2.0*sx**2*sy**2 + 1.0*(-sx**2 + sy**2)*((x - xo)*sin(t) + (-y + yo)*cos(t))**2)*((x - xo)*sin(t) + (-y + yo)*cos(t))*((x - xo)*cos(t) + (y - yo)*sin(t))/(sx**2*sy**5)
                hmat[j][k] = 2 * sx2 * sy2 + (sy2 - sx2) * (xsin - ycos) ** 2
                hmat[j][k] *= (xsin - ycos) * (xcos + ysin)
                hmat[j][k] *= model / (sx**2 * sy**5) * rad_per_deg
                # k += 1
            j += 1

        if theta_var:
            k = npvar
            if amp_var:
                # H(t,amp)/G = H(amp,t)/G
                hmat[j][k] = hmat[k][j]
                k += 1
            if xo_var:
                # H(t,xo)/G = H(xo,t)/G
                hmat[j][k] = hmat[k][j]
                k += 1
            if yo_var:
                # H(t,yo)/G = H(yo/t)/G
                hmat[j][k] = hmat[k][j]
                k += 1
            if sx_var:
                # H(t,sx)/G = H(sx,t)/G
                hmat[j][k] = hmat[k][j]
                k += 1
            if sy_var:
                # H(t,sy)/G = H(sy,t)/G
                hmat[j][k] = hmat[k][j]
                k += 1
            # if theta_var:
            # H(t,t)/G =  (sx**2*sy**2*(sx**2*(((x - xo)*sin(t) + (-y + yo)*cos(t))**2 - 1.0*((x - xo)*cos(t) + (y - yo)*sin(t))**2) + sy**2*(-1.0*((x - xo)*sin(t) + (-y + yo)*cos(t))**2 + ((x - xo)*cos(t) + (y - yo)*sin(t))**2)) + (sx**2 - 1.0*sy**2)**2*((x - xo)*sin(t) + (-y + yo)*cos(t))**2*((x - xo)*cos(t) + (y - yo)*sin(t))**2)/(sx**4*sy**4)
            hmat[j][k] = sx2 * sy2
            hmat[j][k] *= sx2 * ((xsin - ycos) ** 2 - (xcos + ysin) ** 2) + sy2 * (
                (xcos + ysin) ** 2 - (xsin - ycos) ** 2
            )
            hmat[j][k] += (sx2 - sy2) ** 2 * (xsin - ycos) ** 2 * (xcos + ysin) ** 2
            hmat[j][k] *= model / (sx**4 * sy**4) * rad_per_deg**2
            # j += 1

        # save the number of variables for the next iteration
        # as we need to start our indexing at this number
        npvar = k
    return np.array(hmat)


def emp_hessian(
    pars: lmfit.Parameters, x: NDArray[Any], y: NDArray[Any]
) -> NDArray[np.float64]:
    """
    Calculate the hessian matrix empirically.
    Create a hessian matrix corresponding to the source model 'pars'
    Only parameters that vary will contribute to the hessian.
    Thus there will be a total of nvar x nvar entries, each of which is a
    len(x) x len(y) array.

    Parameters
    ----------
    pars : lmfit.Parameters
        The model
    x, y : list
        locations at which to evaluate the Hessian

    Returns
    -------
    h : np.array
        Hessian. Shape will be (nvar, nvar, len(x), len(y))

    Notes
    -----
    Uses :func:`AegeanTools.fitting.emp_jacobian` to calculate the first order
    derivatives.

    See Also
    --------
    :func:`AegeanTools.fitting.hessian`
    """
    eps = 1e-5
    matrix = []
    for i in range(pars["components"].value):
        model = emp_jacobian(pars, x, y)
        prefix = f"c{i}_"
        for p in ["amp", "xo", "yo", "sx", "sy", "theta"]:
            if pars[prefix + p].vary:
                pars[prefix + p].value += eps
                dm2didj = emp_jacobian(pars, x, y) - model
                matrix.append(dm2didj / eps)
                pars[prefix + p].value -= eps
    return np.array(matrix)


def nan_acf(noise: NDArray[Any]) -> NDArray[np.float64]:
    """
    Calculate the autocorrelation function of the noise
    where the noise is a 2d array that may contain nans


    Parameters
    ----------
    noise : 2d-array
        Noise image.

    Returns
    -------
    acf : 2d-array
        The ACF.
    """
    corr = np.zeros(noise.shape)
    ix, jx = noise.shape
    for i in range(ix):
        si_min = slice(i, None, None)
        si_max = slice(None, ix - i, None)
        for j in range(jx):
            sj_min = slice(j, None, None)
            sj_max = slice(None, jx - j, None)
            if np.all(np.isnan(noise[si_min, sj_min])) or np.all(
                np.isnan(noise[si_max, sj_max])
            ):
                corr[i, j] = np.nan
            else:
                corr[i, j] = np.nansum(noise[si_min, sj_min] * noise[si_max, sj_max])
    # return the normalised acf
    return corr / np.nanmax(corr)


def make_ita(
    noise: NDArray[Any], acf: NDArray[Any] | None = None
) -> NDArray[np.float64]:
    """
    Create the matrix ita of the noise where the noise may be a masked array
    where ita(x,y) is the correlation between pixel pairs that have the same
    separation as x and y.

    Parameters
    ----------
    noise : 2d-array
        The noise image

    acf : 2d-array
        The autocorrelation matrix. (None = calculate from data).
        Default = None.

    Returns
    -------
    ita : 2d-array
        The matrix ita
    """
    if acf is None:
        acf = nan_acf(noise)
    # s should be the number of non-masked pixels
    s = np.count_nonzero(np.isfinite(noise))
    # the indices of the non-masked pixels
    xm, ym = np.where(np.isfinite(noise))
    ita = np.zeros((s, s))
    # iterate over the pixels
    for i, (x1, y1) in enumerate(zip(xm, ym)):
        for j, (x2, y2) in enumerate(zip(xm, ym)):
            k = abs(x1 - x2)
            l = abs(y1 - y2)
            ita[i, j] = acf[k, l]
    return ita


def RB_bias(
    data: NDArray[Any],
    pars: lmfit.Parameters,
    ita: NDArray[Any] | None = None,
    acf: NDArray[Any] | None = None,
) -> NDArray[np.float64]:
    """
    Calculate the expected bias on each of the parameters in the model pars.
    Only parameters that are allowed to vary will have a bias.
    Calculation follows the description of Refrieger & Brown 1998 (cite).


    Parameters
    ----------
    data : 2d-array
        data that was fit

    pars : lmfit.Parameters
        The model

    ita : 2d-array
        The ita matrix (optional).

    acf : 2d-array
        The acf for the data.

    Returns
    -------
    bias : array
        The bias on each of the parameters
    """
    logger.info(f"data {data.shape}")
    nparams = np.sum([pars[k].vary for k in pars.keys() if k != "components"])
    # masked pixels
    xm, ym = np.where(np.isfinite(data))
    # all pixels
    indices = np.indices(data.shape)
    x, y = indices[0], indices[1]
    # Create the jacobian as an AxN array accounting for the masked pixels
    j = np.array(np.vsplit(lmfit_jacobian(pars, xm, ym).T, nparams)).reshape(
        nparams, -1
    )

    h = hessian(pars, x, y)
    # mask the hessian to be AxAxN array
    h = h[:, :, xm, ym]
    Hij = np.einsum("ik,jk", j, j)
    Dij = np.linalg.inv(Hij)
    Bijk = np.einsum("ip,jkp", j, h)
    Eilkm = np.einsum("il,km", Dij, Dij)

    Cimn_1 = -1 * np.einsum("krj,ir,km,jn", Bijk, Dij, Dij, Dij)
    Cimn_2 = -1.0 / 2 * np.einsum("rkj,ir,km,jn", Bijk, Dij, Dij, Dij)
    Cimn = Cimn_1 + Cimn_2

    if ita is None:
        # N is the noise (data-model)
        N = data - ntwodgaussian_lmfit(pars)(x, y)
        if acf is None:
            acf = nan_acf(N)
        ita = make_ita(N, acf=acf)
        logger.info(f"acf.shape {acf.shape}")
        logger.info(f"acf[0] {acf[0]}")
        logger.info(f"ita.shape {ita.shape}")
        logger.info(f"ita[0] {ita[0]}")

    # Included for completeness but not required

    # now mask/ravel the noise
    # N = N[np.isfinite(N)].ravel()
    # Pi = np.einsum('ip,p', j, N)
    # Qij = np.einsum('ijp,p', h, N)

    Vij = np.einsum("ip,jq,pq", j, j, ita)
    Uijk = np.einsum("ip,jkq,pq", j, h, ita)

    bias_1 = np.einsum("imn, mn", Cimn, Vij)
    bias_2 = np.einsum("ilkm, mlk", Eilkm, Uijk)
    bias = bias_1 + bias_2
    logger.info(f"bias {bias}")
    return bias


def bias_correct(
    params: lmfit.Parameters, data: NDArray[Any], acf: NDArray[Any] | None = None
) -> None:
    """
    Calculate and apply a bias correction to the given fit parameters


    Parameters
    ----------
    params : lmfit.Parameters
        The model parameters. These will be modified.

    data : 2d-array
        The data which was used in the fitting

    acf : 2d-array
        ACF of the data. Default = None.

    Returns
    -------
    None

    See Also
    --------
    :func:`AegeanTools.fitting.RB_bias`
    """
    bias = RB_bias(data, params, acf=acf)
    i = 0
    for p in params:
        if "theta" in p:
            continue
        if params[p].vary:
            params[p].value -= bias[i]
            i += 1
    return


def errors(
    source: ComponentSource,
    model: lmfit.Parameters,
    wcshelper: WCSHelper,
    pixel: tuple[float, float] | None = None,
) -> ComponentSource:
    """
    Convert pixel based errors into sky coord errors

    Parameters
    ----------
    source : :class:`AegeanTools.models.SimpleSource`
        The source which was fit. The a/b of the source must correspond to the
        sx/sy of the model, even if a<b.

    model : lmfit.Parameters
        The model which was fit. It is not changed.

    wcshelper : :class:`AegeanTools.wcs_helpers.WCSHelper`
        WCS information.

    pixel : (float, float)
        The position of the source in the image, in pixels that are counted
        from 1. To be given when the position of the model is not that in the
        image, as for a model that was fitted in the box of an island. If it is
        not given, the position of the model is used.

    Returns
    -------
    source : :class:`AegeanTools.models.SimpleSource`
        The modified source obejct.

    """

    # if the source wasn't fit then all errors are -1
    if source.flags & (flags.NOTFIT | flags.FITERR):
        source.err_peak_flux = source.err_a = source.err_b = source.err_pa = (
            source.err_ra
        ) = source.err_dec = source.err_int_flux = ERR_MASK
        return source
    # copy the errors from the model
    prefix = f"c{source.source}_"
    err_amp = model[prefix + "amp"].stderr
    if pixel is None:
        xo, yo = model[prefix + "xo"].value, model[prefix + "yo"].value
    else:
        xo, yo = pixel
    err_xo = model[prefix + "xo"].stderr
    err_yo = model[prefix + "yo"].stderr

    sx, sy = model[prefix + "sx"].value, model[prefix + "sy"].value
    err_sx = model[prefix + "sx"].stderr
    err_sy = model[prefix + "sy"].stderr

    theta = model[prefix + "theta"].value
    err_theta = model[prefix + "theta"].stderr

    # if the errors could not be calculated then they are all -1 as well
    if model[prefix + "amp"].vary and not np.isfinite(err_amp):
        source.flags |= flags.FITERR
        source.err_peak_flux = source.err_a = source.err_b = ERR_MASK
        source.err_pa = source.err_ra = source.err_dec = ERR_MASK
        source.err_int_flux = ERR_MASK
        return source

    source.err_peak_flux = err_amp
    pix_errs = [err_xo, err_yo, err_sx, err_sy, err_theta]

    logger.debug(f"Pix errs: {pix_errs}")

    ref = wcshelper.pix2sky([xo, yo])
    # check to see if the reference position has a valid WCS coordinate
    # It is possible for this to fail,
    # even if the ra/dec conversion works elsewhere
    if not all(np.isfinite(ref)):
        source.flags |= flags.WCSERR
        source.err_peak_flux = source.err_a = source.err_b = ERR_MASK
        source.err_pa = source.err_ra = source.err_dec = ERR_MASK
        source.err_int_flux = ERR_MASK
        return source

    # position errors
    if (
        model[prefix + "xo"].vary
        and model[prefix + "yo"].vary
        and all(np.isfinite([err_xo, err_yo]))
    ):
        offset = wcshelper.pix2sky([xo + err_xo, yo + err_yo])
        source.err_ra = gcd(ref[0], ref[1], offset[0], ref[1])
        source.err_dec = gcd(ref[0], ref[1], ref[0], offset[1])
    else:
        source.err_ra = source.err_dec = -1

    if model[prefix + "theta"].vary and np.isfinite(err_theta):
        # pa error, using the change in pa for a change in theta of 1 degree
        pa = []
        for t in np.radians([theta, theta + 1]):
            end = wcshelper.pix2sky([xo + sx * np.cos(t), yo + sx * np.sin(t)])
            pa.append(bear(ref[0], ref[1], end[0], end[1]))
        # the two values can be on either side of 360 -> 0 degrees
        dpa = abs((pa[1] - pa[0] + 180) % 360 - 180)
        source.err_pa = err_theta * dpa
    else:
        source.err_pa = ERR_MASK

    if (
        model[prefix + "sx"].vary
        and model[prefix + "sy"].vary
        and all(np.isfinite([err_sx, err_sy]))
    ):
        # a/b are FWHMs in arcsec whereas sx/sy are sigmas in pixels, but they
        # have the same fractional errors
        source.err_a = source.a * err_sx / sx
        source.err_b = source.b * err_sy / sy
    else:
        source.err_a = source.err_b = ERR_MASK

    # The integrated flux is proportional to amp*sx*sy, so combine their
    # fractional errors. This has to include the correlations, as a fit with a
    # peak that is too high has a size that is too small and vice versa.
    fitted = [prefix + p for p in ["amp", "sx", "sy"] if model[prefix + p].vary]
    variance = 0
    for p in fitted:
        for q in fitted:
            correlation = 1 if p == q else (model[p].correl or {}).get(q, 0)
            variance += (
                correlation
                * (model[p].stderr / model[p].value)
                * (model[q].stderr / model[q].value)
            )
    if variance > 0:
        source.err_int_flux = abs(source.int_flux) * np.sqrt(variance)
    else:
        source.err_int_flux = ERR_MASK

    return source


def new_errors(
    source: ComponentSource, model: lmfit.Parameters, wcshelper: WCSHelper
) -> ComponentSource:  # pragma: no cover
    """
    Convert pixel based errors into sky coord errors
    Uses covariance matrix for ra/dec errors
    and calculus approach to a/b/pa errors

    Parameters
    ----------
    source : :class:`AegeanTools.models.SimpleSource`
        The source which was fit.

    model : lmfit.Parameters
        The model which was fit.

    wcshelper : :class:`AegeanTools.wcs_helpers.WCSHelper`
        WCS information.

    Returns
    -------
    source : :class:`AegeanTools.models.SimpleSource`
        The modified source obejct.

    """

    # if the source wasn't fit then all errors are -1
    if source.flags & (flags.NOTFIT | flags.FITERR):
        source.err_peak_flux = source.err_a = source.err_b = source.err_pa = (
            source.err_ra
        ) = source.err_dec = source.err_int_flux = ERR_MASK
        return source
    # copy the errors/values from the model
    prefix = f"c{source.source}_"
    err_amp = model[prefix + "amp"].stderr
    xo, yo = model[prefix + "xo"].value, model[prefix + "yo"].value
    err_xo = model[prefix + "xo"].stderr
    err_yo = model[prefix + "yo"].stderr

    sx, sy = model[prefix + "sx"].value, model[prefix + "sy"].value
    err_sx = model[prefix + "sx"].stderr
    err_sy = model[prefix + "sy"].stderr

    theta = model[prefix + "theta"].value
    err_theta = model[prefix + "theta"].stderr

    # the peak flux error doesn't need to be converted, just copied
    source.err_peak_flux = err_amp

    pix_errs = [err_xo, err_yo, err_sx, err_sy, err_theta]

    # check for inf/nan errors -> these sources have poor fits.
    if not all(a is not None and np.isfinite(a) for a in pix_errs):
        source.flags |= flags.FITERR
        source.err_peak_flux = source.err_a = source.err_b = source.err_pa = (
            source.err_ra
        ) = source.err_dec = source.err_int_flux = ERR_MASK
        return source

    # calculate the reference coordinate
    ref = wcshelper.pix2sky([xo, yo])
    # check to see if the reference position has a valid WCS coordinate
    # It is possible for this to fail,
    # even if the ra/dec conversion works elsewhere
    if not all(np.isfinite(ref)):
        source.flags |= flags.WCSERR
        source.err_peak_flux = source.err_a = source.err_b = source.err_pa = (
            source.err_ra
        ) = source.err_dec = source.err_int_flux = ERR_MASK
        return source

    # calculate position errors by transforming the error ellipse
    if model[prefix + "xo"].vary and model[prefix + "yo"].vary:
        # determine the error ellipse from the Jacobian
        mat = model.covar[1:3, 1:3]
        if not (np.all(np.isfinite(mat))):
            source.err_ra = source.err_dec = ERR_MASK
        else:
            (a, b), e = np.linalg.eig(mat)
            pa = np.degrees(np.arctan2(*e[0]))
            # transform this ellipse into sky coordinates
            _, _, major, minor, pa = wcshelper.pix2sky_ellipse([xo, yo], a, b, pa)

            # determine the radius of the ellipse along the ra/dec directions.
            source.err_ra = (
                major
                * minor
                / np.hypot(
                    major * np.sin(np.radians(pa)), minor * np.cos(np.radians(pa))
                )
            )
            source.err_dec = (
                major
                * minor
                / np.hypot(
                    major * np.cos(np.radians(pa)), minor * np.sin(np.radians(pa))
                )
            )
    else:
        source.err_ra = source.err_dec = -1

    if model[prefix + "theta"].vary:
        # pa error
        off1 = wcshelper.pix2sky(
            [xo + sx * np.cos(np.radians(theta)), yo + sy * np.sin(np.radians(theta))]
        )
        # offset by 1 degree
        off2 = wcshelper.pix2sky(
            [
                xo + sx * np.cos(np.radians(theta + 1)),
                yo + sy * np.sin(np.radians(theta + 1)),
            ]
        )
        # scale the initial theta error by this amount
        source.err_pa = (
            abs(
                bear(ref[0], ref[1], off1[0], off1[1])
                - bear(ref[0], ref[1], off2[0], off2[1])
            )
            * err_theta
        )
    else:
        source.err_pa = ERR_MASK

    if model[prefix + "sx"].vary and model[prefix + "sy"].vary:
        # major axis error
        ref = wcshelper.pix2sky(
            [xo + sx * np.cos(np.radians(theta)), yo + sy * np.sin(np.radians(theta))]
        )
        # offset by 0.1 pixels
        offset = wcshelper.pix2sky(
            [
                xo + (sx + 0.1) * np.cos(np.radians(theta)),
                yo + sy * np.sin(np.radians(theta)),
            ]
        )
        source.err_a = gcd(ref[0], ref[1], offset[0], offset[1]) / 0.1 * err_sx * 3600

        # minor axis error
        ref = wcshelper.pix2sky(
            [
                xo + sx * np.cos(np.radians(theta + 90)),
                yo + sy * np.sin(np.radians(theta + 90)),
            ]
        )
        # offset by 0.1 pixels
        offset = wcshelper.pix2sky(
            [
                xo + sx * np.cos(np.radians(theta + 90)),
                yo + (sy + 0.1) * np.sin(np.radians(theta + 90)),
            ]
        )
        source.err_b = gcd(ref[0], ref[1], offset[0], offset[1]) / 0.1 * err_sy * 3600
    else:
        source.err_a = source.err_b = ERR_MASK
    sqerr: float = 0
    sqerr += (
        (source.err_peak_flux / source.peak_flux) ** 2
        if source.err_peak_flux > 0
        else 0
    )
    sqerr += (source.err_a / source.a) ** 2 if source.err_a > 0 else 0
    sqerr += (source.err_b / source.b) ** 2 if source.err_b > 0 else 0
    source.err_int_flux = abs(source.int_flux * np.sqrt(sqerr))

    return source


def ntwodgaussian_lmfit(
    params: lmfit.Parameters,
) -> Callable[[NDArray[Any], NDArray[Any]], NDArray[np.float64]]:
    """
    Convert an lmfit.Parameters object into a function which calculates the
    model.


    Parameters
    ----------
    params : lmfit.Parameters
        Model parameters, can have multiple components.

    Returns
    -------
    model : func
        A function f(x,y) that will compute the model.
    """

    def rfunc(x: NDArray[Any], y: NDArray[Any]) -> NDArray[np.float64]:
        """
        Compute the model given by params, at pixel coordinates x,y

        Parameters
        ----------
        x, y : numpy.ndarray
            The x/y pixel coordinates at which the model is being evaluated

        Returns
        -------
        result : numpy.ndarray
            Model
        """
        # stays None if there are no components
        result: Any = None
        for i in range(int(params["components"].value)):
            prefix = f"c{i}_"
            # I hope this doesn't kill our run time
            amp = np.nan_to_num(params[prefix + "amp"].value)
            xo = params[prefix + "xo"].value
            yo = params[prefix + "yo"].value
            sx = params[prefix + "sx"].value
            sy = params[prefix + "sy"].value
            theta = params[prefix + "theta"].value
            if result is not None:
                result += elliptical_gaussian(x, y, amp, xo, yo, sx, sy, theta)
            else:
                result = elliptical_gaussian(x, y, amp, xo, yo, sx, sy, theta)
        return result

    return rfunc


def do_lmfit(
    data: NDArray[Any],
    params: lmfit.Parameters,
    B: NDArray[np.float64] | None = None,
    errs: NDArray[Any] | float | None = None,
    dojac: bool = True,
) -> tuple[lmfit.minimizer.MinimizerResult, lmfit.Parameters]:
    """
    Fit the model to the data
    data may contain 'flagged' or 'masked' data with the value of np.nan

    Parameters
    ----------
    data : 2d-array
        Image data

    params : lmfit.Parameters
        Initial model guess.

    B : 2d-array
        B matrix to be used in residual calculations.
        Default = None.

    errs : 1d-array

    dojac : bool
        If true then an analytic jacobian will be passed to the fitter

    Returns
    -------
    result : ?
        lmfit.minimize result.

    params : lmfit.Params
        Fitted model.

    See Also
    --------
    :func:`AegeanTools.fitting.lmfit_jacobian`

    """
    # lmfit makes its own copy of the params, so the initial conditions won't change
    data = np.array(data)
    mask = np.where(np.isfinite(data))

    def residual(
        params: lmfit.Parameters,
        x: NDArray[Any],
        y: NDArray[Any],
        B: NDArray[np.float64] | None = None,
        errs: NDArray[Any] | float | None = None,
    ) -> NDArray[np.float64]:
        """
        The residual function required by lmfit

        Parameters
        ----------
        params: lmfit.Params
            The parameters of the model being fit

        Returns
        -------
        result : numpy.ndarray
            Model - Data
        """
        f = ntwodgaussian_lmfit(params)  # A function describing the model
        model = f(*mask)  # The actual model

        if np.any(~np.isfinite(model)):
            raise AegeanNaNModelError(
                "lmfit optimisation has return NaN in the parameter set. "
            )

        if B is None:
            return model - data[mask]
        else:
            return (model - data[mask]).dot(B)

    if dojac:
        result = lmfit.minimize(
            residual,
            params,
            kws={"x": mask[0], "y": mask[1], "B": B, "errs": errs},
            Dfun=lmfit_jacobian,
        )
    else:
        result = lmfit.minimize(
            residual, params, kws={"x": mask[0], "y": mask[1], "B": B, "errs": errs}
        )

    # The fit made the residual into what it is with B. Make it (model - data)
    # again, from the model: undoing B needs its inverse, which takes as long
    # as making B did
    if B is not None:
        result.residual = residual(result.params, mask[0], mask[1])
    return result, params


def covar_errors(
    params: lmfit.Parameters,
    data: NDArray[Any],
    errs: NDArray[Any] | float | None,
    B: NDArray[np.float64] | None,
    C: NDArray[np.float64] | None = None,
) -> lmfit.Parameters:
    r"""
    Take a set of parameters that were fit with lmfit, and replace the errors
    with the 1\sigma errors calculated using the covariance matrix. The
    correlations between the parameters are replaced as well.


    Parameters
    ----------
    params : lmfit.Parameters
        Model

    data : 2d-array
        Image data

    errs : 2d-array ?
        Image noise.

    B : 2d-array
        B matrix, which the fit was made with. See `AegeanTools.fitting.Bmatrix`

    C : 2d-array
        C matrix. Optional, and only used when B is not given: B is then made
        from it.

    Returns
    -------
    params : lmfit.Parameters
        Modified model.

    Notes
    -----
    The uncertainties are those of the fit that B was used for, so they are
    calculated with B as well. They used to be calculated with the inverse of
    C, and C can not be inverted for an image with many pixels across its beam:
    the uncertainties were then wrong, or not numbers at all.
    """

    mask = np.where(np.isfinite(data))
    onesigma: NDArray[Any] | list[float]

    if B is None and C is not None:
        B = Bmatrix(C)

    # calculate the proper parameter errors and copy them across.
    try:
        J = lmfit_jacobian(params, mask[0], mask[1], B=B, errs=errs)
        covar = np.transpose(J).dot(J)
        covar = inv(covar)
        onesigma = np.sqrt(np.diag(covar))
    except (np.linalg.LinAlgError, ValueError):
        # the errors are unknown, which becomes an error of -1 later on
        onesigma = [np.nan] * len(params)
        covar = None

    # onesigma has the errors of all the components, one after the other
    fitted = [
        f"c{i}_{p}"
        for i in range(int(params["components"].value))
        for p in ["amp", "xo", "yo", "sx", "sy", "theta"]
        if params[f"c{i}_{p}"].vary
    ]
    for j, p in enumerate(fitted):
        params[p].stderr = onesigma[j]
        params[p].correl = None
        if covar is not None:
            params[p].correl = {
                q: covar[j, k] / (onesigma[j] * onesigma[k])
                for k, q in enumerate(fitted)
                if k != j
            }

    return params
