#! /usr/bin/env python
"""
Test fitting.py
"""

from __future__ import annotations

import lmfit
import numpy as np
import pytest
from astropy.io import fits

from AegeanTools import fitting
from AegeanTools.models import ComponentSource
from AegeanTools.wcs_helpers import WCSHelper

__author__ = "Paul Hancock"


def make_model():
    """Test that we can make lmfit.Parameter models"""
    model = lmfit.Parameters()
    model.add("c0_amp", 1, vary=True)
    model.add("c0_xo", 5, vary=True)
    model.add("c0_yo", 5, vary=True)
    model.add("c0_sx", 2.001, vary=False)
    model.add("c0_sy", 2, vary=False)
    model.add("c0_theta", 0, vary=False)
    model.add("components", 1, vary=False)
    return model


def test_elliptical_gaussian():
    """Test our elliptical gaussian creation function"""
    x, y = np.indices((3, 3))
    gauss = fitting.elliptical_gaussian(x, y, amp=1, xo=0, yo=1, sx=1, sy=1, theta=0)
    if np.any(np.isnan(gauss)):
        raise AssertionError()
    gauss = fitting.elliptical_gaussian(
        x, y, amp=1, xo=0, yo=1, sx=1, sy=1, theta=np.inf
    )
    if not (np.all(np.isnan(gauss))):
        raise AssertionError()


def test_CandBmatrix():
    """Test that C and B matricies can be created without error"""
    x, y = map(np.ravel, np.indices((3, 3)))
    C = fitting.Cmatrix(x, y, sx=1, sy=2, theta=0)
    if np.any(np.isnan(C)):
        raise AssertionError()
    B = fitting.Bmatrix(C)
    if np.any(np.isnan(B)):
        raise AssertionError()


def test_hessian_shape():
    """Test that the hessian has the correct shape"""
    # test a single component model
    model = make_model()
    nvar = 3
    x, y = np.indices((10, 10))
    Hij = fitting.hessian(model, x, y)
    if not (Hij.shape == (nvar, nvar, 10, 10)):
        raise AssertionError()

    # now add another component
    model.add("c1_amp", 1, vary=True)
    model.add("c1_xo", 5, vary=True)
    model.add("c1_yo", 5, vary=True)
    model.add("c1_sx", 2.001, vary=True)
    model.add("c1_sy", 2, vary=True)
    model.add("c1_theta", 0, vary=True)
    nvar = 9
    model["components"].value = 2
    Hij = fitting.hessian(model, x, y)
    if not (Hij.shape == (nvar, nvar, 10, 10)):
        raise AssertionError()


def test_jacobian_shape():
    """
    Test to see if the Jacobian matrix if of the right shape
    This includes a single source model with only 4 variable params
    """
    model = make_model()
    nvar = 3
    x, y = np.indices((10, 10))
    Jij = fitting.jacobian(model, x, y)
    if not (Jij.shape == (nvar, 10, 10)):
        raise AssertionError()

    model.add("c1_amp", 1, vary=True)
    model.add("c1_xo", 5, vary=True)
    model.add("c1_yo", 5, vary=True)
    model.add("c1_sx", 2.001, vary=True)
    model.add("c1_sy", 2, vary=True)
    model.add("c1_theta", 0, vary=True)
    nvar = 9
    model["components"].value = 2
    Jij = fitting.jacobian(model, x, y)
    if not (Jij.shape == (nvar, 10, 10)):
        raise AssertionError()


def test_emp_vs_ana_jacobian():
    """Test that the empirical and analytic Jacobians agree"""
    model = make_model()

    x, y = np.indices((10, 10))
    emp_Jij = fitting.emp_jacobian(model, x, y)
    ana_Jij = fitting.jacobian(model, x, y)
    diff = np.abs(ana_Jij - emp_Jij)
    if not (np.max(diff) < 1e-5):
        raise AssertionError()

    model.add("c1_amp", 1, vary=True)
    model.add("c1_xo", 5, vary=True)
    model.add("c1_yo", 5, vary=True)
    model.add("c1_sx", 2.001, vary=True)
    model.add("c1_sy", 2, vary=True)
    model.add("c1_theta", 0, vary=True)

    model["components"].value = 2
    emp_Jij = fitting.emp_jacobian(model, x, y)
    ana_Jij = fitting.jacobian(model, x, y)
    diff = np.abs(ana_Jij - emp_Jij)
    if not (np.max(diff) < 1e-3):
        raise AssertionError()


def test_emp_vs_ana_hessian():
    """Test that the empirical and analytical Hessians agree"""
    model = make_model()

    x, y = np.indices((10, 10))
    emp_Hij = fitting.emp_hessian(model, x, y)
    ana_Hij = fitting.hessian(model, x, y)
    diff = np.abs(ana_Hij - emp_Hij)
    if not (np.max(diff) < 1e-5):
        raise AssertionError()

    model.add("c1_amp", 1, vary=True)
    model.add("c1_xo", 5, vary=True)
    model.add("c1_yo", 5, vary=True)
    model.add("c1_sx", 2.001, vary=True)
    model.add("c1_sy", 2, vary=True)
    model.add("c1_theta", 0, vary=True)

    model["components"].value = 2
    emp_Hij = fitting.emp_hessian(model, x, y)
    ana_Hij = fitting.hessian(model, x, y)
    diff = np.abs(ana_Hij - emp_Hij)
    if not (np.max(diff) < 1):
        raise AssertionError()


def test_make_ita():
    """Test make_ita"""
    noise = np.random.random((10, 10))
    ita = fitting.make_ita(noise)
    if not (ita.shape == (100, 100)):
        raise AssertionError()
    noise *= np.nan
    ita = fitting.make_ita(noise)
    if not (len(ita) == 0):
        raise AssertionError()


def test_RB_bias():
    """Test RB_bias"""
    data = np.random.random((4, 4))
    model = make_model()
    bias = fitting.RB_bias(data, model)
    if not (len(bias) == 3):
        raise AssertionError()


def test_bias_correct():
    """test that bias_correct does things"""
    data = np.random.random((4, 4))
    model = make_model()
    fitting.bias_correct(model, data)


def test_fit_keeps_initial_params():
    """The fit must not change the parameters that it starts from"""
    x, y = np.indices((41, 41))
    data = fitting.ntwodgaussian_lmfit(make_elongated_model(amp=10))(x, y)
    start = make_elongated_model(amp=9, theta=10)
    start["c0_sx"].min, start["c0_sx"].max = 1, 8
    before = start.dumps()
    result, _ = fitting.do_lmfit(data, start)
    if np.isclose(result.params["c0_amp"].value, 9):
        raise AssertionError("nothing was fit")
    if not start.dumps() == before:
        raise AssertionError("the initial parameters were changed")


def test_covar_errors_singular():
    """
    A singular covariance matrix should give unknown errors (nan), not a crash
    """
    # A component far outside the image makes no difference to any pixel, so
    # all its derivatives are zero and the covariance matrix can't be inverted
    model = make_model()
    model["c0_xo"].value = 1000
    for C in [None, np.eye(100)]:
        fitted = fitting.covar_errors(model, np.ones((10, 10)), errs=1, B=None, C=C)
        for p in ["amp", "xo", "yo"]:
            stderr = fitted["c0_" + p].stderr
            if not np.isnan(stderr):
                raise AssertionError(f"stderr of {p} is {stderr}")
            fitted["c0_" + p].stderr = None


FWHM2CC = 1 / (2 * np.sqrt(2 * np.log(2)))


def correlation_of_a_beam(beam, size):
    """
    The correlation that the fit takes the noise to have, between all the pixels
    of a square image whose beam has a FWHM of this many pixels
    """
    x, y = map(np.ravel, np.indices((size, size)))
    sigma = beam * FWHM2CC / np.sqrt(2)
    return fitting.Cmatrix(x, y, sigma, sigma, 0.0)


def with_a_floor(C, floor=1e-3):
    """The same correlation, of noise that has a part which is not correlated"""
    return (1 - floor) * C + floor * np.eye(len(C))


def source_in_a_beam(beam, size):
    """A model of an extended source in the middle of the image, all of it fitted"""
    model = lmfit.Parameters()
    values = dict(
        amp=60.0,
        xo=size / 2 + 0.3,
        yo=size / 2 - 0.2,
        sx=2 * beam * FWHM2CC,
        sy=1.2 * beam * FWHM2CC,
        theta=20.0,
    )
    for name, value in values.items():
        model.add("c0_" + name, value, vary=True)
    model.add("components", 1, vary=False)
    return model


# The pixels across the beam, and the size of the image. With 12 pixels across
# the beam the correlation matrix can not be inverted
SAMPLINGS = [(3.5, 16), (12, 36)]


@pytest.mark.parametrize("beam, size", SAMPLINGS)
def test_covar_errors_of_a_well_sampled_image(beam, size):
    """
    The uncertainties are numbers, however many pixels there are across the
    beam, when B and C are both given, as the fit of an island gave them. They
    were then calculated with the inverse of C, which does not exist for a beam
    of many pixels: they were nan, or ten times too small.
    """
    C = correlation_of_a_beam(beam, size)
    data = np.ones((size, size))
    found = fitting.covar_errors(
        source_in_a_beam(beam, size), data, errs=1.0, B=fitting.Bmatrix(C), C=C
    )
    # A little noise that is not correlated makes a matrix that can be inverted,
    # and changes the uncertainties by a part in a hundred
    floored = with_a_floor(C)
    x, y = map(np.ravel, np.indices((size, size)))
    J = fitting.lmfit_jacobian(source_in_a_beam(beam, size), x, y)
    expected = np.sqrt(np.diag(np.linalg.inv(J.T @ np.linalg.inv(floored) @ J)))
    names = ["amp", "xo", "yo", "sx", "sy", "theta"]
    errors = np.array([found["c0_" + name].stderr for name in names])
    if not np.all(np.isfinite(errors)) or np.any(errors <= 0):
        raise AssertionError(f"the uncertainties are {errors}")
    if not np.allclose(errors, expected, rtol=0.03):
        raise AssertionError(f"the uncertainties are {errors}, not {expected}")


@pytest.mark.parametrize("beam, size", SAMPLINGS)
def test_covar_errors_makes_B_when_only_C_is_given(beam, size):
    """The uncertainties are the same with B, and with the C that it is made from"""
    C = correlation_of_a_beam(beam, size)
    data = np.ones((size, size))
    with_B = fitting.covar_errors(
        source_in_a_beam(beam, size), data, errs=1.0, B=fitting.Bmatrix(C)
    )
    with_C = fitting.covar_errors(
        source_in_a_beam(beam, size), data, errs=1.0, B=None, C=C
    )
    for name in ["amp", "xo", "yo", "sx", "sy", "theta"]:
        a, b = with_B["c0_" + name].stderr, with_C["c0_" + name].stderr
        if not np.isclose(a, b, rtol=1e-9):
            raise AssertionError(f"{name}: {a} with B and {b} with C")


@pytest.mark.parametrize("beam, size", SAMPLINGS)
def test_Bmatrix_is_a_root_of_the_inverse(beam, size):
    """
    B.dot(B') is the inverse of C, which is all that the fit needs of B. It is
    made from the Cholesky factor of C, and is the same to the fit as the one
    that is made from the eigenvalues, which was the only one.
    """
    C = with_a_floor(correlation_of_a_beam(beam, size))
    identity = np.eye(len(C))
    B, from_eigenvalues = fitting.Bmatrix(C), fitting._bmatrix_eigen(C)
    for name, matrix in [("Bmatrix", B), ("_bmatrix_eigen", from_eigenvalues)]:
        if not np.allclose(matrix @ matrix.T @ C, identity, rtol=0, atol=1e-8):
            raise AssertionError(f"{name} is not a root of the inverse of C")
    # this one is triangular, which the other is not: they are not the same
    # matrix, and they weight a residual to the same chi squared
    if not np.array_equal(B, np.triu(B)) or np.allclose(B, from_eigenvalues):
        raise AssertionError("B is not made from a Cholesky factor")
    residual = np.random.default_rng(2).normal(size=len(C))
    chi2 = np.sum((residual @ B) ** 2)
    expected = np.sum((residual @ from_eigenvalues) ** 2)
    if not np.isclose(chi2, expected, rtol=1e-9):
        raise AssertionError(f"chi squared is {chi2} and not {expected}")


def test_Bmatrix_of_a_matrix_without_a_Cholesky_factor(monkeypatch):
    """
    A matrix with an eigenvalue that is not above zero has no Cholesky factor.
    B is then made from its eigenvalues, the smallest of which are given a
    minimum, as it always was
    """
    # eigenvalues of 3 and -1
    C = np.array([[1.0, 2.0], [2.0, 1.0]])
    if not np.array_equal(fitting.Bmatrix(C), fitting._bmatrix_eigen(C)):
        raise AssertionError("B is not the one from the eigenvalues")

    # and so it is if the factor can not be inverted, which LAPACK says with a
    # number that is not zero
    C = with_a_floor(correlation_of_a_beam(3.5, 8))
    if np.array_equal(fitting.Bmatrix(C), fitting._bmatrix_eigen(C)):
        raise AssertionError("this matrix has a Cholesky factor that is not used")
    monkeypatch.setattr(
        fitting.lapack, "dtrtri", lambda matrix, **kwargs: (matrix, 1), raising=True
    )
    if not np.array_equal(fitting.Bmatrix(C), fitting._bmatrix_eigen(C)):
        raise AssertionError("B is not the one from the eigenvalues")


def test_Bmatrix_of_a_singular_matrix():
    """
    The correlation of a beam of 12 pixels, without a floor, is singular to the
    precision of the numbers. There is a B for it all the same, by whichever
    of the two ways
    """
    C = correlation_of_a_beam(12, 36)
    B = fitting.Bmatrix(C)
    if B.shape != C.shape or not np.all(np.isfinite(B)):
        raise AssertionError("there is no B for a singular matrix")


def test_the_fit_is_the_same_with_either_B():
    """A fit does not depend on which root of the inverse of C it is given"""
    size = 16
    x, y = np.indices((size, size))
    rng = np.random.default_rng(3)
    data = fitting.ntwodgaussian_lmfit(source_in_a_beam(3.5, size))(x, y)
    data += rng.normal(size=(size, size))
    C = with_a_floor(correlation_of_a_beam(3.5, size))
    found = []
    for B in (fitting.Bmatrix(C), fitting._bmatrix_eigen(C)):
        start = source_in_a_beam(3.5, size)
        start["c0_amp"].value = 50
        result, _ = fitting.do_lmfit(data, start, B=B)
        model = fitting.covar_errors(result.params, data, errs=1.0, B=B)
        found.append(
            [
                (model["c0_" + name].value, model["c0_" + name].stderr)
                for name in ["amp", "xo", "yo", "sx", "sy", "theta"]
            ]
        )
    if not np.allclose(found[0], found[1], rtol=1e-6):
        raise AssertionError(f"{found[0]} with one B and {found[1]} with the other")


def test_do_lmfit_gives_the_residual_of_the_model():
    """
    A fit that weights the pixels with B still gives model - data as its
    residual, and not the weighted residual that it worked with
    """
    size = 16
    x, y = np.indices((size, size))
    truth = source_in_a_beam(3.5, size)
    rng = np.random.default_rng(1)
    data = fitting.ntwodgaussian_lmfit(truth)(x, y) + rng.normal(size=(size, size))
    start = source_in_a_beam(3.5, size)
    start["c0_amp"].value = 50
    B = fitting.Bmatrix(with_a_floor(correlation_of_a_beam(3.5, size)))
    result, _ = fitting.do_lmfit(data, start, B=B)
    if np.isclose(result.params["c0_amp"].value, 50):
        raise AssertionError("nothing was fit")
    expected = (fitting.ntwodgaussian_lmfit(result.params)(x, y) - data).ravel()
    if not np.allclose(result.residual, expected, rtol=0, atol=1e-12):
        raise AssertionError(
            f"the residual is off by {np.max(np.abs(result.residual - expected))}"
        )


def make_elongated_model(amp=1, theta=25, prefix="c0_", xo=20, yo=20):
    """Make a model of one elongated component for which everything is fit"""
    model = lmfit.Parameters()
    values = dict(amp=amp, xo=xo, yo=yo, sx=4, sy=2, theta=theta)
    for name, value in values.items():
        model.add(prefix + name, value, vary=True)
    model.add("components", 1, vary=False)
    return model


def test_theta_derivatives():
    """
    The derivatives with respect to theta must be per degree, the same as theta.
    This doesn't show for components that are nearly circular
    """
    model = make_elongated_model()
    x, y = np.indices((41, 41))
    for func in ["jacobian", "hessian"]:
        ana = getattr(fitting, func)(model, x, y)[-1]
        emp = getattr(fitting, "emp_" + func)(model, x, y)[-1]
        # the empirical second derivatives are not very precise
        if not np.allclose(ana, emp, atol=1e-2 * np.max(np.abs(emp))):
            raise AssertionError(f"the theta part of the {func} is wrong")


def test_fit_finds_theta():
    """The fit must find the angle and shape when it starts from a wrong angle"""
    x, y = np.indices((41, 41))
    truth = make_elongated_model(amp=10, theta=60)
    data = fitting.ntwodgaussian_lmfit(truth)(x, y)

    start = make_elongated_model(amp=9, theta=0)
    start["c0_sx"].value, start["c0_sy"].value = 3.1, 2.9
    result, _ = fitting.do_lmfit(data, start)
    model = fitting.ntwodgaussian_lmfit(result.params)(x, y)
    if not np.allclose(model, data, atol=1e-3):
        raise AssertionError(f"largest residual {np.max(np.abs(model - data))}")


def test_covar_errors_components():
    """Each component must get its own errors, not those of the first one"""
    pars = ["amp", "xo", "yo", "sx", "sy", "theta"]
    bright = make_elongated_model(amp=100, xo=20)
    faint = make_elongated_model(amp=10, xo=60, prefix="c1_")
    both = bright.copy()
    for p in pars:
        both.add(faint["c1_" + p])
    both["components"].value = 2
    data = np.ones((81, 41))

    # they are too far apart to affect each other, so the errors should be the
    # same as when each of them is on its own
    both = fitting.covar_errors(both, data, errs=1, B=None)
    for prefix, amp, xo in [("c0_", 100, 20), ("c1_", 10, 60)]:
        alone = make_elongated_model(amp=amp, xo=xo)
        alone = fitting.covar_errors(alone, data, errs=1, B=None)
        for p in pars:
            err, expected = both[prefix + p].stderr, alone["c0_" + p].stderr
            if not np.isclose(err, expected, rtol=1e-3):
                raise AssertionError(f"{prefix + p}: {err} != {expected}")


def test_pa_error_all_angles():
    """
    The error on the position angle must not depend on the angle, also where the
    position angle goes from 360 back to 0 degrees
    """
    pix = 2 / 3600
    header = fits.Header()
    header.update(
        CTYPE1="RA---SIN",
        CRVAL1=180.0,
        CRPIX1=20,
        CDELT1=-pix,
        CUNIT1="deg",
        CTYPE2="DEC--SIN",
        CRVAL2=0.0,
        CRPIX2=20,
        CDELT2=pix,
        CUNIT2="deg",
        BMAJ=5 * pix,
        BMIN=5 * pix,
        BPA=0.0,
    )
    helper = WCSHelper.from_header(header)
    for theta in np.arange(-179.5, 180):
        model = make_elongated_model(theta=theta)
        for p in model:
            model[p].stderr = 0.1
        model["c0_theta"].stderr = 2
        source = ComponentSource()
        source.source = 0
        source.a, source.b, source.peak_flux, source.int_flux = 4, 2, 1, 1
        source = fitting.errors(source, model, helper)
        # the pixels are square, so a degree in the image is a degree on the sky
        if not np.isclose(source.err_pa, 2, rtol=1e-3):
            raise AssertionError(f"theta={theta}: err_pa is {source.err_pa}, not 2")


if __name__ == "__main__":
    # introspect and run all the functions starting with 'test'
    for f in dir():
        if f.startswith("test"):
            print(f)
            globals()[f]()
