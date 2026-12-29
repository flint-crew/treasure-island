# AegeanTools software package

Programs included:
-  `aegean` - The Aegean source finding program. All your radio astronomy source finding needs in one spiffy program.
- `BANE` - The Background and Noise Estimation tool. For providing high quality background and noise images for use with Aegean, at a small fraction of the cost of a full box-car smooth.
- `MIMAS` - The Multi-resolution Image Masking tool for Aegean Software. For creating image regions which can be used to restrict the source finding of Aegean, to mask fits files, and to create ds9 region files.
- `SR6` - A tool for shrinking and growing fits files, such as those created with `BANE.py --compress`. Shrinking is done by decimation, growing is done by linear interpolation.
- `AeRes` - A tool for adding or subtracting sources from an image - "Aegean Residual". Catalogues must be in Aegean readable format (eg, written by Aegean, modified by user). This can be used to look for missed sources, mis-characterised sources, or for simulating new images.
- `AeReg` - A tool for adjusting an existing catalogue of sources by regrouping or resizing the components - "Aegean Regroup". Uses the same strategies as the Aegean priorized fitting pre-processing.

## Installing

AegeanTools is built and tested on python 3.10-3.13.

This repository is a fork of [PaulHancock/Aegean](https://github.com/PaulHancock/Aegean), with changes that are listed in the [changelog](CHANGELOG.md).

You can install it via pip using
`pip install git+https://github.com/flint-crew/treasure-island.git`

Or you can clone the repository and then use `pip install .` (the version number comes from the git tags, so a downloaded zip file won't work).

To work on the code use [uv](https://docs.astral.sh/uv/): `uv sync` installs it into `.venv` with the versions of the dependencies that are in `uv.lock`, and `uv run pytest` runs the tests. `uv lock --upgrade` updates those versions. `pip` doesn't use `uv.lock`, and installs the newest versions instead.

Three kinds of tests guard the results. Those in `tests/truth` compare what is measured in simulated images with what was put into them, and those in `tests/invariants` check what must hold whatever the method, such as the columns of the catalogues and the options of the programs. Those in `tests/pinned` compare the catalogues and maps of the test images with the ones in `tests/pinned/reference`, so that the results do not move without it being seen. A change that is meant to move the results updates the references with `uv run pytest tests/pinned tests/invariants --update-pinned`, in the same pull request, with a line in the changelog: the diff of the references shows what moved and by how much.

The style and the types of the code are checked as well. `uvx pre-commit run --all-files` runs [ruff](https://docs.astral.sh/ruff/) and some checks of the files, with the versions that are in `.pre-commit-config.yaml`, and after `uvx pre-commit install` git runs them before every commit. `uv run mypy` checks the types. The commits that only reformatted the code are listed in `.git-blame-ignore-revs`: GitHub leaves them out of its blame view, and `git config blame.ignoreRevsFile .git-blame-ignore-revs` makes `git blame` do the same.

To build a docker image, which uses the versions in `uv.lock`, use `./containers/docker_build.sh`.

`pip install AegeanTools` and the `paulhancock/aegean` docker image are the original version, without the changes in this fork.

`BANE` on a cube measures every plane and writes the background and the noise as cubes, and `aegean --slice` reads the plane of the same number from them. `BANE --slice` gives the images of one plane.

The islands of an image are fitted one after the other unless more is asked for: `aegean --fitcores 8` fits them with 8 processes, which is of use for more than about 500 islands, and `SourceFinder.find_sources_in_image` takes an `executor` from `concurrent.futures` or from dask.

## Help
Please see the [wiki pages](https://github.com/PaulHancock/Aegean/wiki) for some help and examples. If you have questions that are not answered in the wiki please feel free to email me. If you have found a bug or some inconsistency in the code please [submit a ticket](https://github.com/PaulHancock/Aegean/issues) (which will trigger an email to me) and I'll get right on it.

## Credit

If you use Aegean or any of the AegeanTools for your research please give credit by citing:
- Paper 1, [Hancock et al 2012, MNRAS, 422, 1812](http://adsabs.harvard.edu/abs/2012MNRAS.422.1812H)
- Paper 2, [Hancock et al 2018, PASA, 35, 11H](http://adsabs.harvard.edu/abs/2018PASA...35...11H)

Until there is a more appropriate method for crediting software development and maintenance, please also consider including me as a co-author on publications which rely on Aegean or AegeanTools.


## Status

[![Build Status](https://travis-ci.org/PaulHancock/Aegean.svg?branch=master)](https://travis-ci.org/PaulHancock/Aegean) [![Documentation Status](https://readthedocs.org/projects/aegeantools/badge/?version=latest)](http://aegeantools.readthedocs.io/en/latest/?badge=latest)

[![FAIR checklist badge](https://fairsoftwarechecklist.net/badge.svg)](https://fairsoftwarechecklist.net/v0.2?f=31&a=32113&i=32322&r=132)


[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.3474072.svg)](https://doi.org/10.5281/zenodo.3474072)
