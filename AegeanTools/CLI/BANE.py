#! /usr/bin/env python

# standard imports
from __future__ import annotations

import math
import multiprocessing
import os

import configargparse
from astropy.io import fits

from AegeanTools import BANE, __citation__, __version__, fits_tools
from AegeanTools.logging import logger, logging

__author__ = "Paul Hancock"


def main() -> int:
    parser = configargparse.ArgumentParser(prog="BANE", prefix_chars="-")
    parser.add_argument("image", nargs="?", default=None)
    group1 = parser.add_argument_group("Configuration Options")
    # Add configuration file argument
    group1.add_argument("--config", is_config_file=True, help="Path to the config file")

    group1.add_argument(
        "--out",
        dest="out_base",
        type=str,
        help="Basename for output images default: FileName_{bkg,rms}.fits",
    )
    group1.add_argument(
        "--grid",
        dest="step_size",
        type=int,
        nargs=2,
        help="The [x,y] size of the grid to use (units = pixels). Default = ~4* beam size square.",
    )
    group1.add_argument(
        "--box",
        dest="box_size",
        type=int,
        nargs=2,
        help="The [x,y] size of the box over which the "
        "rms/bkg is calculated (units = pixels). Default = 5*grid.",
    )
    group1.add_argument(
        "--cores",
        dest="cores",
        type=int,
        help="Number of cores to use. Default = all available.",
    )
    group1.add_argument(
        "--slice",
        dest="cube_index",
        type=int,
        default=None,
        help="If the input data is a cube, then this slice "
        "will determine the array index of the image "
        "which will be processed by BANE, and the outputs are "
        "images of that slice. Slices are counted from 0, and a negative "
        "slice is refused. Default: every slice of a cube is "
        "processed, and the outputs are cubes.",
    )
    group1.add_argument(
        "--nomask",
        dest="mask",
        action="store_false",
        default=True,
        help="Don't mask the output array [default = mask]",
    )
    group1.add_argument(
        "--noclobber",
        dest="clobber",
        action="store_false",
        default=True,
        help="Don't run if output files already exist. Default is to run+overwrite.",
    )
    group1.add_argument(
        "--debug", dest="debug", action="store_true", help="debug mode, default=False"
    )
    group1.add_argument(
        "--compress",
        dest="compress",
        action="store_true",
        default=False,
        help="Produce a compressed output file. A cube needs --slice for this.",
    )
    group1.add_argument(
        "--cite",
        dest="cite",
        action="store_true",
        default=False,
        help="Show citation information.",
    )

    parser.set_defaults(
        out_base=None,
        step_size=None,
        box_size=None,
        cores=multiprocessing.cpu_count(),
        debug=False,
    )

    options = parser.parse_args()

    if options.cube_index is not None and options.cube_index < 0:
        parser.error(f"--slice must be 0 or more, not {options.cube_index}")

    if options.cite:
        print(__citation__)
        return 0

    if options.image is None:
        parser.print_help()
        return 0

    # Get the BANE logger.
    logging_level = logging.DEBUG if options.debug else logging.INFO
    logger.setLevel(logging_level)
    logger.info(f"This is BANE {__version__}")

    if not os.path.exists(options.image):
        logger.error(f"File not found: {options.image} ")
        return 1

    if options.out_base is None:
        options.out_base = os.path.splitext(options.image)[0]

    if not options.clobber:
        bkgout = options.out_base + "_bkg.fits"
        rmsout = options.out_base + "_rms.fits"
        if os.path.exists(bkgout) and os.path.exists(rmsout):
            logger.error(f"{bkgout} and {rmsout} exist and you said noclobber")
            logger.error("Not running")
            return 1

    # an image of more than one plane gives maps of them all, unless one is chosen
    planes = math.prod(fits_tools.plane_shape(fits.getheader(options.image)))
    if options.cube_index is None and planes > 1:
        if options.compress:
            logger.error(f"{options.image} has {planes} planes, and only the maps")
            logger.error("of one plane can be compressed. Choose it with --slice")
            return 1
        BANE.filter_cube(
            im_name=options.image,
            out_base=options.out_base,
            step_size=options.step_size,
            box_size=options.box_size,
            cores=options.cores,
            mask=options.mask,
        )
        return 0

    BANE.filter_image(
        im_name=options.image,
        out_base=options.out_base,
        step_size=options.step_size,
        box_size=options.box_size,
        cores=options.cores,
        mask=options.mask,
        compressed=options.compress,
        cube_index=options.cube_index,
    )
    return 0
