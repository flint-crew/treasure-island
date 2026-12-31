### December 31 2026

Aegean
- **Other ways to guess the components of an island can be asked for, with `--initialisers`.** An island has one guess: a component at each local maximum of its pixels. The noise gives a source that is wider than the beam several maxima, so such a source is split, and two sources that are closer than about a beam have one maximum between them, so they are fitted as one, however bright they are. There are now three initialisers, which each give guesses of the model of an island. `peaks` is the guess that there was. It is the only one that is used unless others are named, so a run without the option guesses as it did. `prominent` is a component at each maximum that stands 3 sigma or more above the saddle that joins it to a higher one, which few of the maxima of the noise do. `mixture` is one, two and three gaussians that are most like the flux of the island, found by expectation maximisation, which need no maximum each. With more than one initialiser every guess is fitted, and the fit with the best score for the number of its parameters is the one that is kept
- The option takes a list that is separated by commas, anywhere on the command line: `--initialisers peaks,prominent,mixture` is all three, and `initialisers = peaks,prominent,mixture` is the same in a configuration file. `find_sources_in_image` takes `initialisers` as a list of names. An island that the named ones have no guess for gets the guess of the peaks, so that every island is fitted whichever are named: `prominent` has no guess for an island with one maximum, and `mixture` has none for an island of a few pixels. If `estimate_lmfit_parinfo` is replaced, by a subclass, on the class or on a finder, it is the only guess of an island, as before
- **What all three find that the peaks do not.** In simulated images with a beam of 3.5 and of 5 pixels, in noise that is correlated with the covariance and in noise that is not with `--nocov`, 40 islands of each, the right number of components at the right places was found for: a source of 3 beams and 15 sigma in every island, where the peaks give 0 to 28%, and one of 5 beams and 50 sigma, which was run only with a beam of 3.5 pixels and `--nocov`, in every island of 20, where the peaks give none; two equal sources of 60 sigma that are 0.85 of a beam apart in every island, and 0.7 of a beam apart in 98 to 100%, where the peaks give 0 to 28% and none; a source of 67 sigma that is 1.2 beams from one of 200 in every island, and one of 20 sigma there in 72 to 95%, where the peaks give 0 to 5% and none; a point source of 40 sigma on a source of 3 beams in every island, for 0 to 2%; three sources in a row in every island, for 15 to 40%; a source of 7 sigma that is a beam from one of 20 in 58 to 80%, for 0 to 20%. A faint source that is longer than the beam is not split by the maxima that the noise gives it: one of 2 by 1 beams and 8 sigma is one component in 92 to 100% of islands, where the peaks give 12 to 88%. With the peaks the source of 67 sigma is not in the catalogue, and the one that it is blended with has 12% less than the flux of both. Point sources of 20 and of 1000 sigma are found as they are by the peaks
- **What all three get wrong that the peaks do not, which is why they are not the default.** Faint sources that have a maximum each are found less often, in noise that is correlated: two of 8 sigma that are 1.2 beams apart in 88 to 92% of islands, where the peaks find 95 to 100%, and five of 10 sigma in a row, 1.3 beams apart, in 72 to 92%, where the peaks find them all. Pairs of 10 sigma are found in 95 to 98%, where the peaks find 98 to 100%, and brighter ones as often as by the peaks. In noise that is not correlated, with `--nocov`, neither does well with these: the pair of 8 sigma is found in 55 to 65% of islands with all three and in 18 to 80% by the peaks, and the five in a row in 10 to 25% and in 5 to 75%
- A bright point source is split if the beam has wings. With 3% of the peak in a gaussian that is twice as wide as the beam, up to 27% of the sources of 200 sigma get a second component, and with 5% of it 38 to 57% of those of 150 sigma do. With the peaks 1% at most are split in noise that is correlated
- In the real test image and its galactic version four islands of one component get a second one of 4.1 to 5.3 sigma, which is about the seed clip, with its size or its place at a limit. For three of them, two sources with the shape of the beam are better than one component by 9 to 14 in the score, so there is something there that one gaussian is not like. What is poor is the shape that is then fitted for each of the two, which the pixels do not say: nothing counts against a fit that ends at its limits. Whether those components are sources is not known
- **The score of a fit** is its chi squared and a cost for each parameter that was fitted, as the Bayesian information criterion has it, with three changes. The noise is correlated between pixels, so the pixels of an island are fewer independent measurements than there are pixels: chi squared and the number of measurements are both divided by the number of pixels that the correlation spans, which is 3.5 for a beam of 3.5 pixels and 7.1 for one of 5. Counted in pixels, a source of 3 beams was split in every island with `--nocov`. And a gaussian is not expected to be like a source to better than 4% of its flux at a pixel, which is `MODEL_ERROR` of `_island_fit`: a residual of that size is no reason for another component. Without it the brightest source of the test image, of 260 sigma, is split in two. The residual is the one in the pixels, also for a fit with the covariance: the weighted residual chose three components for a point source when the noise was not correlated
- **A source with the shape of the beam counts for 3.5 parameters**, which is the third change, and `POINT_PARAMETERS` of `_island_fit`. A component has six parameters, three of which are its shape, and most sources have the shape of the beam. Two sources of 8 sigma that are 1.2 beams apart have a maximum each, with a dip of 2 sigma between them. One component with a shape can be 2.3 beams long and lie over both, and what it leaves is less than the noise. That is six parameters where two components are twelve, so the one was kept: the two were found in 6 to 8% of islands, and five sources in a row in 1% at most. If an island has more guesses than one, each is now also fitted with its components as sources with the shape of the beam, and that fit is scored too. If it is the best, its guess is the one that is kept, and what is measured is the fit of that guess with its shapes, as for any other island: for two faint sources that is the fit that the peaks make. Three parameters are fitted for such a source, and the half more is a preference for one source over two where the pixels do not say which it is. With 3, a source of 2 by 1 beams and 8 sigma was taken for two in 30 to 39% of islands, and one of 1.5 by 1 beams and 10 sigma in 19 to 21%; with 3.5 that is 1 to 4%. With 4, the two sources of 8 sigma were taken for one in 15 to 34%, and the five in a row for fewer in 41 to 71%
- **The amplitude of a bright source is no longer limited to 5% above its brightest pixel**, with any initialiser. The peak of a source is not at the centre of a pixel, and with a beam of 3.5 pixels the brightest pixel of a source at the corner of a pixel is 12% under its peak. The limit was 5% and 5 sigma above that pixel, so the fit of a bright source could not reach its peak: in simulated images 12% of the point sources of 300 sigma and 26% of those of 1000 sigma ended at the limit, with peak fluxes that were too low by 4 and by 22 times their uncertainties, and no flag. The limit is now what a source with the shape of the beam loses at the corner of a pixel, if that is more than 5%: 12% for a beam of 3.5 pixels, and 5.7% for one of 5. None of those sources end at it
- **This moves a few values of the catalogues, and `tests/pinned/reference` is updated.** The limit of the amplitude is all that changes a run without the option. No island has another number of components. In each of the blind catalogues of the real test image, of its cube and of its galactic version, of about 350 values, 7 to 13 moved by more than a tenth of their uncertainty, and 0 to 7 by more than their uncertainty. They are of one or two islands in each: those with a component that ended at the old limit, which ends at the new one, and blends that are close to degenerate, whose fit ends elsewhere after any change. With `--nocov` the source of island 10, of 40 sigma, has a peak flux that is 5% higher, by 1.9 times its uncertainty. The three components of island 1 of the galactic image are now flagged `FITERR`, as they already were on some machines. The catalogues of the synthetic image, of the region and of the priorized fits are the same, and so are the rows that the table of truth metrics had
- `blind_real_initialisers` pins the catalogue of the real image with all three initialisers. It has 58 components where the peaks give 62: five islands have one component where the peaks give two or three, and two have two where the peaks give one, which are two of the four above. 3 components are flagged `NOTFIT` where 8 were. It says what the choice between the fits gives now, not what is right
- **The table of truth metrics has the initialisers**, as rows that start with `initialisers`, and the truth tests have limits for them. Of 100 of each, in five realisations of the noise that is correlated, and with what the default finds after it: pairs of 8 sigma that are 1.2 beams apart are two components in 87 to 95 (96 to 98), and those of 10 sigma in 98 to 100 (99 to 100); pairs of 20 sigma that are 0.8 of a beam apart in 64 to 69 (0 to 3), and a beam apart in 99 to 100 (92 to 96); pairs of 60 sigma that are 0.6 of a beam apart in 75 to 81 (none), and 0.8 apart in 99 to 100 (none). A source of 2 by 1 beams and 8 sigma is one component in 94 to 100 (59 to 71), and one of 1.5 by 1 beams and 10 sigma in 98 to 100 (96 to 100)
- With `--maxsummits`, the components of an island beyond that number are listed with the shape of the beam and flagged `NOTFIT`, and the others are fitted. The help of the option said that no fitting is done for such an island, and now says this. `prominent` and `mixture` give guesses of no more components than that, all of which are fitted
- With the peaks alone the test images take as long as they did but for two blends, whose fits take another number of steps with the new limit: 0.47, 0.28 and 0.88 s for the three images, where it was 0.48, 0.40 and 0.70 s. With all three initialisers they take 0.83, 0.80 and 1.43 s. An island of one source with the shape of the beam has one guess, as the others start in the same place, and is fitted once: about 3 ms where the peaks take 2.5. A blend takes 26 to 36 ms where the peaks take 3 to 6, and a source of 3 beams 0.1 to 0.5 s where the peaks take 0.01 to 0.2. A model is not fitted if its parameters alone cost as much as the score of the best fit so far, and the matrix that weights the pixels of an island is made once for all of its fits
- The mixture is made in units of the beam, in which the beam is a circle. A beam that is not round is then as any other: with beams of 6 by 4 and of 7 by 3.5 pixels, at any angle, a point source is fitted once, and blends along the minor and along the major axis are found as often as with a round beam
- With all three initialisers and `--nocov`, a source of a hundred pixels across can be measured. For a gaussian of 128 by 96 pixels and 60 sigma the peaks guess hundreds of components, 866 in an image with noise that is correlated, and that fit is not done after ten minutes. With all three it is one component with a major axis of 128.4 pixels and a peak of 59.9, in 12 s: the guess of the peaks is not fitted at all, as its parameters alone cost more than the score of the fit of one component. In noise that is not correlated it takes 80 s, as `prominent` then guesses six components, which are fitted. With the covariance an island of that many pixels still needs a matrix of 11 GB
- In `_island_fit`: `add_component` gives a component its limits, for every guess; `guess_peaks`, `guess_prominent` and `guess_mixture` are the initialisers, by name in `INITIALISERS`; `prominences` and `mixture` are what the last two are made with, and `beam_axes` the units of the beam; `island_guesses` gives the guesses of an island, `island_candidates` the models that are fitted for them, of which `as_points` makes those of sources with the shape of the beam, and `model_score` the score of a fit. `fit_island` takes its `guess` as the only one, and uses the initialisers of the options without one. `FitOptions` has `initialisers`

### December 30 2026

Aegean
- **Sources in an image with many pixels across its beam have uncertainties again.** The fit weights the pixels with the correlation of the noise between them, and calculated the uncertainties with the inverse of that matrix, which does not exist for a beam of about 8 pixels or more. In simulated images with 8 pixels across the beam a quarter of the sources were flagged `FITERR` and had no uncertainties, and with 12 pixels nearly half were, with uncertainties for the others that were wrong by a factor of 40 or more. The uncertainties are now calculated with the matrix that the fit itself uses. None are flagged in those images, and the peak fluxes scatter by 0.9 to 1.3 times their uncertainties. For a beam of 5 pixels or less, as the test images have, the uncertainties are the same as before
- **Noise that is not all correlated between pixels no longer spoils the fit.** The correlation is taken to be a gaussian with the shape of the beam. Then there are patterns of pixels, such as those that change from one pixel to the next, in which the noise has almost no power, and the fit trusted them without limit. With a twentieth of the variance of the noise not correlated, the measurements scattered by 6 times their uncertainties for a beam of 5 pixels and by 200 times for a beam of 8. A thousandth of the variance is now taken not to be correlated, which is `NOISE_FLOOR` of `_island_fit`, and those measurements scatter by their uncertainties. In noise that is correlated as the fit expects little changes: with a floor from 1e-4 to 1e-2 the uncertainties are the same to half a percent, and the measurements to a tenth of their uncertainty
- An image whose noise is not correlated at all still needs `--nocov`. With the default the uncertainties are now too large, by up to 2.2 times, where the fits were wrong altogether
- **The fit of an island with the covariance is faster**, by 6 to 8 times for an island of 100 to 400 pixels and by about 3 to 4 times for one of thousands, and it needs half the memory. An island of 5,000 pixels takes 4 s and 0.7 GB, where it took 13.5 s and 1.4 GB. Islands of less than 100 pixels take the same time, 2 ms, and so do islands of many components, whose time is in the steps of the fit. The fit made three matrices that each took as long as the fit itself: one to weight the pixels, its inverse to give the residual of the fit, and the inverse of the correlation for the uncertainties. It makes the first with a Cholesky factor, in a tenth of the time, and no longer needs the other two
- **This moves the catalogues, because of the floor, and `tests/pinned/reference` is updated.** Of the 379 components of the pinned catalogues that are alone in their island, 0.7% of the values moved by more than a tenth of their uncertainty. Of the 153 that share an island, 11% did, and 4% by more than their uncertainty: the fit of a blend that is close to degenerate ends elsewhere after any change, as it does from one machine to another. Five values of components that are alone moved by more than their uncertainty. Four of them are of one source of the priorized catalogue, whose position moved by 6 times its uncertainty: its fit was nearly circular, and its position angle had an uncertainty of 1e11 degrees, which is now 9. The two components of island 56 of the galactic image are now flagged `FITERR` and have no uncertainties: 12 parameters are fitted to its 14 pixels, and its fit already ended elsewhere on another machine. The biases of the table of truth metrics moved by up to 0.015 of an uncertainty
- The last digits of a fit depend on the number of threads that the linear algebra library has, for an island of more than about a hundred pixels. It was so for an island of more than about two hundred. A worker of dask has one thread, where the process that starts it has several, so a fit on a worker is not the same in every digit as that fit without an executor. The fit of a blend that is close to degenerate makes more of the difference: a component of the test image now differs by 3e-4 of its uncertainty with the library that Python 3.10 gets. A source that is alone in its island differs in its last digits only, by about 1e-14 of its uncertainty
- A cluster of dask leaves the setting of one thread in the environment of the process that started it. The tests of dask put it back, so that the processes of later tests are not changed by it, and compare a fit on a worker with a fit that has one thread too
- In `fitting`, `covar_errors` calculates the uncertainties with `B`, and uses `C` only to make `B` when that is not given. `Bmatrix` makes `B` from a Cholesky factor of `C`, and from the eigenvalues as before when `C` has none: it is still a matrix with `B.dot(B') = inv(C)`, and no longer the same one. A matrix that has a factor gets no minimum for its eigenvalues, however small they are, which a correlation without a floor did get. The residual that `do_lmfit` gives is calculated from the model, and is the same. `_island_fit.noise_correlation` makes the correlation of the pixels of an island
- A source of a hundred pixels or more across is still not measured well by a blind search. The finder makes hundreds of components of it, 139 to 902 for a gaussian of 128 by 96 pixels, and the fit of those was not done after ten minutes. This is not changed

### December 28 2026

General
- Type hints for every module of the package except `source_finder.py`: `AeRes`, `BANE`, `MIMAS`, `angle_tools`, `catalogs`, `cluster`, `fits_tools`, `fitting`, `logging`, `models`, `msq2`, `regions`, `wcs_helpers` and the programs in `CLI`. mypy now requires annotations in these modules and checks the bodies of their functions. No result changes, and no public name: the imports that only the annotations need are under `TYPE_CHECKING`
- The type check found a few places where an error path did the wrong thing, which are fixed:
  - `ComponentSource.__lt__`, `__le__`, `__gt__` and `__ge__` return `False` where they returned `None`
  - `catalogs.write_table` raises `Cannot auto-determine format` for a file name whose format is not known, where it raised an `AttributeError`
  - `catalogs.writeDB` works without `meta`, where it raised a `TypeError`
  - `fits_tools.load_image_band` raises an `AegeanError` for a compressed file that cannot be expanded, where it raised a `TypeError`, and `SR6 --maskfile` returns 1 for such a file
  - `MarchingSquares.do_march` says that there are no pixels to march around, where its `TypeError` was about unpacking `None`
  - `SR6` and `MIMAS` return 0 at their end, where they returned `None`

Aegean
- `source_finder.py` has type hints, so every module of the package now requires them, and mypy checks all of it. Only the tests are left without
- The image and its maps are a dataclass, `ImageData`, in the new module `AegeanTools/_image_data.py`, which `load_image_data` makes. A `SourceFinder` held them as ten attributes that were `None` until an image was loaded, so every use of one could fail. It now holds one `image`
- The blind search and the priorized fit are functions of an `ImageData`, in the new module `AegeanTools/_finding.py`: `cut_islands`, `fit_blind` and `components_of_fit` for the first, and `prior_island`, `cut_to_fwhm`, `freeze_unseen`, `refit_island` and `fit_priorized` for the second, whose 300 lines were one method. The sources of a catalogue that are fitted together are a dataclass, `PriorIsland`. Both modules are private for now, like `_island_fit`
- `SourceFinder` keeps its public methods and their arguments, and calls these functions. `estimate_lmfit_parinfo`, `result_to_components` and `_fit_island` are still the steps of the fit, so a subclass that overrides one of these three still changes it. Its other private methods are gone, so overriding them changes nothing: `_refit_islands`, `_make_bkg_rms`, `_load_aux_image` and `_gen_flood_wrap`, which was not used. They are `refit_islands` of `_finding`, and `make_bkg_rms` and `load_aux_image` of `_image_data`. Which plane of a background or noise map goes with the plane of the image is `plane_of_map` of `_image_data`, and was `_plane_of_map` of `source_finder`. No result changes
- `img`, `bkgimg`, `rmsimg`, `dcurve`, `header`, `wcshelper`, `beam`, `dtype`, `region` and `cube_index` of a `SourceFinder` are now properties that read its `image`, and cannot be assigned. `tests/pinned/reference/public_api.txt` has 10 more lines for them, and none of its names has changed. `tqdm`, `maximum_filter` and `minimum_filter`, which are not names of this package, can no longer be imported from `source_finder`. The functions that can still be imported from it, such as `filter_image`, are no longer the ones that the finder calls, so replacing them there changes nothing
- A `SourceFinder` without an image raises an `AegeanError` that says so, where it raised an `AttributeError` or a `TypeError` about `None`. This includes `estimate_lmfit_parinfo`, which gave a guess without an image when no summit needed the beam. An image whose background cannot be calculated raises an `AegeanError` too, as does `save_background_files` after an image was loaded without its curvature, which raised an `IndexError`
- When loading an image fails, such as for a background map of another shape, the `SourceFinder` has no image and the next call loads it again. It kept the image with maps of zeros, and the next call used them
- A branch of the priorized fit that called `WCSHelper.get_pixbeam`, which does not exist, is gone. It could not be reached

### December 24 2026

BANE
- **`BANE` on an image of more than one plane now measures every plane and writes cubes.** It measured plane 0 and wrote 2d images. The background and the noise have the shape of the input, and each plane is measured on its own, with the same grid and box. `--slice` gives the images of one plane, as before, and an input of one plane gives images as before, whatever axes it has. `--compress` on a cube is refused with an error: give `--slice` with it
- In Python this is the new function `BANE.filter_cube`, which writes the two cubes and returns their names. `filter_image` is not changed, and measures the first plane when none is given. Both use the new `BANE.filter_plane`, which measures an image that is in memory
- One plane is in memory at a time. The cubes are written under other names and renamed when they are complete, so a run that fails or is stopped leaves no cube that is partly written
- Each plane of the cubes is identical to the maps that `filter_image` gives for that plane. The files that `--slice` writes are the same for an image of floats. For an image of scaled integers they differ by a part in a million, as they keep the scaling of the image and the cubes do not. A cube of 8 planes of 4096 by 4096 pixels takes 11.8 s and 903 MB with 12 cores, where the 8 runs of `--slice` take 18.7 s, and 835 MB each
- The cubes hold their values as 32 bit floats that are not scaled, so they have no `BSCALE`, `BZERO` or `BLANK`. The images of one plane are written as before
- `--slice` counts the planes over all the axes beyond the first two, in the order that they lie in the file. A slice of 0 or more is the number that it was wherever it worked. It now reaches the planes of an image whose third axis is a stokes axis of length 1 and whose channels are along the fourth, which was an error above plane 0, and those of an image with two long axes. `fits_tools.plane_shape` and `fits_tools.plane_index` are the new functions that say which plane is which
- **`--slice` has to be 0 or more, in `BANE` and in `aegean`.** A negative slice is refused as an error of the command line, where it counted back from the last plane. In Python, a negative `cube_index` still counts back, now from the last of all the planes: for an image of four axes it counted back along the third axis only, in the first plane of the fourth
- `--slice` is ignored for an image of two axes, in `BANE` and in `aegean`, as it was before: there is no plane to choose. An image of more than two axes has to have the plane that is asked for, even if it has only one

Aegean
- **`aegean --slice` reads the plane of the same number from a background or noise map that is a cube.** It read plane 0 of the map whatever the slice was, with no warning. A map of one plane is used as before. A map that has neither one plane nor as many as the image is now refused with an error, where its plane 0 was used
- `aegean --slice` counts the planes as BANE does. In Python, an image of more than two axes is read at its first plane when `cube_index` is not given, which stopped `SourceFinder.find_sources_in_image` and `fits_tools.load_image_band` with `IndexError: Illegal index None`

BANE_fft
- **Faster, by about 13 times with a step of 4 and a box of 49** (what flint uses to match BANE with a grid of 16 and a box of 196), and by about 2 times with the default options. The peak memory is about 2.6 times the image, instead of 4.4
- The boxes that the first round clips against are at least a quarter of their size apart. They used to be one step apart, so that with a small step they were nearly all of the same pixels, and took over 90% of the time
- Only the pixels that are smoothed are clipped, instead of all of them. The upsampling interpolates each row of its grid once
- **This changes the maps a little**, as other random numbers fill the clipped pixels: in the test image by about as much as another `--seed` does. Around sources that are nearly too large to be clipped they can change more. Without clipped pixels the maps are the same
- `bane_round` takes the downsampled image, and no longer has the argument `step_size_pix`. `local_seed` returns its maps at every `step` pixels, and not at every pixel

### December 23 2026

Aegean
- The islands of a blind search can be fitted by other processes. `SourceFinder.find_sources_in_image` has a new argument, `executor`, which takes a `concurrent.futures` executor, and the program has a new option, `--fitcores`, which makes a pool of that many processes. With 8 processes the fit of 3,600 islands takes a fifth of the time. A pool takes about 2 seconds to start, so it is of use for more than about 500 islands. Without the argument or the option nothing changes: the islands are fitted in one process, and no process is started that was not asked for. With an executor the sources are the same ones, and their measurements can differ in the last digits: the sky coordinates by up to 1e-7 of their value, and the fluxes by 1e-14
- On a worker of dask, give `find_sources_in_image` the executor of dask, `client.get_executor()`. A worker cannot start processes, so `--fitcores` fits in one process there, with a warning. The tests now run the fit on a cluster of dask, for which `distributed` is in the dev group. The package does not need it
- The help of `--blankout` no longer says that it only works with one core

### December 22 2026

General
- The test of the public names also covers the names of the package that a module imports, since other programs can import them from it. `tests/pinned/reference/public_api.txt` has 66 more lines for them, and no name has changed

Aegean
- **Priorized fitting no longer fits sources half a pixel from where they are.** The box in which a source is fitted was half a pixel off whenever its width was an odd number of pixels, which depends on the size of the source: it is for a source of the size of a beam of 5 or of 6 pixels, and is not for one of 5.3 or of 10 pixels. For such sources the positions of stages 2 and 3 were half a pixel too far along both axes, and the fluxes of stage 1, which keeps the positions, were too low: by 3.6% for a point source and a beam of 5 pixels. The box is now of whole pixels. The division that gave the half pixel dates from 2016, when Python 2 rounded it down. In the test image, whose pixels are 240 arcsec, most of the components of the three pinned priorized catalogues move by 120 to 200 arcsec or change their flux
- The fit of an island is now a chain of functions, in the new module `AegeanTools/_island_fit.py`: `make_island`, `initial_parameters`, `fit_pixels`, `to_components` and `to_island_source`, and `fit_island` for all of them in order. They take the island, which is a dataclass, and the WCS helper as arguments, and nothing from the `SourceFinder`. No result changes. `SourceFinder.estimate_lmfit_parinfo` and `SourceFinder.result_to_components` remain the steps of the blind fit: `fit_island` takes its initial guess and its conversion to sources as arguments, and the `SourceFinder` gives it these two methods, so a subclass that overrides them still changes the fit. The module is private for now, as its functions will change when the model gets a description of its own
- An island and how it is fitted are two dataclasses of `_island_fit`. `Island` is what the image and its maps hold of an island, and `FitOptions` is how the islands of a run are fitted: the clips, `max_summits`, `docov` and `doislandflux`. The steps of the fit take both, and the functions that take arrays take them by name, so that the type check sees an argument in the wrong place
- `to_components`, and so `SourceFinder.result_to_components`, no longer changes the model that it is given, in which the positions of the components became those in the image. A fit can now be converted more than once. `fitting.errors` has a new argument for this, `pixel`, which is the position of the source in the image when the model has it in other coordinates. Without it `errors` does what it did
- The names that could be imported from `source_finder` still can be, such as `IslandSource` and `do_lmfit`, which it no longer uses itself
- For an island that starts in the first column of an image, the pixels of its last column are now compared with the column after it when its local maxima and minima are looked for. No test image has such an island
- An island with a summit of blank pixels no longer stops the program with an `AttributeError`

### December 21 2026

General
- New tests of the results, in three layers. `tests/truth` compares what is measured in simulated images with what was put into them, `tests/invariants` checks what must hold whatever the method, including the public functions and the options of the programs, and `tests/pinned` compares the catalogues and maps of the test images with references
- **A change that moves the results has to update `tests/pinned/reference` in the same pull request**, with `pytest tests/pinned tests/invariants --update-pinned`, and say so here
- The tests run once a week as well, to see a new release of a dependency that changes the results
- ruff, mypy and pre-commit replace flake8, and CI now fails on what they find. ruff reformatted the code, sorted its imports and rewrote its `str.format()` calls as f-strings, with no change to the results or to the logs. `.git-blame-ignore-revs` lists those commits

Aegean
- Fix `--blankout`, which blanked whole rows of the image instead of the pixels of the islands, and crashed on images that are wider than they are tall
- **Priorized fitting of more than 20 islands no longer repeats island numbers.** The islands are fitted in groups of 20, and the second group was numbered from 1 instead of 20, the third from 2, and so on, so that two islands could have the same number. The first 20 islands keep their numbers and the others get new ones
- **`background` and `local_rms` of a component are now those of its own pixel**, and not of the pixel one row and one column further on. In the test images `local_rms` changes by up to 3%, with a median of 0.7%. No other column changes
- A component on a blank pixel, at the edge of an image, gets the `background` and `local_rms` of the nearest pixel that is not blank. It could be left without them before
- **FITS catalogues hold their floats in 64 bits**, as the other formats do. 32 bits rounded `ra` and `dec` by up to 0.05 arcsec in the test image. Catalogues with 32 bit floats are read as before

MIMAS
- No `SyntaxWarning: invalid escape sequence` on the first import with Python 3.12 or later

### December 17 2026

BANE_fft
- Ported the fixed FFT BANE from flint. The convolution runs in float64, so a loud region no longer drives the RMS to zero elsewhere
- Sources are clipped against local box statistics rather than a single global RMS, then refilled with seeded noise over two rounds
- Blank (NaN, and by default zero) pixels are weighted out of the smoothing, and nodes with nothing to measure keep their previous values
- A plane with no usable beam, or with nothing valid in it, gets blank maps
- New `--clip-sigma`, `--seed` and `--keep-zeros` options. `--estimator` is gone, along with `numba_polyfit` and the matplotlib dependency

### December 16 2026

General
- Add `uv.lock` with the versions of the dependencies, which is used for the tests, the documentation and the container. The `dev` extra and `doc/requirements.txt` are replaced by the dependency groups `dev` and `docs`
- All the programs now use the version of the package, in their logs and in the files that they write, instead of each having its own version and date. Annotation and region files used to say `Aegean version 1.1`, which was the version of `catalogs.py`

BANE
- Fix lines in the rms map along the edges of the stripes [#222](https://github.com/PaulHancock/Aegean/issues/222). **This changes the background and rms maps made with more than one stripe**: they are now the same as with `--stripes 1`, whatever the number of stripes
- Fix BANE hanging when there are more stripes than cores [#213](https://github.com/PaulHancock/Aegean/issues/213) [#227](https://github.com/PaulHancock/Aegean/issues/227), or when workers reach the barriers at different times
- BANE now stops with an error when a worker fails, instead of hanging [#223](https://github.com/PaulHancock/Aegean/issues/223)
- The sigma clipping is several times faster, with the same results. BANE now needs numba, which was already a required dependency
- BANE now uses threads instead of processes, with the same results. It is faster, uses less memory, and can no longer hang on a worker
- **The `--stripes` option has been removed**, and the `nslice` argument of `filter_image`, as the image is not divided into stripes anymore. Commands that use it will stop with an error
- Fix images that are stored as scaled integers (`BSCALE`/`BZERO`/`BLANK`), which caused a crash

Aegean
- Fix a crash with recent versions of numpy when the covariance matrix of a fit is singular [#231](https://github.com/PaulHancock/Aegean/issues/231)
- Fix the fitting of the position angle, which hardly moved from the angle of the beam. **This changes the angles, shapes and fluxes of extended sources and blended components**. Fits with many components can take longer
- Fix the uncertainties: **`err_a`, `err_b` and `err_pa` were much too small**, and in islands with more than one component the uncertainties of the first were used for all of them. `err_int_flux` now includes the correlations between the peak flux and the size
- When the uncertainties of a fit are unknown they are now all -1, and the source is flagged (`FITERR`)

### December 04 2026

General
- Packaging is now defined only in `pyproject.toml` and built with hatchling; `setup.py`, `setup.cfg` and `MANIFEST.in` have been removed
- The package version now comes from git tags (via hatch-vcs) instead of being set by hand in `AegeanTools/__init__.py`
- `AegeanTools.__date__` has been removed; where Aegean records its version (`PROGVER` in output tables, `ORIGIN` in FITS headers, the header of text catalogues) it now writes just the version, with no date

fix_beam
- `fix_beam.py` is now part of the package and installed as the `fix_beam` command (previously `fix_beam.py`)

### July 28 2025

General
- Supported (tested) versions of python are now 3.10-3.13, python 3.8 and 3.9 are no longer supported (but may work)
- Updated the minimum version of libraries required for AegeanTools this co-incides with the change in supported versions of python

### Dec 09 2024

General
- numba and mpi4py are now optional dependencies which, if installed, will make things faster
- use `pip install AegeanTools[fast]` to also install number or `pip install AegeanTools[faster]` for both numba and mpi4py

Aegean
- Fitting is now faster thanks to numba

BANE
- Background estimation is faster thanks to numba
- Resolve issue [#212](https://github.com/PaulHancock/Aegean/issues/212)
- Fix bug [#213](https://github.com/PaulHancock/Aegean/issues/213) by setting default values for cores/stripes

### Jan 24 2024

BANE
- Fix bugs #200/#203 which stopped BANE from working on some OSX installs

General
- fix_beam.py updated to respect the deprecation of "clobber" keyword (and thus work with more recent versions of astropy)
- refactored a lot of code to remove shims, confusing renaming of variables, and the passing of unused or not needed data.
- Migrated build to use `pyproject.toml` instead of `setup.py`
- Removed most files in `scripts/` as they are now created dynamically at install time.

### Dec 19 2023

General
- Added AegeanTools.logger module
- All AegeanTools modules and scripts now use this logger

### Nov 29 2022

Aegean
- Set default value of `--slice` to be 0
- Fix a bug (#193) where Aegean was unable to load background and noise files created by `BANE --compress`

### v2.3.0

General
-  dropped support for version of python prior to 3.8
-  Added new module `CLI` which contains the CLI interface for all scripts
-  Scripts are now wrappers around the CLI module
-  Rename `AegeanTools.fits_interp` to `AegeanTools.fits_tools`
-  Remove the `fits_image.FitsImage` class
-  Move functions from `AegeanTools.fits_image` into `AegeanTools.fits_tools`
-  Remove dependency on `pprocess` and remove it from this repo
-  Added a build script in `containers/` for making docker images of AegeanTools

BANE
-  Multiprocessing now uses 'fork' for linux machines and 'spawn' for all others

Aegean
-  Calculation and reporting of 'condon' errors has been removed
-  `aegean` will no longer use multiprocessing but instead rely on the underlying parallel processing provided by system linear algebra libraries
-  `--cores` is now passed to `BANE` but not used for Aegean

MIMAS
-  Dropped support for `--fitsimage`


### Nov 29 2021

BANE
-  Allow BANE to run on a single slice of an image cube using the `slice` option (see #86).

Aegean
-  When not providing background/noise images use BANE and pass the `slice` option accordingly.
-  Use the file specified by `--region` when finding islands.

### v2.2.5

General
-  Add new script `AeReg` which will perform regrouping/resizing of a catalogue
-  Add github wiki/README for `AeReg`

AeReg
-  New script!
-  Separate regroup/resize operations and add to module `AegeanTools.cluster`
-  Resize will update the size of catalogue components based on the current shape, psf, and either a ratio or a new psf
-  Resize *does not* update the position angle of the sources
-  Regroup will use DBSCAN to perform clustering and then relabel components in to new islands
-  Regrouping radius can be set via `--eps` in arcminutes

Aegean
-  Fix a bug which allowed components of one island to appear in nearby islands (see #158)
-  Update documentation and associated [website](http://aegeantools.rtfd.io/)
-  Change the regrouping algorithm to be crazy fast (compared to stupid slow)
  -  adds `scikit-learn>=0.24.2` as a dependency
  -  see `AeReg` above
  -  use `--regroup-eps` to set the radius, default is 4x the average source major axis size

BANE
-  Update sigma clipping to be better (see #159)
-  Update tests to account for the above

### v2.2.4

General
-  Add requirement `tqdm` for progress bars
-  drop explicit support for python 2.x (no longer tested in CI, probably still works)

Aegean
-  Add a progress bar to fitting and refitting islands
-  Remove deprecated options `--telescope` and `--lat`

### v2.2.3

Aegean
-  Fixed a bug that caused a crash if the input file was in galactic coordinates

AeRes
-  Fix a bug that caused a model to be subtracted before masking was applied.
-  Allow input catalogue to have non-standard column names. User can map column names using command line options. See `AeRes --help` for details.

### #2.2.2

Aegean
-  Fixed a bug that could cause a crash if the psf map had nan values
-  Fixed a bug that caused island contours to just be boxes.
-  Fixed an error in the calculation of condon errors.

MIMAS
-  added new functionality, `--mask2mim`, which will convert a fits file into a region file.
  -  new option `--threshold` will determine which pixels in the input image are in/out of the mask. Default is 1.

BANE
-  fix a bug that would cause a crash if BSCALE was present and not 1.0

AeRes
-  fix a bug that caused a crash when the option `--frac` was used.

### v2.2.1

Aegean
-  Source finding metadata (stored in some output files) includes invocation string
-  Fixed a bug in `get_sky_beam` that occurred when either the input or output contained nan
-  Fixed a bug where `seed_clip` was used instead of `flood_clip` in the calculation of islands for fitting
-  Fixed a bug that could occur in proirised fitting when users created UUID strings of variable length
-  Fixed an issue that caused incorrect psf to be computed if the psf and image maps have different size/wcs.

### v2.2.0

Aegean
-  Internal bkg/rms calculations have been replaced with calls to BANE
-  Handling of the image psf has been drastically improved, but at the expense of only supporting SIN images
  -  Images that are not in SIN projection are supported but should use an external psf map
-  `--telescope` and `--lat` options have been deprecated as they are no longer required

### v2.1.1

General
-  drop support for python <2.7

Aegean
-  Support for lmfit v 0.9.15 and above (affects priorized fitting only)
-  force `psf_pa` to be a float (ie 0.0) when BPA is not supplied
-  ensure that `err_*` columns are always reported as floats (ie errs are now -1.0)
-  report filename of interest when region files can't be found

BANE
-  `filter_image` will now return maps and saving to a file is optional

SR6
-  automatically determine a default reduction factor

### v2.1.0

General
-  Begin preparation for a major update (Aegean 3.0)
-  Include `pprocess.py` and update it to support python3
-  Update testing to include python 3.7 on ubuntu 16.04
-  Remove old an unused `Test` directory and files (saves space for installs)

Aegean
-  Allow multi-core processing in python3
-  Do curvature calculation on islands instead of entire image (small speed improvement)

### 2019-09-03

Aegean
-  Fix a bug that caused int/peak flux ratios to be not 1 in some cases
-  Island integrated fluxes are now computed in the same way as components

### 2018-09-13

BANE
-  version is now v1.8.0
-  Fixed a segfault that could occur on image of a particular size (usually 4k x 4k)

### 2018-08-08

SR6
-  interpolation is now the same as that performed by BANE and is always linear
-  peak memory use is reduced
-  deprecated option ``-i MODE`` which selected the interpolation method

### 2018-08-01

BANE
-  version is now v1.7.0
-  address a segfault problem that occurs on large images when `--onepass` is not used (#75)
-  making use of `--stripes` greater than 1 requires at least `--cores=2`
-  further reduce memory footprint:
  -  reduce the amount of interpolation stages that are required by 1 per stripe
  -  do background subtraction and masking in the sub-processes to avoid loading the entire image in the main process
-  deprecate options `--onepass`/`--twopass` and set a warning when used

MIMAS
-  fix a bug where `save_region` didn't work in python3

### 2018-07-19

Aegean
-  fix a bug that occured when `--find` and `--priorized` were used together (h/t Stefan D.)

### 2018-07-05

Aegean
-  remove h5py comments from the `--version` output
-  fix bug with lmfit version 0.9.11 (issue #70) (h/t James L.)

BANE
-  fix a bug that causes only the first stripe to be written to (repeatedly)
-  retire some TODO items related to code clarity
-  update to v1.6.5

### 2018-07-02

General
-  Drop requirement for h5py
-  Drop support for h5py since it doesn't work

AeRes
-  refactored functionality into `AegeanTools/AeRes.py`
-  help text is now printed `AeRes` is run without arguments
-  fix a bug that caused by comparing `map` to a `float` in python3 (h/t Tom F.)

### 2018-06-28

BANE
-  multiple changes that allow BANE to be run in memory constrained enviornments
-  force image segmentation to always be in horizontal stripes
-  add new option `--stripes` to control the number of stripes
-  allow `--stripes` and `--cores` to be different
-  make better use of shared memory to reduce memory footprint
-  update BANE to version 1.6.0

### v2.0.2

General
-  Convert licence from lGPL to AFL 3.0
-  Create a changelog

Aegean
-  migrate to argparse
-  reformat the `--help` text to what I think is more clear and orderly
-  add new command line option `--forcebkg` which forces a single background value to be used over the entire image
-  add new command line option `--columnprefix` which adds a prefix to each column of the out-put catalogues

BANE
-  die gracefully when killed
-  quit gracefully when NAXIS>4

###  v2.0.1

General
-  update README to include install instructions, citations, and code checking badges

Aegean
-  a new flag `flags.PRIORIZED` (=64) is set when a source is fit via priorized fitting

### v2.0

General
-  Support python 2.7 and 3.6 (test/build) <2.6 may still work but not tested
-  build/test using [TravisCI](travis-ci.org)
-  track test coverage with [Coveralls](coveralls.io)
-  monitor code quality with [Codacy](codacy.com)
-  publish to [PyPi](https://pypi.org/project/AegeanTools/)
-  publish to [Zenodo](zenodo.org)
-  description paper: [Hancock et al 2018, PASA, 35, 11H](http://adsabs.harvard.edu/abs/2018PASA...35...11H)
-  add new programs: BANE, SR6, MIMAS, and AeRes

Aegean
-  Use covariance matrix to account for correlated noise in fitting, and for determining parameter uncertainties
-  new fitting option `--priorize`, skips the source finding stage and goes directly to characterisation
-  deprecated `--measure` in place of `--priorize`
-  all the psf to vary across the image either in a simple Dec dependant manner, or via an external map `--psf`
-  allow negative sources to be fit using `--negative`
-  characterise islands via `--island`
-  restrict image search area using MIMAS regions
-  fit using multiple cores when available
-  enable support for reading a single image from a cube using `--slice`

### v1.9.7-0-g053427d (Feb 15 2016)

-  Aegean
  -  LMFIT version 0.9.x now works without causing a crash (recommend that you use lmfit v0.9.x)
  -  integrated flux for islands is now calculated in Jy instead of Jy/Beam/pix
  -  `--priorized` no longer does island fitting even when requested.
  -  `--out` no longer reports 2x sources when `--priorized` is set
  -  the psf (local beam) parameters are now reported by default for output sources.
    -  psf will be (0,0,0) if no beam can be determined (and integrated flux will be zero)
  -  if a region file is supplied but cannot be used Aegean will now complain

-  BANE
 -  `pprocess` has been replaced with `mutliprocessing` - runtime is faster.
    -  contact me if you used BANE on windows and it is just now breaking.
  -  pixels are now subjected to sigma clipping before background/rms are calculated.
    -  Three rounds of 3 sigma
    -  speed is greatly improved
    -  accuracy is imporoved
  -  running a moderately sized image, on a machine with N cores, will no longer cause a crash when you set `--cores=N-1`

-  MIMAS
  -  now option `--fitsimage` added.
    -  the output is a fits [[MOC|http://ivoa.net/documents/MOC/]] use Aladin to read it.
  -  new option `-g` will cause all coordinates to be interpreted as galactic l/b instead of ra/dec

-  AeRes
  -  NEW program. The aim of AeRes is to produce residual images for Aegean.
  -  AeRes will take an input catalog, and an input image, and produce a residual image, and an optional model image.
    -  Catalog can be any format that Aegean writes.
  -  testing is still underway - comments and feedback are welcome.

### v1.9.6-103-gb9b0e73 (Oct 02 2015)
-  Aegean
  -  Fixed a bug where the beam size was incorrectly calculated
  -  New option `--psf` allows the user to supply a fits file that describes the PSF as a function of sky position
    -  The psf file needs to have 5 dimensions: RA, DEC, BMAJ, BMIN, BPA
    -  The projection used in the psf file can be different from the input image file.
  -  `--autoload` updated to look for a file called `<imname>_psf.fits` and use that as the input to `--psf`

  -  `--priorized` fitting has been updated
    -  `--catpsf=CATPSF` allows the user to supply an image which describes the psf of the input catalog. This will allow Aegean to deconvolve the sources in the input catalog, and (re) convolve the sources with the image psf to get the correct source sizes.
    -  Sources that have no known psf are excluded from the fitting.
    -  When position/shape is not fit, the errors are copied from the input catalog. Note that these are copied, and not modified, even though some scaling may be appropriate.
    -  Regrouping of islands is now a lot faster than before. It is also more consistent.
    -  Priorized fitting uses the same fitting techniques as Aegeans blind source finding. This includes the use of an inverse covariance matrix.

-  BANE
  -  Grid/Box size is now 16/96 when beam size is unknown.
  -  Images with greater than 2 axes no longer cause BANE to crash
  -  Interpolation is now done within sub-processes so this step is faster than before.
  -  Priorized fitting uses the same fitting techniques as Aegeans blind source finding. This includes the use of an inverse covariance matrix.

### v1.9.5-56-g662ea65 (May 20 2015)
-  Aegean
  -  Fitting now uses an inverse covariance matrix to account for the correlated nature of radio images.
  -  Fitting errors have been updated to reflect the above change. They are similar to Condon'97 errors, but they should not be expected to be the same.
  -  Fitting now uses an analytical Jacobian function which gives an increase in the fitting speed.
  -  `--priorized` fitting is now done in parallel using `--cores` in the same way that regular fitting is done.
-  MIMAS
  -  New option `--mim2fits` will now output a correctly formatted Milti-Order Coverage map (MOC) according to [[IVOA recommendation|http://ivoa.net/documents/MOC/]]. These footprint files can be visualised by Aladin. Reading of these fits files has not **yet** been implemented in any of the Aegean tools.
-  BANE
  -  The peak memory usage has been reduced. Each process that is spawned by BANE will now only read about 1/nth of the total image. The process overhead is about 20Mb on my own machine, but your results may vary.

### v1.9.5-0-gd86d0e9 (May 14 2015)
-  Aegean
  -  Least Squares fitting is now done via module [[lmfit|http://lmfit.github.io/lmfit-py/]] which wraps ``scipy.optimize`` functions, which in turn rely on ``MINPACK`` code written in c/fortran. ``lmfit`` can be installed with ``pip`` and is faster than ``mpfit``.
  -  New option ``--priorized`` has been implemented. This should be used in place of ``--measure``. See [[Priorized Fitting|Priorized Fitting]] for details on how this option works.
  -  Catalogs of sources now include a ``uuid`` column that will make exact matching easier for ``--priorized`` fitting.
 -  Added new output formats:
   -  Fits binary tables with extension ``.fits``.
     -  HDF5 tables with extension ``.hdf5`` (requires module ``h5py``)
 -  New options ``--tformats`` prints a list of file formats that are avilable for writing. [H/T David Kaplan for this suggestion and the new formats].
 -  Updated kvis component annotations file to include an (isle,source) label as is done in the ds9 region files. [Thanks to Shane O'Sullivan for the suggestion and formatting]
-  AegeanTools
  -  A lot of code has been moved out of ``aegean.py`` and into modules within the ``AegeanTools`` directory. If you are used to importing Aegean to have access to some functionality, you should now be able to import the same functionality from a smaller module within ``AegeanTools``.
  -  I have put effort into keeping these modules as independent as possible so that they should be able to be easy to re-use.


###  v1.9rc1-156-g1b33813 (Mar 13 2015)

-  Aegean
  -  The reported errors now take into account the correlated nature of the data
    -  This is based on the description given in the last section of Condon'97
-  MIMAS
  -  Fixed a bug with the +/- p command line options (H/T Bradley)

###  v1.9rc1-132-g8c0e7af (Mar 2 2015)
-  Aegean
  -  Errors that are reported are now calculations based on Condon'97
    -  These errors assume that the model is a good description of the data
  -  Two additional parameters are reported in the output tables, which describe the goodness of fit
    -  `residual_mean` is the mean value of (model-data)/noise, and `residual_std` is the standard deviation of this same quantity.
    -  These measures may be adjusted to be more useful in the future. Feedback is welcome.
-  BANE
  -  If `--out` is not specified the output file names will now be based on the input filename. This is instead of the default out_{bkg,rms}.fits names that were previously used
  -  Added option `--noclobber` which will halt BANE if the intended output files already exist. The intention is to avoid having to reprocess files that already exist. Without this option BANE will just overwrite the old files.


### v1.9rc1-114-g337ef50 (Feb 17 2015)
-  Aegean
  -  sources that are not fit now have better major/minor properties so that int_flux/peak_flux is again 1:1
  -  forced measurements don't use elevation scaling but a warning will be given if it is requested
  -  island fluxes now include elevation scaling when `--telescope` or `--lat` are supplied
-  BANE
  -  Fixed a bug that would sometimes insert a dodgy pixel into background or rms images (ie rms<0), into the cantral regions of an image.
    -  I estimate that the number of such dodgy pixels is always less than the number of cores that you use to process the data.


### v1.9rc1-110-g3627a8a (Feb 6 2015)

-  Aegean
  -  The beam area used to calculate integrated fluxes can now be scaled by `cos(dec-lat)` where `lat` is the latitude of the observing telescope.
  -  This is only required for some projections (like ZEA) but not others (like SIN), so be smart when using this option
  -  use `--lat <float>` to set the latitude of the telescope
  -  use `--telescope <name>` to let Aegean lookup the latitude from a list of known telescopes
    -  Aegean currently knows about MWA|ATCA|VLA|LOFAR

### v1.9rc1-104-gbfe836c (Feb 4 2015)

-  SR6 - NEW!
  -  Shrink Ray-6 is a command line wrapper for the new `AegeanTools.fits_interp` module
  -  `SR6.py <inputfile> -f 10 -o <outputfile>` will decimated a file by sampling every 10th pixel
  -  `SR6.py <inputfile> -x -o <outputfile>` will expand a file to full resolution using information stored in the fits header
  -  `-m <filename>` will use the given file as a model to mask the output. Pixels which are masked in the model file will be masked in the output file. WCS is ignored, but pixel dimensions must be identical.
  -  `-i [linear|nearest|cubic]` controls the interpolation method used. *linear* is default (and recommended), whilst *cubic* is unstable and time consuming.
  -  `fits_interp` handles the compression/expansion of fits files using decimation and interpolation
    -  when combined with BANE and Aegean `fits_interp` allows for a great reduction in the size of the background and noise images.

-  BANE
  -  added option `--compress` which will cause BANE to write background an noise images that are low resolution. The lower resolution does not destroy information as the previous 'full-resolution' maps are just interpolated versions of these lower resolution images.
    -  `--compress`-ed images are smaller by a factor of about grid^2
    -  `--compress`-ed images have correct WCS and can thus be used by any program that you would normally use
    -  `--compress`-ed images have key words added to the fits header so that they can be expanded to 'full-resolution' images correctly
 -  added option `--nomask` that will stop BANE from masking the output image to match the input image


-  Aegean
  -  `fits_image` has been modified to automatically detect files that have been created with `--compress` and will expand/interpolate them before loading.

### v1.9rc1-84-g63325f4 (Feb 2 2015)

-  Aegean
  -  fixed a bug that was stopping negative sources from being found
  -  fixed a bug that caused a crash when a fit failed

### v1.9rc1-80-gf3cc16f (Jan 21 2015)

-  Aegean
  -  Errors on all parameters have now been more correctly calculated. In most cases the errors will decrease. Error calculation is now inline with what the extensive doc string of `mpfit.py` suggests.
  -  added new command line option `--autoload`
    -  `--autoload` will look for background (_bkg.fits), noise (_rms.fits), and region (.mim) files that have the same base name as the input image. If found these files will be loaded, if not, Aegean proceeds as if you had not specified them.
    -  `--autoload` is handy, but can be dangerous as it will not complain about missing files

### v1.9rc1-78-gc4461b1 (Jan 19 2015)

-  Aegean
  -  The shape of the synthesised beam, in pixels, is now correctly calculated and no longer has a spurious scaling with declination (elevation).
  -  As a result of the above, the ratio `int_flux/peak_flux` no longer has a declination dependent offset from 1.
  -  The ratio of `int_flux/peak_flux` has an average which is about 1.05 for MWA images. This ratio is expected to be 1.00, but the cause of the bias has not yet been identified.

### v1.9rc1-70-gbcd531d (Jan 16 2015)

-  Aegean
  -  Sources near the edge of the image (the edge of the valid WCS area of the image) are no longer cuasing crazy problems.

### v1.9rc1-68-g1ad3d25 (Jan 14 2015)

-  Aegean
  -  `find_sources_in_image` now accepts mask=region as either a filename or an instance of `AegeanTools.regions.Region`

### v1.9rc1-66-g2fdde1a (Jan 13 2015)

-  Aegean
  -  VOTables, databases, and .reg files now contain metadata
    -  Currently this is just the Aegean version
