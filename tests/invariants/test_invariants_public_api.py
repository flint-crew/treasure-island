"""
What other programs use of this package: the functions and classes of its
modules, and the options of its programs.

These are compared with ``tests/pinned/reference``, so that a name or an option
is not removed, renamed or added without it being seen. If the change is meant,
update the references with ``--update-pinned`` and add it to the changelog.

Every module of the package is covered, whether it is in the documentation or
not, apart from those whose names start with an underscore. The names of the
package that a module imports are covered too, as they can be imported from it.
Those of other packages are not.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import enum
import importlib
import inspect
import os
import pkgutil
import sys
from importlib.metadata import entry_points

import configargparse
import pytest

import AegeanTools
import pinning
import simulate
from AegeanTools import flags
from AegeanTools import source_finder as sf

pytestmark = pytest.mark.invariant


def parameters(function, skip=0):
    """
    The names of the parameters, with = after those that have a default. Their
    defaults and annotations are left out, as how those are written depends on
    the versions of python and numpy.
    """
    # numba keeps the python function of a compiled one
    function = getattr(function, "py_func", function)
    try:
        signature = inspect.signature(function)
    except (ValueError, TypeError):
        # not written in python
        return "(?)"
    found = []
    for p in list(signature.parameters.values())[skip:]:
        stars = {p.VAR_POSITIONAL: "*", p.VAR_KEYWORD: "**"}.get(p.kind, "")
        only = " [keyword]" if p.kind == p.KEYWORD_ONLY else ""
        found.append(f"{stars}{p.name}{'=' if p.default is not p.empty else ''}{only}")
    return "(" + ", ".join(found) + ")"


def class_members(full, cls):
    """A line for a class, and for each public name that it defines"""
    bases = ", ".join(b.__name__ for b in cls.__bases__ if b is not object)
    line = f"{full} [class{': ' + bases if bases else ''}]"
    if issubclass(cls, enum.Enum):
        # python makes these, differently from one version to the next
        return [line] + [f"{full}.{name} [member]" for name in cls.__members__]
    # only when the package says how it is made: what python and other packages
    # take can change with their versions
    if any(
        k.__module__.startswith("AegeanTools")
        and ("__init__" in vars(k) or "__new__" in vars(k))
        for k in cls.__mro__
    ):
        line += " " + parameters(cls)
    lines = [line]
    for attribute, member in vars(cls).items():
        if attribute.startswith("_"):
            continue
        if isinstance(member, (classmethod, staticmethod)):
            kind = type(member).__name__
            skip = 1 if kind == "classmethod" else 0
            lines.append(
                f"{full}.{attribute} [{kind}] {parameters(member.__func__, skip)}"
            )
        elif isinstance(member, property):
            lines.append(f"{full}.{attribute} [property]")
        elif inspect.isfunction(member):
            lines.append(f"{full}.{attribute} {parameters(member, skip=1)}")
        else:
            lines.append(f"{full}.{attribute} [attribute]")
    return lines


def members(module):
    """
    A line for every public name that a module defines, and for every name of
    another module of the package that can be imported from it: a program that
    imports IslandSource from source_finder stops when that is no longer there
    """
    lines = []
    for name, value in vars(module).items():
        if name.startswith("_") or inspect.ismodule(value):
            continue
        full = f"{module.__name__}.{name}"
        owner = getattr(getattr(value, "py_func", value), "__module__", None)
        defined_here = owner == module.__name__
        if inspect.isclass(value) or callable(value):
            if defined_here and inspect.isclass(value):
                lines += class_members(full, value)
            elif defined_here:
                lines.append(f"{full} {parameters(value)}")
            elif owner is not None and owner.split(".")[0] == "AegeanTools":
                lines.append(f"{full} [from {owner}]")
        elif isinstance(value, bool) or not isinstance(
            value, (int, float, str, tuple, list, dict)
        ):
            continue
        elif module.__name__ == "AegeanTools.flags":
            # the values are written to the catalogues
            lines.append(f"{full} = {value}")
        else:
            lines.append(f"{full} [constant]")
    return sorted(lines)


def test_python_names(update_pinned):
    """The public names of every module of the package"""
    modules = [
        info.name
        for info in pkgutil.walk_packages(AegeanTools.__path__, "AegeanTools.")
        if not any(part.startswith("_") for part in info.name.split("."))
    ]
    for needed in [
        "AegeanTools.source_finder",
        "AegeanTools.BANE_fft",
        "AegeanTools.CLI.aegean",
    ]:
        if needed not in modules:
            raise AssertionError(f"{needed} was not found, only {modules}")
    lines = []
    for name in sorted(modules):
        lines += members(importlib.import_module(name))
    pinning.check_lines(lines, "public_api", update_pinned)


class Parser(Exception):
    """Carries the parser of a program out of its main function"""


def options(function, monkeypatch):
    """
    A line for every argument and option that a program takes: its names, how
    many values it takes, their type and what they can be. The defaults are not
    here, as some depend on the machine: the pinned catalogues are made with them
    """

    def capture(self, *args, **kwargs):
        raise Parser(self)

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", capture)
    monkeypatch.setattr(configargparse.ArgumentParser, "parse_args", capture)
    monkeypatch.setattr(sys, "argv", ["program"])
    with pytest.raises(Parser) as caught:
        function()
    lines = []
    for action in caught.value.args[0]._actions:
        details = [
            {
                0: "flag",
                None: "1 value",
                "?": "optional value",
                "*": "any number of values",
                "+": "one or more values",
            }.get(action.nargs, f"{action.nargs} values")
        ]
        if getattr(action.type, "__name__", None):
            details.append(action.type.__name__)
        if action.choices:
            details.append(
                "one of " + "|".join(str(choice) for choice in action.choices)
            )
        names = ", ".join(action.option_strings) or f"<{action.dest}>"
        lines.append(f"{names} [{', '.join(details)}]")
    return sorted(lines)


def test_program_options(update_pinned, monkeypatch):
    """The options of the programs that the package installs"""
    programs = {
        script.name: script
        for script in entry_points(group="console_scripts")
        if script.value.startswith("AegeanTools")
    }
    if len(programs) < 8:
        raise AssertionError(f"only found the programs {sorted(programs)}")
    lines = []
    for name in sorted(programs, key=str.lower):
        lines += [
            f"{name} {line}" for line in options(programs[name].load(), monkeypatch)
        ]
    pinning.check_lines(lines, "program_options", update_pinned)


class Recording(concurrent.futures.ThreadPoolExecutor):
    """Counts what it is given to do"""

    batches = 0

    def submit(self, *args, **kwargs):
        self.batches += 1
        return super().submit(*args, **kwargs)


def test_methods_of_the_source_finder_are_steps_of_the_fit(monkeypatch):
    """
    estimate_lmfit_parinfo and result_to_components are public methods, and a
    subclass that overrides them changes the fit: the names and the arguments
    of the methods are not all that other programs can depend on
    """
    calls = collections.Counter()

    class Counting(sf.SourceFinder):
        def estimate_lmfit_parinfo(self, *args, **kwargs):
            calls["estimate_lmfit_parinfo"] += 1
            return super().estimate_lmfit_parinfo(*args, **kwargs)

        def result_to_components(self, *args, **kwargs):
            calls["result_to_components"] += 1
            return super().result_to_components(*args, **kwargs)

    class NoGuess(sf.SourceFinder):
        def estimate_lmfit_parinfo(self, *args, **kwargs):
            return None

    class Flagging(sf.SourceFinder):
        def result_to_components(self, *args, **kwargs):
            sources = super().result_to_components(*args, **kwargs)
            for source in sources:
                source.flags |= flags.WCSERR
            return sources

    sim = simulate.simulate(noise="model", n=2, seed=7)
    options = dict(rms=1.0, bkg=0.0, progress=False)
    try:
        found = Counting().find_sources_in_image(sim.filename, cores=1, **options)
        if len(found) != 4:
            raise AssertionError(f"{len(found)} sources were found")
        if calls != {"estimate_lmfit_parinfo": 4, "result_to_components": 4}:
            raise AssertionError(f"the blind fit of 4 islands called {dict(calls)}")

        calls.clear()
        Counting().priorized_fit_islands(sim.filename, catalogue=found, **options)
        if calls != {"result_to_components": 4}:
            raise AssertionError(f"the priorized fit of 4 islands called {dict(calls)}")

        # They are used with an executor too, which cannot be given them: the
        # islands are then fitted here
        calls.clear()
        with Recording() as executor:
            found = Counting().find_sources_in_image(
                sim.filename, cores=1, executor=executor, **options
            )
        if len(found) != 4 or executor.batches != 0:
            raise AssertionError(
                f"{len(found)} sources, of {executor.batches} batches of the executor"
            )
        if calls != {"estimate_lmfit_parinfo": 4, "result_to_components": 4}:
            raise AssertionError(f"with an executor the blind fit called {dict(calls)}")
        # and the executor fits the islands of a source finder that has its own
        with Recording() as executor:
            found = sf.SourceFinder().find_sources_in_image(
                sim.filename, cores=1, executor=executor, **options
            )
        if len(found) != 4 or executor.batches != 1:
            raise AssertionError(
                f"{len(found)} sources, of {executor.batches} batches of the executor"
            )

        sources = NoGuess().find_sources_in_image(sim.filename, cores=1, **options)
        if len(sources) != 0:
            raise AssertionError(f"{len(sources)} sources without an initial guess")

        # A method that is put in the place of one, on a finder or on the
        # class, is a step of the fit as that of a subclass is
        def counting(*args, **kwargs):
            calls["replacement"] += 1
            return estimate(*args, **kwargs)

        finder = sf.SourceFinder()
        estimate = finder.estimate_lmfit_parinfo
        finder.estimate_lmfit_parinfo = counting
        calls.clear()
        with Recording() as executor:
            found = finder.find_sources_in_image(
                sim.filename, cores=1, executor=executor, **options
            )
        if len(found) != 4 or executor.batches != 0 or calls != {"replacement": 4}:
            raise AssertionError(
                f"a method on the finder: {len(found)} sources, {dict(calls)}, "
                f"{executor.batches} batches of the executor"
            )

        def method(self, *args, **kwargs):
            calls["replacement"] += 1
            return original(self, *args, **kwargs)

        original = sf.SourceFinder.estimate_lmfit_parinfo
        calls.clear()
        with monkeypatch.context() as patch:
            patch.setattr(sf.SourceFinder, "estimate_lmfit_parinfo", method)
            found = sf.SourceFinder().find_sources_in_image(
                sim.filename, cores=1, **options
            )
        if len(found) != 4 or calls != {"replacement": 4}:
            raise AssertionError(
                f"a method on the class: {len(found)} sources, {dict(calls)}"
            )
        # and with the method of SourceFinder back, the guess is its own again
        calls.clear()
        found = sf.SourceFinder().find_sources_in_image(
            sim.filename, cores=1, **options
        )
        if len(found) != 4 or calls:
            raise AssertionError(f"without a replacement: {dict(calls)}")

        sources = Flagging().find_sources_in_image(sim.filename, cores=1, **options)
        if len(sources) != 4 or not all(s.flags & flags.WCSERR for s in sources):
            raise AssertionError("the sources are not those of the method")
    finally:
        os.remove(sim.filename)
