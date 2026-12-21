"""
What other programs use of this package: the functions and classes of its
modules, and the options of its programs.

These are compared with ``tests/pinned/reference``, so that a name or an option
is not removed, renamed or added without it being seen. If the change is meant,
update the references with ``--update-pinned`` and add it to the changelog.

Every module of the package is covered, whether it is in the documentation or
not, apart from those whose names start with an underscore.
"""

from __future__ import annotations

import argparse
import enum
import importlib
import inspect
import pkgutil
import sys
from importlib.metadata import entry_points

import configargparse
import pytest

import AegeanTools
import pinning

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
    """A line for every public name that a module defines"""
    lines = []
    for name, value in vars(module).items():
        if name.startswith("_") or inspect.ismodule(value):
            continue
        full = f"{module.__name__}.{name}"
        defined_here = (
            getattr(getattr(value, "py_func", value), "__module__", None)
            == module.__name__
        )
        if inspect.isclass(value):
            if defined_here:
                lines += class_members(full, value)
        elif callable(value):
            if defined_here:
                lines.append(f"{full} {parameters(value)}")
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
