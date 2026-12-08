"""PSuM Python interop.

Three things live here:

- ``pypsum.Engine`` and friends: the layer a user writes against, pure Python.
- ``pypsum.capi``: the runtime's C interface as it is, one Python call per C port. It is what
the layer above is built on; When the C header changes, ``pypsum/capi.py`` should change the
same way, and ``test/pypsum/check_capi.py`` holds the two against each other through the compiler.
- ``pypsum.MasFile`` (from ``pypsum.mas_file_py``): serialization interop. 
- Built with ``pypsum/build.sh``, the one build entry.
"""

import importlib
import os
import re
import sys

_current_dir = os.path.dirname(os.path.abspath(__file__))
_bin_dir = os.path.join(_current_dir, "bin")      # where the extension module is built

if _bin_dir not in sys.path:
    sys.path.insert(0, _bin_dir)

# extension module -> how to build it
_builds = {
    "mas_file_py": "pypsum/build.sh",
}
# the names of the layer a user writes against, and the module of pypsum each is in
_layer = {"Engine": "engine", "Grid": "grid", "Field": "field", "Species": "species", "ParticleVector": "particle_vector", "Conductor": "conductor", "Dielectric": "dielectric", "Body": "body", "Material": "material", "MaterialCollected": "material_collected",
          "Scalar": "scalar", "Poisson": "poisson", "PsumError": "errors", "ParticleExport": "particle_export",
          "BC": "enums", "Geometry": "enums", "Boundary": "enums", "Kind": "enums", "BKind": "enums", "Solver": "enums",
          "Mapping": "enums", "MaterialKind": "enums", "Population": "enums", "Diffuse": "enums", "DepositKind": "enums",
          "EDGES": "enums",      # the faces of a grid by name, what a Poisson's edges are given by
          "outline": "stl_outline",   # STL surfaces drawn on Axes of matplotlib's: where they meet a plane
          "maxwellian": "random", "inside": "random", "on_surface": "random", "BOLTZMANN": "random"}   # random draws for a run

_loaded = {}


def _module(module_name):
    """An extension module of pypsum/bin, loaded on the first use; the message says how to build it."""
    if module_name not in _loaded:
        try:
            _loaded[module_name] = importlib.import_module(module_name)
        except ImportError as e:
            raise ImportError(
                f"Cannot load the C++ extension module '{module_name}'. "
                f"Please build it first ({_builds[module_name]}), so that the .so file exists in the {_bin_dir} directory. "
                f"Error: {e}"
            ) from e
    return _loaded[module_name]


_OFF = ("0", "n", "no", "off")


def _switch(name, _asking=()):
    """A 0/1 switch of the tree, read the way make reads it: the environment counts as a
    definition; then config.mk and config.mk.local, in that order, where `=` and `:=` set the
    switch and `?=` sets it only when it is not defined yet; `$(OTHER)` has OTHER's value. So
    the switch is the same for make, for pypsum/build.sh and for import. Away from a tree -- a
    pypsum installed from it -- it is 1."""
    value = os.environ.get(name)
    for config in ("config.mk", "config.mk.local"):
        try:
            with open(os.path.join(_current_dir, "..", config), encoding="utf-8") as lines:
                for line in lines:
                    found = re.match(r"\s*%s\s*(:{1,2}|\?)?=\s*([^\s#]+)" % re.escape(name), line)
                    if found and not (found.group(1) == "?" and value is not None):
                        value = found.group(2)
        except OSError:
            pass                                   # no such file: nothing it says
    if value is None:
        return True
    referred = re.fullmatch(r"\$\((\w+)\)", value)
    if not referred:
        return value not in _OFF
    if referred.group(1) in _asking + (name,):
        raise ValueError(f"the switch {name} refers to itself: {value!r}")
    return _switch(referred.group(1), _asking + (name,))


def _runtime_python():
    """Whether pypsum carries its part built on the runtime: pypsum.capi and the classes over
    it. The USE_RUNTIME_PYTHON switch says; off, their names are not given."""
    return _switch("USE_RUNTIME_PYTHON")


def _of_layer(name):
    """A class of the layer a user writes against, from the module it is in."""
    return getattr(importlib.import_module("." + _layer[name], __package__), name)   # __import__ would give the package back


def __getattr__(name):
    if name in _builds:
        return _module(name)
    if name == "capi" or name in _layer:
        if not _runtime_python():
            raise ImportError("pypsum here carries no part built on the runtime: USE_RUNTIME_PYTHON is 0 in config.mk "
                              "(config.mk.local or the environment may set it to 1)")
        return importlib.import_module(".capi", __package__) if name == "capi" else _of_layer(name)
    if name == "MasFile":
        return getattr(_module("mas_file_py"), "MasFile")
    raise AttributeError(f"module 'pypsum' has no attribute {name!r}")


__all__ = ["MasFile", "PsumError", "capi"] + list(_layer)


def __dir__():
    """Every name the package gives, the ones fetched on the first use included: what dir() lists,
    what completion and a tool that reads the package by reflection go by."""
    return sorted(set(globals()) | set(__all__))
