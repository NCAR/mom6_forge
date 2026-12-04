"""YAML recipe schema for Grid, Topo, and VGrid.

Provides schema-discovery functions (what parameters each type accepts) and
``*_from_yaml`` converters (build the object from a dict). CrocoDash recipe.py
imports these so the schema is owned by mom6_forge alongside the objects.

Supported sources / types
-------------------------
Grid sources (``source`` key): ``box`` calls ``Grid.__init__``; the others call
the matching class method:
  box, from_center, from_projection, from_supergrid_file,
  subgrid_from_supergrid, from_esmf_mesh_file

Topo sources (``source`` key, calls the matching ``set_<source>`` method):
  flat, from_dataset, depth_via_topog_file, spoon, bowl

VGrid types (``type`` key, calls the matching class method):
  uniform, hyperbolic, from_vgrid_file
"""

import inspect
from pathlib import Path
from typing import Any

from mom6_forge.grid import Grid
from mom6_forge.topo import Topo
from mom6_forge.vgrid import VGrid

# Grid constructors exposed in the YAML schema. "box" is Grid.__init__ (a
# lon/lat rectangle); the rest are Grid class methods of the same name.
GRID_YAML_SOURCES = (
    "box",
    "from_center",
    "from_projection",
    "from_supergrid_file",
    "subgrid_from_supergrid",
    "from_esmf_mesh_file",
)

# Topo set_* methods exposed in the YAML schema; order is significant for docs.
TOPO_YAML_SOURCES = ("flat", "from_dataset", "depth_via_topog_file", "spoon", "bowl")

# VGrid class methods exposed in the YAML schema.
VGRID_YAML_TYPES = ("uniform", "hyperbolic", "from_vgrid_file")

# Deprecated class methods still accepted by the converter (not listed by
# discovery); they warn and take their old keyword names.
_VGRID_DEPRECATED = ("from_file",)

# Bookkeeping parameters that make no sense in a recipe.
_HIDDEN_PARAMS = {"self", "cls", "name", "skip_version_control"}

REQUIRED = "REQUIRED"


def _json_safe(value):
    """Defaults as plain JSON values (Path -> str), so discovery output serializes."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


def _sig_params(obj) -> dict[str, Any]:
    """Return {param: default_or_REQUIRED} from a callable's signature.

    ``*args``/``**kwargs`` are omitted because they cannot be enumerated from
    the signature alone.
    """
    result = {}
    for pname, p in inspect.signature(obj).parameters.items():
        if pname in _HIDDEN_PARAMS or p.kind in (
            inspect.Parameter.VAR_KEYWORD,
            inspect.Parameter.VAR_POSITIONAL,
        ):
            continue
        result[pname] = (
            _json_safe(p.default)
            if p.default is not inspect.Parameter.empty
            else REQUIRED
        )
    return result


def _grid_constructor(source):
    return Grid if source == "box" else getattr(Grid, source)


def grid_sources() -> dict[str, dict[str, Any]]:
    """Return ``{source_name: {param: default_or_REQUIRED}}`` for each Grid source.

    ``name`` is excluded because the caller sets it.
    """
    return {
        name: _sig_params(
            _grid_constructor(name).__init__
            if name == "box"
            else _grid_constructor(name)
        )
        for name in GRID_YAML_SOURCES
    }


def topo_sources() -> dict[str, dict[str, Any]]:
    """Return ``{source_name: {param: default_or_REQUIRED}}`` for each Topo source."""
    return {
        name: _sig_params(getattr(Topo, f"set_{name}"))
        for name in TOPO_YAML_SOURCES
        if hasattr(Topo, f"set_{name}")
    }


def vgrid_types() -> dict[str, dict[str, Any]]:
    """Return ``{type_name: {param: default_or_REQUIRED}}`` for each VGrid type.

    The ``name`` parameter is excluded because it is set by the caller from
    the case name.
    """
    return {
        name: _sig_params(getattr(VGrid, name))
        for name in VGRID_YAML_TYPES
        if hasattr(VGrid, name)
    }


# ── from_yaml converters ──────────────────────────────────────────────────────


def grid_from_yaml(cfg: dict, name: str = None) -> Grid:
    """Build a :class:`Grid` from a YAML config dict.

    *cfg* must contain a ``source`` key naming one of :data:`GRID_YAML_SOURCES`:
    ``box`` passes the other keys to ``Grid.__init__``, any other source to the
    ``Grid`` class method of that name. ``name`` in *cfg* is overridden by the
    *name* argument when provided.

    Parameters
    ----------
    cfg : dict
        ``grid:`` section of the YAML recipe.
    name : str, optional
        Case name; used as the grid name when not set in *cfg*.
    """
    kw = dict(cfg)
    source = kw.pop("source", None)
    if source not in GRID_YAML_SOURCES:
        raise ValueError(
            f"grid.source must be one of {list(GRID_YAML_SOURCES)}, got {source!r}"
        )
    if name:
        kw["name"] = name
    return _grid_constructor(source)(**kw)


def topo_from_yaml(cfg: dict, grid: Grid) -> Topo:
    """Build and populate a :class:`Topo` from a YAML config dict.

    *cfg* must contain ``min_depth`` and a ``source`` key naming one of
    :data:`TOPO_YAML_SOURCES` (i.e. the ``set_<source>`` method to call). All
    other keys are forwarded to that method.

    Parameters
    ----------
    cfg : dict
        ``topo:`` section of the YAML recipe.
    grid : Grid
        The Grid the bathymetry is for.
    """
    kw = dict(cfg)
    source = kw.pop("source", None)
    if source not in TOPO_YAML_SOURCES:
        raise ValueError(
            f"topo.source must be one of {list(TOPO_YAML_SOURCES)}, got {source!r}"
        )
    if "min_depth" not in kw:
        raise ValueError("topo.min_depth is required")
    min_depth = kw.pop("min_depth")
    topo = Topo(grid, min_depth=min_depth, git=False)
    getattr(topo, f"set_{source}")(**kw)
    return topo


def vgrid_from_yaml(cfg: dict, name: str = None) -> VGrid:
    """Build a :class:`VGrid` from a YAML config dict.

    *cfg* must contain a ``type`` key naming one of :data:`VGRID_YAML_TYPES`.
    All other keys are forwarded to the matching class method.

    Parameters
    ----------
    cfg : dict
        ``vgrid:`` section of the YAML recipe.
    name : str, optional
        Case name; used as the VGrid name when not set in *cfg*.
    """
    kw = dict(cfg)
    vtype = kw.pop("type", None)
    if vtype not in VGRID_YAML_TYPES + _VGRID_DEPRECATED:
        raise ValueError(
            f"vgrid.type must be one of {list(VGRID_YAML_TYPES)}, got {vtype!r}"
        )
    if name:
        kw.setdefault("name", name)
    return getattr(VGrid, vtype)(**kw)
