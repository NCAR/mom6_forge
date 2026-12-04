import json

import numpy as np
import pytest
import xarray as xr

from mom6_forge.yaml_schema import (
    REQUIRED,
    TOPO_YAML_SOURCES,
    VGRID_YAML_TYPES,
    grid_from_yaml,
    topo_from_yaml,
    topo_sources,
    vgrid_from_yaml,
    vgrid_types,
)

GRID_CFG = {
    "lenx": 4.0,
    "leny": 3.0,
    "resolution": 1.0,
    "xstart": -60.0,
    "ystart": 30.0,
}


@pytest.fixture
def grid():
    return grid_from_yaml(GRID_CFG, name="yaml_test")


def test_grid_from_yaml(grid):
    assert (grid.nx, grid.ny) == (4, 3)
    assert grid.name == "yaml_test"


def test_topo_from_yaml_flat(grid):
    topo = topo_from_yaml({"source": "flat", "min_depth": 10.0, "D": 500.0}, grid)
    np.testing.assert_allclose(topo.depth.values, 500.0)


def test_topo_from_yaml_topog_file(grid, tmp_path):
    src = topo_from_yaml({"source": "flat", "min_depth": 10.0, "D": 250.0}, grid)
    path = tmp_path / "topog.nc"
    xr.Dataset({"depth": src.depth}).to_netcdf(path)
    topo = topo_from_yaml(
        {"source": "depth_via_topog_file", "min_depth": 10.0, "file_path": str(path)},
        grid,
    )
    np.testing.assert_allclose(topo.depth.values, 250.0)


@pytest.mark.parametrize(
    "cfg, match",
    [
        ({"source": "bogus", "min_depth": 1.0}, "topo.source"),
        ({"min_depth": 1.0}, "topo.source"),
        ({"source": "flat", "D": 1.0}, "min_depth"),
    ],
)
def test_topo_from_yaml_errors(grid, cfg, match):
    with pytest.raises(ValueError, match=match):
        topo_from_yaml(cfg, grid)


def test_vgrid_from_yaml_uniform_and_hyperbolic():
    v = vgrid_from_yaml({"type": "uniform", "nk": 5, "depth": 100.0}, name="v")
    assert v.nk == 5 and np.isclose(v.dz.sum(), 100.0)
    v = vgrid_from_yaml({"type": "hyperbolic", "nk": 10, "depth": 1000.0, "ratio": 10})
    assert v.nk == 10 and v.dz[-1] > v.dz[0]


def test_vgrid_from_yaml_from_vgrid_file(tmp_path):
    path = tmp_path / "vgrid.nc"
    xr.Dataset({"dz": ("z", np.full(4, 25.0))}).to_netcdf(path)
    v = vgrid_from_yaml({"type": "from_vgrid_file", "file_path": str(path)})
    np.testing.assert_allclose(v.dz, 25.0)
    with pytest.warns(DeprecationWarning):
        v = vgrid_from_yaml({"type": "from_file", "filename": str(path)})
    np.testing.assert_allclose(v.dz, 25.0)


def test_vgrid_from_yaml_unknown_type():
    with pytest.raises(ValueError, match="vgrid.type"):
        vgrid_from_yaml({"type": "bogus"})


def test_discovery_keys_and_json():
    topo, vgrid = topo_sources(), vgrid_types()
    assert tuple(topo) == TOPO_YAML_SOURCES
    assert tuple(vgrid) == VGRID_YAML_TYPES
    assert topo["flat"] == {"D": REQUIRED}
    assert "skip_version_control" not in topo["depth_via_topog_file"]
    assert all("name" not in p for p in vgrid.values())
    assert vgrid["from_vgrid_file"]["variable_type"] == "layer_thickness"
    json.dumps([topo, vgrid])  # every default must serialize
