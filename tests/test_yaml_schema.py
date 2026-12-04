import json

import numpy as np
import pytest
import xarray as xr

from mom6_forge.yaml_schema import (
    GRID_YAML_SOURCES,
    REQUIRED,
    TOPO_YAML_SOURCES,
    VGRID_YAML_TYPES,
    grid_from_yaml,
    grid_sources,
    topo_from_yaml,
    topo_sources,
    vgrid_from_yaml,
    vgrid_types,
)

GRID_CFG = {
    "source": "box",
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


def test_grid_from_yaml_supergrid_file(grid, tmp_path):
    path = tmp_path / "hgrid.nc"
    grid.write_supergrid_file(path)
    g = grid_from_yaml({"source": "from_supergrid_file", "file_path": str(path)}, "g")
    assert (g.nx, g.ny, g.name) == (4, 3, "g")


def test_grid_from_yaml_center():
    g = grid_from_yaml(
        {
            "source": "from_center",
            "center_lat": 40.0,
            "center_lon": -60.0,
            "width_m": 200e3,
            "height_m": 100e3,
            "resolution_m": 20e3,
        }
    )
    assert (g.nx, g.ny) == (10, 5)


@pytest.mark.parametrize("cfg", [{"lenx": 4.0}, {"source": "bogus"}])
def test_grid_from_yaml_bad_source(cfg):
    with pytest.raises(ValueError, match="grid.source"):
        grid_from_yaml(cfg)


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
    grids, topo, vgrid = grid_sources(), topo_sources(), vgrid_types()
    assert tuple(grids) == GRID_YAML_SOURCES
    assert grids["box"]["lenx"] == REQUIRED
    assert grids["subgrid_from_supergrid"]["llc"] == REQUIRED
    assert all("name" not in p for p in grids.values())
    assert tuple(topo) == TOPO_YAML_SOURCES
    assert tuple(vgrid) == VGRID_YAML_TYPES
    assert topo["flat"] == {"D": REQUIRED}
    assert "skip_version_control" not in topo["depth_via_topog_file"]
    assert all("name" not in p for p in vgrid.values())
    assert vgrid["from_vgrid_file"]["variable_type"] == "layer_thickness"
    json.dumps([grids, topo, vgrid])  # every default must serialize
