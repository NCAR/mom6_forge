# mom6_forge

`mom6_forge` (formerly `mom6_bathy`) is a Python tool for generating MOM6 horizontal grids, vertical grids, bathymetry files, mapping, and other input files for use within the context of idealized and regional modeling.

**Documentation:** https://ncar.github.io/mom6_forge/

## Installation

### Git Clone

```bash
git clone https://github.com/NCAR/mom6_forge.git
cd mom6_forge
conda env create -f environment.yml
conda activate mom6_forge
```

### Conda Forge

```bash
conda install -c conda-forge mom6_forge
```

### PyPI (pip)

`mom6_forge` depends on [ESMPy](https://earthsystemmodeling.org/esmpy/), which must be installed before `mom6_forge` because it is not available on PyPI. Install it via conda first, then install `mom6_forge` with pip:

```bash
conda install esmpy
pip install mom6_forge
```

On Derecho, create the environment with `conda env create -f environment.yml` (see [Git Clone](#git-clone)). If you install with pip instead, use `pip install mom6_forge[ncar]` to get the matplotlib and ipympl versions that NCAR's JupyterHub needs.

## Quick Start

See the tutorial notebooks in [`notebooks/`](notebooks/) for guided examples:

1. [Spherical Grid](notebooks/1_spherical_grid.ipynb) — Create a basic spherical grid
2. [Equatorial Refinement](notebooks/2_equatorial_res.ipynb) — Add enhanced equatorial resolution
3. [Custom Bathymetry](notebooks/3_custom_bathy.ipynb) — Generate bathymetry from topography data
4. [Ingest Land Mask](notebooks/4_ingest_landmask.ipynb) — Apply an external land mask
5. [Modify Existing](notebooks/5_modify_existing.ipynb) — Modify an existing grid/bathymetry
6. [Coarsen Existing](notebooks/6_coarsen_existing.ipynb) — Create a coarser version of an existing MOM6 grid
7. [Demo Editors](notebooks/7_demo_editors.ipynb) — Interactive bathymetry editing tools
8. [Cressman Interpolation](notebooks/8_cressman_interpolation.ipynb) — Deep dive into the Cressman distance-weighted interpolation used for bathymetry

## Requirements

- Python >=3.11.10, <3.15
- See [`environment.yml`](environment.yml) for the full dependency list
