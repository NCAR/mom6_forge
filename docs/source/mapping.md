# Regridding & Mapping

`mom6_forge.mapping` is the regridding machinery behind bathymetry ingestion
(`Topo.set_from_dataset` and friends — see {doc}`bathymetry_workflow`) and
coupler mapping-file generation. Most users won't call it directly for
bathymetry, but it's the direct entry point for generating mapping files
outside that workflow — most notably river-runoff-to-ocean mapping.

## ESMF Meshes

Most functions here operate on ESMF mesh files (see {term}`ESMF mesh`), the
format expected by the NUOPC coupler and by `xESMF`/`ESMPy`.
`grid_from_esmf_mesh` converts one back into a 2D lon/lat/mask grid dataset
for use with `xESMF`.

## Runoff Mapping

`gen_rof_maps` builds the mapping file(s) MOM6 needs to route river runoff
from a runoff (ROF) mesh onto the ocean grid:

```python
from mom6_forge.mapping import gen_rof_maps

gen_rof_maps(
    rof_mesh_path="rof_ESMF_mesh.nc",
    ocn_mesh_path="ocean_ESMF_mesh.nc",
    output_dir="maps/",
    mapping_file_prefix="rx1_to_my_ocean",
    rmax=300.0,  # smoothing radius, km
    fold=600.0,  # smoothing decay length, km
)
```

It always produces a nearest-neighbor map (`rx1_to_my_ocean_nn.nc`), which
routes each runoff cell straight into its nearest ocean cell — the problem
with this alone is that it dumps an entire river's freshwater into a single
coastal cell, which is rarely physical.

Passing `rmax`/`fold` additionally produces a **smoothed** nearest-neighbor
map (`rx1_to_my_ocean_r300_f600_nnsm.nc`) that spreads each injection across nearby
ocean cells instead of a single point:

* `rmax` (km) is the cutoff radius — only ocean cells within this distance of
  the injection point receive any of it.
* `fold` (km) is the decay length of the smoothing kernel,
  `weight = exp(-distance / fold)` — a smaller `fold` concentrates the
  injection near the coast, a larger one spreads it further before decaying.

Leave both `None` to skip smoothing and get only the nearest-neighbor map.
Rather than guessing values, `get_suggested_smoothing_params(ocn_mesh_path)`
derives a reasonable `rmax`/`fold` pair from the ocean mesh's own average
resolution (`rmax ≈ 5x` the average cell size, `fold = 2x rmax`), and
`gen_rof_maps` itself warns if a much larger `rmax` is passed than that,
since it can blow up compute time and memory.

## Generating a Mapping File

For any other component-to-component mapping, `generate_ESMF_map_via_xesmf`
builds a reusable weights file:

```python
from mom6_forge.mapping import generate_ESMF_map_via_xesmf

generate_ESMF_map_via_xesmf(
    src_mesh_path="src_ESMF_mesh.nc",
    dst_mesh_path="ocean_ESMF_mesh.nc",
    mapping_file="src_to_ocean_bilinear.nc",
    method="bilinear",  # or 'conservative', 'nearest_s2d', 'nearest_d2s'
)
```

`generate_ESMF_map_via_esmpy` does the same via `ESMPy` directly (nearest
neighbour only), and runs under `mpirun` for large meshes.

## Regridding: `build_weights` and `apply_weights`

Every regrid in mom6_forge goes through `mom6_forge.regridding`. A regrid is a
sparse matrix of weights, built once and applied to any number of fields:

```python
from mom6_forge.regridding import build_weights, apply_weights

weights = build_weights(source_ds, model_grid_ds, method="bilinear")
temperature = apply_weights(weights, source_ds["thetao"])  # time and depth kept
```

`source_ds` and `model_grid_ds` need `lon` and `lat`: 1-D on two dimensions (a
lon-lat grid), 2-D (a curvilinear grid), or 1-D on one dimension (a list of
points, e.g. an open boundary). A `mask` variable (1 = use, 0 = skip) on either
side is honoured; masked destination points come out as NaN.

`backend` chooses who computes the weights:

| Backend | Use | Methods | Needs |
|---|---|---|---|
| `native` | source with 1-D `lon` and `lat` (GLORYS, GEBCO, TPXO, chlorophyll) | `bilinear`, `nearest_s2d`, `cressman` | nothing beyond numpy/scipy |
| `xesmf` | any source, including curvilinear ones and lists of points | every xESMF method | xesmf, esmpy |
| `esmpy` | ESMF mesh files, with their element masks | `nearest_s2d`, `nearest_d2s` | esmpy (mpi4py under `mpirun`) |
| `offline` | regrids too large for one process | anything `ESMF_RegridWeightGen` does | ESMF in a batch job |

The default, `auto`, uses `native` when it can (it builds weights in milliseconds
and closely matches xESMF's bilinear), `esmpy` for mesh
files, and `xesmf` otherwise. `native` works in longitude-latitude space, where
xESMF works on the sphere; on a 1/12-degree source the two differ by less than
1e-3 of the field's own variation. With a source mask, `native` follows ESMF's
rule (a destination point is unmapped if any corner of its source cell is
masked); a handful of points next to a mask can still fall on different sides of
it, because ESMF's cell edges are great circles.

### Weights files

With `weights_file=...`, `build_weights` loads the file when it was made for the
same source grid, destination grid, method and masks; otherwise it builds the
weights and writes them there. A file that cannot be read is rebuilt. The file
uses xESMF's layout (`S`, `row`, `col`), so xESMF and ESMF read it too.

### Regridding in a batch job

`backend="offline"` writes the source and destination grids next to
`weights_file`, prints an `ESMF_RegridWeightGen` command (also saved as
`<weights_file stem>_esmf_command.sh`), and stops with `WeightsPending`. Run
the command in a PBS or Slurm job, then call `build_weights` again with the
same `weights_file` to load the result:

```python
from mom6_forge.regridding import WeightsPending

try:
    weights = build_weights(src, dst, backend="offline", weights_file="w.nc")
except WeightsPending as pending:
    print(pending)  # the command to run; call again once the job has finished
```

`Topo.set_depth_from_xesmf(backend="offline", weights_file=...)` does the same
for bathymetry.

## Regridding a Dataset

`regrid_dataset_via_xesmf` regrids a dataset onto a destination grid through
`build_weights` (bilinear by default; `backend` picks the backend as above),
reusing a weights file given as `weights_path` when it matches.

## Cressman Interpolation

A plain bilinear regrid smears the coastline when the source is much
finer-resolution than the model grid, letting land elevations bleed into
nearby ocean depths. `regrid_dataset_via_cressman` avoids this: for each
destination ocean cell, source ocean points within radius
`L = smooth_scl * sqrt(cell_area)` are averaged with weight

```{math}
w = \left(\frac{L^2 - r^2}{L^2 + r^2}\right)^c
```

(`r` = great-circle distance, `c` = `cressman_exp`), mirroring tx2_3's
`interp_smooth.f90`. Only ocean points contribute, so coastal depths aren't
land-contaminated; cells with no coverage within `L` fall back to
`mom6_forge.utils.iterative_fill`.

This is exposed on `Topo` via `direct_cressman_interp()`, one of the two
depth methods `Topo.set_from_dataset` can pick automatically (see
{doc}`bathymetry_workflow`). For a full walkthrough, see
`8_cressman_interpolation.ipynb`.

## Subsampling Statistics

When the source is much finer than the grid, `regrid_with_subsampling` and
`Topo.compute_stats`/`set_depth_from_stats` compute per-cell statistics (mean
depth, ocean fraction, etc.) over sub-sampled points instead of relying on a
single interpolated value — the "stats-based" path in
{doc}`bathymetry_workflow`.
