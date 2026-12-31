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

To generate runoff and other coupler mapping files, see {doc}`mapping_files`.

## Regridding a Dataset

`regrid_dataset_via_xesmf` regrids a dataset onto a destination grid via
`xESMF` (bilinear by default), reusing a precomputed weights file via
`weights_path`/`reuse_weights=True` if given.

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
{doc}`notebooks/8_cressman_interpolation`.

## Subsampling Statistics

When the source is much finer than the grid, `regrid_with_subsampling` and
`Topo.compute_stats`/`set_depth_from_stats` compute per-cell statistics (mean
depth, ocean fraction, etc.) over sub-sampled points instead of relying on a
single interpolated value — the "stats-based" path in
{doc}`bathymetry_workflow`.
