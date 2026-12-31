# Output Files

These are the files `mom6_forge` writes for CESM and MOM6 to read at runtime, and
the method that writes each one.

## *Supergrid File*

The `write_supergrid_file` method of a `Grid` instance writes out the MOM6 supergrid file
in netcdf format. The `GRID_FILE` parameter in `MOM_input` file can then be set to
the path of the supergrid file written by the `Grid` instance.

```python
grid.write_supergrid_file("my_ocean_hgrid.nc")
```

The supergrid file is the only input file that is written by the `Grid` class. All other
input files require either topography (depth) or mask information. Hence, they are to be
written by the `Topo` class.

## *Topography (Bathymetry) File*

The `write_topo_file` method of the `Topo` class writes out the MOM6 bathymetry file in netcdf format.
`TOPO_FILE` parameter in `MOM_input` file can then be set to the path of the topography file
written by the `Topo` instance.

```python
topo.write_topo_file("my_ocean_topog.nc")
```

## *CICE grid file*

If the model is to be run with the CICE component, the `write_cice_grid_file` method of the 
`Topo` class writes out the CICE grid file in netcdf format. The relevant CICE namelist
parameters can then be updated to read in the CICE grid file written by the `Topo` instance.

```python
topo.write_cice_grid_file("my_cice_grid.nc")
```

## *ESMF Mesh file*

In addition to the MOM6 supergrid file, MOM6 topography file and CICE grid file, an
ESMF mesh file is required when running CESM. The ESMF mesh file is used
by the NUOPC coupler to acquire grid and mask information. The `write_esmf_mesh_file` method
of the `Topo` class writes out the ESMF mesh file in netcdf format.

```python
topo.write_esmf_mesh_file("my_esmf_mesh.nc")
```

## *WW3 (WaveWatch III) Input Files*

If the configuration includes a WaveWatch III wave component, the
`write_ww3_input` method of the `Topo` class writes the text-based WW3 grid
input files (`ww3_grid.inp`, and the `<grid_alias>_x.inp`, `<grid_alias>_y.inp`,
`<grid_alias>_mapsta.inp`, `<grid_alias>_bottom.inp` files) that WW3's
`mod_def` creator reads before runtime.

```python
topo.write_ww3_input("ww3_input/", grid_alias="my_grid")
```

By default the ocean cells on all four edges of a regional (non-cyclic) grid
are written as WW3 active boundary points (status 2 in
`<grid_alias>_mapsta.inp`); a cyclic-x grid gets none, so a global grid does
not declare boundary points it has no data for. These are
the points `ww3_bounc` can feed spectral boundary data (`nest.ww3`) into;
without such data WW3 leaves them at zero energy, which still absorbs
outgoing waves. To restrict the boundary to the edges you generate spectra
for, or to write a plain land/sea mask (`ww3_grid` then excludes the
perimeter sea cells), pass `boundary_edges`:

```python
topo.write_ww3_input("ww3_input/", grid_alias="my_grid",
                     boundary_edges=["south", "west"])   # or [] for none
```

Edges are named by grid index (`south` is `j=0`, `north` is `j=ny-1`, `west`
is `i=0`, `east` is `i=nx-1`), so on a rotated or projected grid they need
not match compass directions. East/west cannot be listed on a grid that is
reentrant in x, and tripolar grids are not supported.

## *SCRIP Grid File*

Modern CESM configurations use ESMF mesh files rather than SCRIP files for
most purposes, but a SCRIP file is still needed to generate custom
ocean-runoff mapping files (see {doc}`mapping_files`). The `write_scrip_grid_file` method
writes it out:

```python
topo.write_scrip_grid_file("my_ocean_scrip.nc")
```
