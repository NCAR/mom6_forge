# Grids

Lookup lists for `Grid` and `VGrid`: arguments, constructors and attributes.

## *Grid Arguments*

The full list of
`Grid` arguments and their descriptions may be printed by running
`Grid?` statement on a notebook cell:

```
Grid?

...

Parameters
----------
nx : int
    Number of grid points in x direction
ny : int
    Number of grid points in y direction
lenx : float
    grid length in x direction, e.g., 360.0 (degrees)
leny : float
    grid length in y direction, e.g., 160.0 (degrees)
srefine : int, optional
    refinement factor for the supergrid. 2 by default
xstart : float, optional
    starting x coordinate. 0.0 by default.
ystart : float, optional
    starting y coordinate. -0.5*leny by default.
cyclic_x : bool, optional
    flag to make the grid cyclic in x direction. False by default.
tripolar_n : bool, optional
    flag to make the grid tripolar. False by default.
displace_pole : bool, optional
    flag to make the grid displaced polar. False by default.
```

Note that tripolar and displaced pole grids cannot yet be created from scratch,
but existing tripolar and displaced pole grids can be modified via mom6_forge.

## *Alternative Grid Constructors*

Beyond the uniform-degree grid shown above, `Grid` provides several alternative
constructors for domains that aren't naturally expressed as `nx`/`ny`/`lenx`/`leny`:

* `Grid.from_center(center_lat, center_lon, width_m, height_m, resolution_m, angle_deg=0.0)`
  — builds a rectangular grid centred at a geographic point using an azimuthal
  equidistant projection, optionally rotated `angle_deg` degrees clockwise from
  north. Useful for aligning a regional domain with a coastline or estuary.
* `Grid.from_projection(crs, x_min, x_max, y_min, y_max, resolution_m)`
  — builds a uniform grid in a given `pyproj` CRS (e.g. a polar stereographic or
  Lambert conformal projection) and reprojects it to geographic coordinates,
  remaining accurate at high latitudes.
* `Grid.from_supergrid_file(file_path)` — loads a grid from an existing MOM6 supergrid file.
* `Grid.from_esmf_mesh_file(file_path)` — loads a grid from an existing ESMF mesh file.

Example:

```python
grid = Grid.from_center(
    center_lat=44.9,
    center_lon=-63.5,
    width_m=400_000,
    height_m=250_000,
    resolution_m=5_000,
    angle_deg=30.0,
)
```

These constructors are also available interactively through the `GridCreator`
widget — see {doc}`widgets`.

## *Grid Metrics and Attributes*

When a `Grid` instance gets created, several grid metrics and attributes
on all staggerings are automatically computed and populated. These metrics and attributes
are accessible via the accessor operator (`.`). For example, to access "the array
of t-grid longitutes" of `grid`:

```python
grid.tlon
```

The full list of grid metrics and attributes:

* `tlon`: array of t-grid longitudes
* `tlat`: array of t-grid latitudes
* `ulon`: array of u-grid longitudes
* `ulat`: array of u-grid latitudes
* `vlon`: array of v-grid longitudes
* `vlat`: array of v-grid latitudes
* `qlon`: array of corner longitudes
* `qlat`: array of corner latitudes
* `dxt`: x-distance between U points, centered at t
* `dyt`: y-distance between V points, centered at t
* `dxCv`: x-distance between q points, centered at v
* `dyCu`: y-distance between q points, centered at u
* `dxCu`: x-distance between y points, centered at u
* `dyCv`: y-distance between t points, centered at v
* `angle`: angle T-grid makes with latitude line
* `tarea`: T-cell area

## *VGrid Attributes*

* `vgrid.dz`: array of layer thicknesses (meters)
* `vgrid.nk`: number of vertical levels
* `vgrid.depth`: total water column depth (meters)
* `vgrid.zl`: array of layer-center depths (meters)
* `vgrid.zi`: array of layer-interface depths (meters), size `nk + 1`
