# Grid Concepts

## *Avoiding singularity points*

To avoid singularity points within the ocean grid:
  * The grid poles (which may be different than the true poles) must be left out of the grid,
    by making sure that the extent of the grid in the y-direction do not cover the poles, 
    e.g., by setting `ystart` to -80.0 degrees
    and `leny` to 160.0 degrees.
  * Alternatively, one or two singularities (typically, in the northern hemisphere) may be 
    displaced into land masses if `displace_pole` or `tripolar_n` options are to be used.
    The other singularity (typically, in the southern hemisphere) would still need to be
    left out the geographic extent of the grid.

If a singularity (a pole) is present within the ocean grid, a land component (active or data) must be added
to the pose of hiding the singularity points of spherical ocean grids within the CESM framework.

## *Supergrid*

In addition to the grid metrics and attributes listed in {doc}`grid_reference`, the `Grid` class incorporates an
underlying {term}`supergrid` instance associated the grid instance, which is again
accessible via the (`.`) operator:

```python
grid.supergrid
```

Any user changes to coordinates, e.g., increasing the equatorial resolution,
must be applied to the supergrid using the `update_supergrid` method. This is
because the supergrid is the underlying refined grid that is used to determine the
the four staggered grids (T,U,V,Q) that forms the actual computational grid.
Users can modify the supergrid by providing a new x and y coordinate arrays, e.g.,
as follows:

```python
grid.update_supergrid(xdat, ydat)
```

where `xdat` and `ydat` are user-defined 2-dimensional numpy arrays containing
the new x and y coordinates of the supergrid. Running the `update_supergrid`
method of a `Grid` instance automatically updates all other grid metrics (see
{doc}`grid_reference`).
