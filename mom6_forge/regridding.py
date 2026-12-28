"""Regridding weights: every regrid in mom6_forge goes through this module.

A regrid is a sparse matrix ``W`` (one row per destination point) applied to each field:
``out = W @ field``. ``build_weights`` makes ``W`` with one of four backends, and
``apply_weights`` applies it with scipy, so applying never needs ESMF.

Backends
--------
``"native"``
    mom6_forge's own numpy code for the common, simple case: ``bilinear`` or
    ``nearest_s2d`` from a source with 1-D ``lon`` and ``lat`` and no mask, found along
    each axis separately. For ``bilinear``, every destination point must lie inside the
    source, unless the source goes round the globe: then, as in ESMF, it is extended to
    the poles with the mean of its first and last latitude rows. Also ``cressman``.
``"xesmf"``
    xESMF in this process: any source (curvilinear, points, masked), every xESMF method.
``"esmpy"``
    ESMF through esmpy, from ESMF mesh files, with their element masks. Runs under
    ``mpirun`` as well.
``"offline"``
    Writes the input files and an ``ESMF_RegridWeightGen`` command to run in a batch
    job (PBS, Slurm). The next call with the same ``weights_file`` loads the result.
``"auto"`` (the default) picks ``native`` when it can, ``esmpy`` for mesh files, and
``xesmf`` otherwise.

Weights files use xESMF's layout (``S``, ``row``, ``col``, 1-based, on ``n_s``), which
xESMF, ESMF and CESM read. With ``weights_file``, ``build_weights`` loads the file if it
exists, and otherwise builds the weights and writes them there.

xESMF and esmpy are imported only here, and only when their backend runs.
"""

from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import xarray as xr
from scipy import sparse

BACKENDS = ("auto", "native", "xesmf", "esmpy", "offline")
METHODS = (
    "bilinear",
    "conservative",
    "conservative_normed",
    "patch",
    "nearest_s2d",
    "nearest_d2s",
    "cressman",
)
ESMPY_METHODS = ("nearest_s2d", "nearest_d2s")
_ESMF_CLI_METHOD = {
    "bilinear": "bilinear",
    "conservative": "conserve",
    "conservative_normed": "conserve",
    "patch": "patch",
    "nearest_s2d": "neareststod",
    "nearest_d2s": "nearestdtos",
}


class WeightsPending(RuntimeError):
    """The ``offline`` backend is waiting for ``ESMF_RegridWeightGen`` to write the
    weights file. Run the printed command, then call again."""


@dataclass
class Weights:
    """Regridding weights from ``build_weights``: apply them with ``apply_weights``.

    ``matrix`` has shape (destination points, source points), both flattened in C order
    of ``shape_out`` and ``shape_in``. Destination rows with no weights are unmapped:
    NaN after ``apply_weights`` if ``unmapped_to_nan``, else 0.
    """

    matrix: sparse.csr_matrix
    dims_in: tuple
    shape_in: tuple
    dims_out: tuple
    shape_out: tuple
    method: str
    backend: str
    unmapped_to_nan: bool = False
    coords_out: dict = field(default_factory=dict)
    extra: xr.Dataset | None = None  # method-specific fields kept in the weights file

    @property
    def unmapped(self) -> np.ndarray:
        """True for destination points that get no source value, in ``shape_out``."""
        return (np.diff(self.matrix.indptr) == 0).reshape(self.shape_out)

    def to_netcdf(self, path):
        """Write the weights in xESMF/ESMF layout."""
        coo = self.matrix.tocoo()
        ds = xr.Dataset(
            {
                "S": ("n_s", coo.data),
                "col": ("n_s", (coo.col + 1).astype(np.int32)),
                "row": ("n_s", (coo.row + 1).astype(np.int32)),
            }
        )
        if self.extra is not None:
            ds = self.extra.drop_vars(["S", "col", "row"], errors="ignore").merge(ds)
        ds.attrs.update(
            mom6_forge_method=self.method,
            mom6_forge_backend=self.backend,
            n_in=int(np.prod(self.shape_in)),
            n_out=int(np.prod(self.shape_out)),
        )
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        ds.to_netcdf(path)
        return Path(path)


# ----------------------------------------------------------------------------------
# Public functions
# ----------------------------------------------------------------------------------


def build_weights(
    src,
    dst,
    method="bilinear",
    backend="auto",
    weights_file=None,
    periodic=None,
    unmapped_to_nan=False,
    ignore_degenerate=False,
    method_options=None,
    verbose=True,
):
    """Regridding weights from ``src`` to ``dst``.

    Parameters
    ----------
    src, dst : xr.Dataset, or str/Path of an ESMF mesh file
        Datasets carry ``lon`` and ``lat`` (or CF longitude/latitude) coordinates: 1-D
        on two dimensions (a rectilinear grid), 2-D (a curvilinear grid), or 1-D on one
        dimension (a list of points). An optional ``mask`` variable (1 = use, 0 = skip)
        is honoured by every backend. Mesh files go to ``esmpy`` or ``offline``.
    method : str
        ``bilinear``, ``conservative``, ``conservative_normed``, ``patch``,
        ``nearest_s2d``, ``nearest_d2s``, or ``cressman`` (``native`` only; see
        ``method_options``).
    backend : str
        ``auto``, ``native``, ``xesmf``, ``esmpy`` or ``offline`` (see the module
        docstring).
    weights_file : str, Path or xr.Dataset, optional
        Load the weights from here if the file exists, otherwise build them and write
        them here. Required for ``esmpy`` and ``offline``. A Dataset of weights (``S``,
        ``row``, ``col``) is used as is.
    periodic : bool, optional
        Whether the source wraps around in longitude. ``None`` detects it from the
        source's longitudes (a rectilinear source that covers 360 degrees once).
    unmapped_to_nan : bool
        Destination points the source does not cover become NaN instead of 0. Always
        on when ``dst`` has a ``mask``, as in xESMF.
    ignore_degenerate : bool
        Skip degenerate (collapsed) source cells instead of failing (ESMF backends).
    method_options : dict, optional
        For ``cressman``: ``smooth_scl`` and ``cressman_exp`` (see
        ``mapping.compute_cressman_weights``).
    verbose : bool
        Print what was built or loaded.

    Returns
    -------
    Weights
    """
    if backend not in BACKENDS:
        raise ValueError(f"backend={backend!r}: choose one of {BACKENDS}.")
    if method not in METHODS:
        raise ValueError(f"method={method!r}: choose one of {METHODS}.")
    src_grid, dst_grid = _describe_grid(src, "src"), _describe_grid(dst, "dst")
    if (src_grid.kind == "mesh") != (dst_grid.kind == "mesh"):
        raise ValueError(
            "Give src and dst both as ESMF mesh files or both as xarray Datasets, not one of each."
        )
    unmapped_to_nan = unmapped_to_nan or dst_grid.mask is not None
    backend = _choose_backend(backend, method, src_grid, dst_grid, periodic)

    file_exists = isinstance(weights_file, xr.Dataset) or (
        weights_file is not None and Path(weights_file).exists()
    )
    if file_exists:
        matrix, extra, built_by = _read_weights_file(
            weights_file, method, src_grid.shape, dst_grid.shape
        )
        built_by = built_by or backend
        if not isinstance(weights_file, xr.Dataset):
            _print_if(verbose, f"Regridding weights: using {weights_file} ({method}).")
    else:
        matrix, extra = _build_matrix(
            src,
            dst,
            src_grid,
            dst_grid,
            method,
            backend,
            weights_file,
            periodic,
            ignore_degenerate,
            method_options or {},
            verbose,
        )
        built_by = backend

    weights = Weights(
        matrix=_drop_nan_weights_and_masked_rows(
            matrix, src_grid.shape, dst_grid.shape, dst_grid.mask
        ),
        dims_in=src_grid.dims,
        shape_in=src_grid.shape,
        dims_out=dst_grid.dims,
        shape_out=dst_grid.shape,
        method=method,
        backend=built_by,
        unmapped_to_nan=unmapped_to_nan,
        coords_out=dst_grid.coords,
        extra=extra,
    )
    if not file_exists and weights_file is not None and backend != "esmpy":
        weights.to_netcdf(weights_file)
        _print_if(verbose, f"Regridding weights: written to {weights_file}.")
    return weights


def apply_weights(weights, data, keep_attrs=True):
    """Regrid ``data`` (DataArray or Dataset) with ``weights`` from ``build_weights``.

    Every variable with the source's horizontal dimensions is regridded; other dimensions
    (time, depth) are kept, and a Dataset's other variables are dropped. Dask arrays stay
    lazy. The destination's ``lon`` and ``lat`` are attached as coordinates.
    """
    if not isinstance(weights, Weights):
        raise TypeError(
            f"weights must come from build_weights, not {type(weights).__name__}. An "
            "xesmf.Regridder is used by calling it: regridder(data)."
        )
    if isinstance(data, xr.Dataset):
        names = [v for v in data.data_vars if set(weights.dims_in) <= set(data[v].dims)]
        if not names:
            raise ValueError(
                f"No variable in the dataset has the source dimensions {weights.dims_in}. "
                f"Its variables have {dict(data.sizes)}."
            )
        return xr.Dataset(
            {v: apply_weights(weights, data[v], keep_attrs) for v in names},
            attrs=data.attrs if keep_attrs else {},
        )

    sizes = tuple(data.sizes.get(dim) for dim in weights.dims_in)
    if sizes != weights.shape_in:
        raise ValueError(
            f"{data.name or 'data'} has dimensions {dict(data.sizes)}; these weights were "
            f"built for a source of shape {weights.shape_in} on {weights.dims_in}."
        )

    tmp = tuple(f"__regrid_out_{i}" for i in range(len(weights.dims_out)))
    out = xr.apply_ufunc(
        _regrid_array,
        data,
        kwargs={"weights": weights},
        input_core_dims=[list(weights.dims_in)],
        output_core_dims=[list(tmp)],
        dask="parallelized",
        output_dtypes=[np.result_type(data.dtype, np.float64)],
        dask_gufunc_kwargs={
            "output_sizes": dict(zip(tmp, weights.shape_out)),
            "allow_rechunk": True,
        },
        keep_attrs=keep_attrs,
    )
    out = out.rename(dict(zip(tmp, weights.dims_out)))
    return out.assign_coords(weights.coords_out)


def _regrid_array(x, weights):
    """``weights`` applied to a numpy array whose last dimensions are the source's."""
    lead = x.shape[: x.ndim - len(weights.shape_in)]
    y = (weights.matrix @ x.reshape(-1, int(np.prod(weights.shape_in))).T).T
    y[:, weights.unmapped.ravel()] = np.nan if weights.unmapped_to_nan else 0.0
    return y.reshape(*lead, *weights.shape_out)


# ----------------------------------------------------------------------------------
# Inputs and backend choice
# ----------------------------------------------------------------------------------


@dataclass
class _GridInfo:
    """One side of a regrid: what build_weights needs to know about it."""

    kind: str  # "rectilinear", "curvilinear", "points" or "mesh" (an ESMF mesh file)
    dims: tuple
    shape: tuple
    lon: np.ndarray | None  # as given: 1-D per axis (rectilinear), else matching shape
    lat: np.ndarray | None
    mask: np.ndarray | None
    coords: dict

    def flat_lon_lat(self):
        """Flattened (lon, lat) of every point, in C order of ``shape``."""
        if self.kind == "rectilinear":
            lon, lat = np.meshgrid(self.lon, self.lat)
        else:
            lon, lat = self.lon, self.lat
        return lon.ravel().astype(float), lat.ravel().astype(float)


def _describe_grid(ds, which):
    if isinstance(ds, (str, Path)):  # ESMF reads the mesh's coordinates and mask itself
        dim = "n_a" if which == "src" else "n_b"
        return _GridInfo(
            "mesh", (dim,), (_mesh_element_count(ds),), None, None, None, {}
        )
    if not isinstance(ds, xr.Dataset):
        raise TypeError(
            f"{which} must be an xarray Dataset (or an ESMF mesh file path), not "
            f"{type(ds).__name__}. Wrap a DataArray with .to_dataset()."
        )
    lon, lat = _find_lon_lat(ds, which)
    if lon.ndim == 1 and lat.ndim == 1 and lon.dims != lat.dims:
        kind, dims, shape = (
            "rectilinear",
            (lat.dims[0], lon.dims[0]),
            (lat.size, lon.size),
        )
    elif lon.ndim == 1 and lat.ndim == 1:
        kind, dims, shape = "points", lon.dims, lon.shape
    elif lon.ndim == 2 and lon.dims == lat.dims:
        kind, dims, shape = "curvilinear", lon.dims, lon.shape
    else:
        raise ValueError(
            f"{which}: lon {lon.dims} and lat {lat.dims} must both be 1-D (a rectilinear "
            "grid, or a list of points sharing one dimension) or both 2-D on the same "
            "dimensions."
        )
    mask = None
    if "mask" in ds:
        if set(ds["mask"].dims) != set(dims):
            raise ValueError(
                f"{which}: 'mask' has dimensions {ds['mask'].dims}, expected {dims}."
            )
        mask = ds["mask"].transpose(*dims).values != 0
    coords = {lon.name: lon.variable, lat.name: lat.variable} if which == "dst" else {}
    return _GridInfo(
        kind, tuple(dims), tuple(shape), lon.values, lat.values, mask, coords
    )


def _find_lon_lat(ds, which):
    for lon_name, lat_name in (("lon", "lat"), ("longitude", "latitude")):
        if lon_name in ds.variables and lat_name in ds.variables:
            return ds[lon_name], ds[lat_name]
    try:
        return ds.cf["longitude"], ds.cf["latitude"]
    except (KeyError, AttributeError, ValueError):
        pass
    raise ValueError(
        f"{which} has no longitude/latitude: name them 'lon' and 'lat', or give them CF "
        f"units (degrees_east, degrees_north). It has {list(ds.variables)}."
    )


def _choose_backend(backend, method, src_grid, dst_grid, periodic):
    if src_grid.kind == "mesh":
        backend = "esmpy" if backend == "auto" else backend
        if backend not in ("esmpy", "offline"):
            raise ValueError(
                f"backend={backend!r} cannot read ESMF mesh files; use 'esmpy' or "
                "'offline', or open the meshes as Datasets with lon, lat and mask."
            )
        if backend == "esmpy" and method not in ESMPY_METHODS:
            raise ValueError(
                f"backend='esmpy' does {ESMPY_METHODS}, not {method!r}: use "
                "backend='offline' (ESMF_RegridWeightGen in a batch job)."
            )
        return backend

    why_not = _why_native_cannot(method, src_grid, dst_grid, periodic)
    if backend == "auto":
        return "xesmf" if why_not else "native"
    if backend == "native" and why_not:
        raise ValueError(
            f"backend='native' cannot do this regrid: {why_not}. "
            "Use backend='auto' or 'xesmf'."
        )
    if method == "cressman" and backend != "native":
        raise ValueError(
            "method='cressman' is computed by mom6_forge: use backend='native'."
        )
    if backend == "esmpy":
        raise ValueError("backend='esmpy' takes ESMF mesh files for src and dst.")
    if backend == "offline" and method.startswith("conservative"):
        raise ValueError(
            "backend='offline' writes cell centres only, so ESMF_RegridWeightGen cannot do "
            f"{method!r} from Datasets. Give ESMF mesh files instead, or use backend='xesmf'."
        )
    if backend == "offline" and "points" in (src_grid.kind, dst_grid.kind):
        raise ValueError(
            "backend='offline' needs grids: ESMF_RegridWeightGen cannot read a list of "
            "points. Use backend='xesmf'."
        )
    return backend


def _why_native_cannot(method, src_grid, dst_grid, periodic):
    """Why the native backend cannot do this regrid, or "" if it can."""
    if method == "cressman":
        return ""
    if method not in ("bilinear", "nearest_s2d"):
        return f"method {method!r} needs ESMF"
    if src_grid.kind != "rectilinear":
        return f"the source is {src_grid.kind}; native needs 1-D lon and lat"
    if src_grid.mask is not None:
        return "the source has a mask"
    for name, axis in (("lon", src_grid.lon), ("lat", src_grid.lat)):
        step = np.diff(axis.astype(float))
        if axis.size < 2 or not (np.all(step > 0) or np.all(step < 0)):
            return f"the source {name} is not strictly monotonic"
    if method == "nearest_s2d":  # every point has a nearest source point
        return ""
    lon, lat = np.sort(src_grid.lon.astype(float)), np.sort(src_grid.lat.astype(float))
    x, y = dst_grid.flat_lon_lat()
    if _native_wraps_longitude(lon, periodic, method):
        return ""  # past its first or last latitude, it is extended to the pole
    if y.min() < lat[0] or y.max() > lat[-1]:
        return (
            f"destination latitudes {y.min():.2f} to {y.max():.2f} reach past the "
            f"source's {lat[0]:.2f} to {lat[-1]:.2f}"
        )
    x = _shift_into_source_lon_range(x, lon, False)
    if x.min() < lon[0] or x.max() > lon[-1]:
        return "destination longitudes reach past the source's"
    return ""


# ----------------------------------------------------------------------------------
# Backends
# ----------------------------------------------------------------------------------


def _build_matrix(
    src,
    dst,
    src_grid,
    dst_grid,
    method,
    backend,
    weights_file,
    periodic,
    ignore_degenerate,
    method_options,
    verbose,
):
    """(matrix, extra) from the chosen backend; ``offline`` stops with WeightsPending."""
    if weights_file is None and backend in ("esmpy", "offline"):
        raise ValueError(
            f"backend={backend!r} needs weights_file: the path ESMF writes the weights to."
        )
    if backend == "offline":
        _write_offline_inputs(
            src,
            dst,
            src_grid,
            dst_grid,
            method,
            Path(weights_file),
            periodic,
            ignore_degenerate,
        )
    _print_if(
        verbose,
        f"Regridding weights: building {method} with backend={backend!r}, "
        f"{int(np.prod(src_grid.shape)):,} source -> "
        f"{int(np.prod(dst_grid.shape)):,} destination points.",
    )
    if backend == "native":
        return _native_weights(
            src, dst, src_grid, dst_grid, method, periodic, method_options
        )
    if backend == "xesmf":
        matrix = _xesmf_weights(
            src, dst, src_grid, dst_grid, method, periodic, ignore_degenerate
        )
    else:  # esmpy: ESMF writes weights_file itself
        matrix = _esmpy_weights(src, dst, method, weights_file, ignore_degenerate)
    return matrix, None


def _native_weights(src, dst, src_grid, dst_grid, method, periodic, method_options):
    if method == "cressman":
        from mom6_forge.mapping import compute_cressman_weights

        ds = compute_cressman_weights(src, dst, **method_options)
        matrix = sparse.coo_matrix(
            (ds["S"].values, (ds["row"].values - 1, ds["col"].values - 1)),
            shape=(int(np.prod(dst_grid.shape)), int(np.prod(src_grid.shape))),
        )
        return matrix, ds

    lon_order, lon = _sort_axis(src_grid.lon)
    lat_order, lat = _sort_axis(src_grid.lat)
    wrap = _native_wraps_longitude(lon, periodic, method)
    if wrap and _covers_globe(lon)[1]:  # the last column repeats the first, 360 on
        lon, lon_order = lon[:-1], lon_order[:-1]
    x, y = dst_grid.flat_lon_lat()
    x = _shift_into_source_lon_range(x, lon, wrap)
    nx = src_grid.shape[1]

    if method == "nearest_s2d":
        i = lon_order[_nearest_index(lon, x, wrap)]
        j = lat_order[_nearest_index(lat, y, False)]
        rows, cols, w = np.arange(x.size), j * nx + i, np.ones(x.size)
    else:  # bilinear; _why_native_cannot made sure every point is inside the source,
        # or that the source goes round the globe and so is extended to the poles
        i0, i1, fx = _neighbours_and_fraction(lon, x, wrap)
        j0, j1, fy = _neighbours_and_fraction(lat, y, False)
        i0, i1, j0, j1 = lon_order[i0], lon_order[i1], lat_order[j0], lat_order[j1]
        inside = (y >= lat[0]) & (y <= lat[-1])
        rows = np.repeat(np.nonzero(inside)[0], 4)
        cols = np.stack([j0 * nx + i0, j0 * nx + i1, j1 * nx + i0, j1 * nx + i1], 1)
        w = np.stack([(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy], 1)
        cols, w = cols[inside].ravel(), w[inside].ravel()
        if not inside.all():
            pole = _pole_weights(y, lat, lat_order, lon_order, i0, i1, fx, nx)
            rows, cols, w = (
                np.concatenate(pair) for pair in zip((rows, cols, w), pole)
            )
    return (
        sparse.coo_matrix(
            (w, (rows, cols)), shape=(x.size, int(np.prod(src_grid.shape)))
        ),
        None,
    )


def _xesmf_weights(src, dst, src_grid, dst_grid, method, periodic, ignore_degenerate):
    try:
        import xesmf as xe
    except ImportError as err:
        raise ImportError(
            "backend='xesmf' needs xesmf and esmpy: conda install -c conda-forge xesmf. "
            "Rectilinear sources with bilinear or nearest_s2d work without them "
            "(backend='native')."
        ) from err
    if periodic is None:
        periodic = (
            src_grid.kind == "rectilinear" and _covers_globe(np.sort(src_grid.lon))[0]
        )
    if src_grid.kind == "points" and src_grid.mask is not None:
        raise ValueError(
            "xESMF ignores masks when the source is a list of points. Drop the masked "
            "points from the source instead."
        )
    masked = src_grid.mask is not None or dst_grid.mask is not None
    if dst_grid.kind == "points" and masked:
        # xESMF drops every mask when either side is a list of points (ESMF limitation),
        # so give it the points as a one-row grid; build_weights restores the shape.
        dst = xr.Dataset(
            {
                "lon": (("__y", "__x"), dst_grid.lon[None, :]),
                "lat": (("__y", "__x"), dst_grid.lat[None, :]),
            }
        )
        if dst_grid.mask is not None:
            dst["mask"] = (("__y", "__x"), dst_grid.mask[None, :].astype(np.int32))
    regridder = xe.Regridder(
        src,
        dst,
        method,
        periodic=bool(periodic),
        locstream_in=src_grid.kind == "points",
        locstream_out=dst_grid.kind == "points" and not masked,
        ignore_degenerate=ignore_degenerate or None,
    )
    w = regridder.weights.data  # sparse.COO, (n_out, n_in)
    return sparse.coo_matrix((w.data, (w.coords[0], w.coords[1])), shape=w.shape)


def _esmpy_weights(src, dst, method, weights_file, ignore_degenerate):
    try:
        import esmpy
    except ImportError as err:
        raise ImportError(
            "backend='esmpy' needs esmpy: conda install -c conda-forge esmpy."
        ) from err

    regrid_method = {
        "nearest_d2s": esmpy.RegridMethod.NEAREST_DTOS,
        "nearest_s2d": esmpy.RegridMethod.NEAREST_STOD,
    }[method]
    Path(weights_file).parent.mkdir(parents=True, exist_ok=True)
    esmpy.Regrid(  # collective under mpirun; ESMF writes the file
        _esmpy_mesh_field(esmpy, src),
        _esmpy_mesh_field(esmpy, dst),
        filename=str(weights_file),
        src_mask_values=np.array([0.0]),
        dst_mask_values=np.array([0.0]),
        regrid_method=regrid_method,
        unmapped_action=esmpy.UnmappedAction.ERROR,
        ignore_degenerate=ignore_degenerate,
    )
    with xr.open_dataset(weights_file) as ds:
        return sparse.coo_matrix(
            (ds["S"].values, (ds["row"].values - 1, ds["col"].values - 1)),
            shape=(_mesh_element_count(dst), _mesh_element_count(src)),
        )


def _esmpy_mesh_field(esmpy, path):
    """An esmpy Field on the elements of an ESMF mesh file, with its element mask."""
    mesh = esmpy.Mesh(
        filename=str(path),
        filetype=esmpy.FileFormat.ESMFMESH,
        mask_flag=esmpy.api.constants.MeshLoc.ELEMENT,
        varname="elementMask",
    )
    return esmpy.Field(mesh, meshloc=esmpy.MeshLoc.ELEMENT)


def _write_offline_inputs(
    src, dst, src_grid, dst_grid, method, weights_file, periodic, ignore_degenerate
):
    """Write ESMF_RegridWeightGen's inputs and command next to weights_file, then stop."""
    stem = weights_file.with_suffix("")
    if src_grid.kind == "mesh":
        src_file, dst_file = Path(src), Path(dst)
        options = " --src_loc center --dst_loc center"
    else:
        src_file, dst_file = Path(f"{stem}_src.nc"), Path(f"{stem}_dst.nc")
        for grid, path in ((src_grid, src_file), (dst_grid, dst_file)):
            _write_esmf_grid_file(grid, path)
        options = " --src_coordinates lon,lat --dst_coordinates lon,lat"
        if src_grid.mask is not None:
            options += " --src_missingvalue mask_var"
        if dst_grid.mask is not None:
            options += " --dst_missingvalue mask_var"
        if periodic is None:
            periodic = (
                src_grid.kind == "rectilinear"
                and _covers_globe(np.sort(src_grid.lon))[0]
            )
        if not periodic:
            options += " --src_regional"
        if not (
            dst_grid.kind == "rectilinear" and _covers_globe(np.sort(dst_grid.lon))[0]
        ):
            options += " --dst_regional"
    options += " --ignore_unmapped --netcdf4"
    if ignore_degenerate:
        options += " --ignore_degenerate"
    command = (
        f"mpirun -np <ncpus> ESMF_RegridWeightGen -s {src_file} -d {dst_file} "
        f"-w {weights_file} -m {_ESMF_CLI_METHOD[method]}{options}"
    )
    script = Path(f"{stem}_esmf_command.sh")
    script.write_text(
        "#!/bin/bash\n# Run inside a batch job (PBS, Slurm) with ESMF on PATH; set <ncpus>.\n"
        f"{command}\n"
    )
    raise WeightsPending(
        f"Regridding weights for {method} are not built yet. Run, in a batch job with ESMF "
        f"on PATH:\n\n  {command}\n\n(also written to {script}). Then call again with the same "
        f"weights_file ({weights_file}) to load them."
    )


# ----------------------------------------------------------------------------------
# Weights files
# ----------------------------------------------------------------------------------


def _read_weights_file(source, method, shape_in, shape_out):
    """(matrix, extra, backend) from a weights file or Dataset made for this regrid."""
    n_in, n_out = int(np.prod(shape_in)), int(np.prod(shape_out))
    name = "The weights Dataset" if isinstance(source, xr.Dataset) else str(source)
    opened = (
        nullcontext(source)
        if isinstance(source, xr.Dataset)
        else xr.open_dataset(source)
    )
    with opened as ds:
        if not {"S", "row", "col"} <= set(ds.variables):
            raise ValueError(f"{name} has no S, row and col: it is not a weights file.")
        if "n_a" in ds.sizes and "n_b" in ds.sizes:
            sizes = (ds.sizes["n_a"], ds.sizes["n_b"])
        else:
            sizes = (ds.attrs.get("n_in", n_in), ds.attrs.get("n_out", n_out))
        made_with = ds.attrs.get("mom6_forge_method", method)
        if (int(sizes[0]), int(sizes[1])) != (n_in, n_out) or made_with != method:
            raise ValueError(
                f"{name} holds {made_with} weights from {int(sizes[0]):,} to "
                f"{int(sizes[1]):,} points, but this regrid is {method} from {n_in:,} to "
                f"{n_out:,}. Delete the file or pass another weights_file."
            )
        matrix = sparse.coo_matrix(
            (ds["S"].values, (ds["row"].values - 1, ds["col"].values - 1)),
            shape=(n_out, n_in),
        )
        extra = ds.load() if method == "cressman" else None
        return matrix, extra, ds.attrs.get("mom6_forge_backend")


def _write_esmf_grid_file(grid, path):
    """A CF lon/lat file that ESMF_RegridWeightGen reads as a GRIDSPEC grid."""
    dims = ("nj", "ni") if grid.kind == "curvilinear" else None
    lon = xr.DataArray(grid.lon, dims=dims or ("lon",))
    lat = xr.DataArray(grid.lat, dims=dims or ("lat",))
    out = xr.Dataset(coords={"lon": lon, "lat": lat})
    encoding = {}
    if grid.mask is not None:  # ESMF masks the points where this variable is missing
        out["mask_var"] = (dims or ("lat", "lon"), np.where(grid.mask, 1.0, -9999.0))
        out["mask_var"].attrs["coordinates"] = "lon lat"
        encoding["mask_var"] = {"_FillValue": -9999.0}  # not NaN: NaN never matches
    out.lon.attrs.update(units="degrees_east", standard_name="longitude")
    out.lat.attrs.update(units="degrees_north", standard_name="latitude")
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_netcdf(path, encoding=encoding)


# ----------------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------------


def _drop_nan_weights_and_masked_rows(matrix, shape_in, shape_out, dst_mask):
    """CSR weights, without the NaN entries xESMF uses to mark unmapped rows, and with no
    weights on masked destination points (every backend, so also where xESMF ignores
    masks). Zero weights stay: as in ESMF, a NaN source value with a zero weight still
    makes the destination NaN."""
    m = sparse.coo_matrix(
        matrix, shape=(int(np.prod(shape_out)), int(np.prod(shape_in)))
    )
    keep = np.isfinite(m.data)
    if dst_mask is not None:
        keep &= dst_mask.ravel()[m.row]
    return sparse.csr_matrix((m.data[keep], (m.row[keep], m.col[keep])), shape=m.shape)


def _pole_weights(y, lat, lat_order, lon_order, i0, i1, fx, nx):
    """Bilinear weights past a globe-covering source's first or last latitude, as ESMF
    makes them: linear in latitude from the edge row to the pole, whose value is the
    mean of the edge row. ``i0``, ``i1`` and ``fx`` bracket each point in longitude."""
    rows, cols, w = [], [], []
    for edge, pole, past in ((0, -90.0, y < lat[0]), (-1, 90.0, y > lat[-1])):
        r = np.nonzero(past)[0]
        if r.size == 0:
            continue
        f = (y[r] - lat[edge]) / (pole - lat[edge])  # 0 on the edge row, 1 at the pole
        row_start = lat_order[edge] * nx
        edge_row = row_start + lon_order  # every point of the edge row
        rows += [np.repeat(r, 2), np.repeat(r, edge_row.size)]
        cols += [
            np.stack([row_start + i0[r], row_start + i1[r]], 1).ravel(),
            np.tile(edge_row, r.size),
        ]
        w += [
            np.stack([(1 - f) * (1 - fx[r]), (1 - f) * fx[r]], 1).ravel(),
            np.repeat(f / edge_row.size, edge_row.size),
        ]
    return np.concatenate(rows), np.concatenate(cols), np.concatenate(w)


def _sort_axis(axis):
    """(order, sorted) for a strictly monotonic 1-D axis: sorted[k] = axis[order[k]]."""
    axis = np.asarray(axis, dtype=float)
    order = np.argsort(axis, kind="stable")
    return order, axis[order]


def _covers_globe(lon_sorted):
    """(covers, duplicate_seam): whether sorted longitudes go round once (cell centres,
    or with the seam column stored at both ends)."""
    if lon_sorted.size < 2:
        return False, False
    span = lon_sorted[-1] - lon_sorted[0]
    step = span / (lon_sorted.size - 1)
    if abs(span - 360.0) < step / 2:
        return True, True
    return abs(span + step - 360.0) < step / 2, False


def _native_wraps_longitude(lon_sorted, periodic, method):
    """Whether the native backend wraps the source in longitude. Nearest neighbour
    always does when the source goes round the globe, as ESMF's does."""
    covers = _covers_globe(lon_sorted)[0]
    if periodic and not covers:
        raise ValueError(
            f"periodic=True, but the source longitudes cover "
            f"{lon_sorted[-1] - lon_sorted[0]:.3f} degrees, not the whole circle."
        )
    return covers if (periodic is None or method == "nearest_s2d") else bool(periodic)


def _shift_into_source_lon_range(x, lon_sorted, wrap):
    """Destination longitudes shifted by whole turns into the source's longitude range."""
    if wrap:
        return (x - lon_sorted[0]) % 360.0 + lon_sorted[0]
    mid = (lon_sorted[0] + lon_sorted[-1]) / 2
    return (x - mid + 180.0) % 360.0 - 180.0 + mid


def _neighbours_and_fraction(axis, x, wrap):
    """Left/right neighbours (i0, i1) of each x on a sorted axis, and the fraction f of
    the way from i0 to i1."""
    ext = np.append(axis, axis[0] + 360.0) if wrap else axis
    i0 = np.clip(np.searchsorted(ext, x, side="right") - 1, 0, ext.size - 2)
    f = np.clip((x - ext[i0]) / (ext[i0 + 1] - ext[i0]), 0.0, 1.0)
    i1 = (i0 + 1) % axis.size if wrap else i0 + 1
    return i0, i1, f


def _nearest_index(axis, x, wrap):
    """Index of the axis value nearest to each x (between midpoints)."""
    ext = np.append(axis, axis[0] + 360.0) if wrap else axis
    i = np.searchsorted((ext[1:] + ext[:-1]) / 2, x)
    return i % axis.size if wrap else np.clip(i, 0, axis.size - 1)


def _mesh_element_count(path):
    with xr.open_dataset(path) as ds:
        if "elementCount" not in ds.sizes:
            raise ValueError(
                f"{path} is not an ESMF mesh file (no elementCount dimension)."
            )
        return int(ds.sizes["elementCount"])


def _print_if(verbose, message):
    if verbose:
        print(message)
