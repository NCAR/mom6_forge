"""Regridding weights: every regrid in mom6_forge goes through this module.

A regrid is a sparse matrix ``W`` (one row per destination point) applied to each field:
``out = W @ field``. ``build_weights`` makes ``W`` with one of four backends, and
``apply_weights`` applies it with scipy, so applying never needs ESMF.

Backends
--------
``"native"``
    mom6_forge's own numpy code. ``bilinear`` and ``nearest_s2d`` from a rectilinear
    source (1-D ``lon`` and ``lat``), found along each axis separately; and ``cressman``.
``"xesmf"``
    xESMF in this process: any source (curvilinear, points), every xESMF method.
``"esmpy"``
    ESMF through esmpy, from ESMF mesh files, with their element masks. Runs under
    ``mpirun`` as well.
``"offline"``
    Writes the input files and an ``ESMF_RegridWeightGen`` command to run in a batch
    job (PBS, Slurm). The next call with the same ``weights_file`` loads the result.
``"auto"`` (the default) picks ``native`` when it can, ``esmpy`` for mesh files, and
``xesmf`` otherwise.

Weights files use xESMF's layout (``S``, ``row``, ``col``, 1-based, on ``n_s``), which
xESMF, ESMF and CESM read. With ``weights_file``, ``build_weights`` loads the file when it
matches the source, destination and method, rebuilds it when it does not, and for
``offline`` stops with :class:`WeightsPending` until the batch job has written it.

xESMF and esmpy are imported only here, and only when their backend runs.
"""

import hashlib
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import xarray as xr
from scipy import sparse

BACKENDS = ("auto", "native", "xesmf", "esmpy", "offline")
XESMF_METHODS = (
    "bilinear",
    "conservative",
    "conservative_normed",
    "patch",
    "nearest_s2d",
    "nearest_d2s",
)
NATIVE_METHODS = ("bilinear", "nearest_s2d", "cressman")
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
    fingerprint: str = ""
    extra: xr.Dataset | None = None  # method-specific fields kept in the weights file

    @property
    def unmapped(self) -> np.ndarray:
        """True for destination points that get no source value, in ``shape_out``."""
        return (np.diff(self.matrix.indptr) == 0).reshape(self.shape_out)

    def to_netcdf(self, path):
        """Write the weights in xESMF/ESMF layout, with what ``build_weights`` checks."""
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
            mom6_forge_fingerprint=self.fingerprint,
            mom6_forge_unmapped_to_nan=int(self.unmapped_to_nan),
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
        Load the weights from here when the file matches, otherwise build them and write
        them here. Required for ``esmpy`` and ``offline``. A Dataset of weights (``S``,
        ``row``, ``col``) is used as is, and must match.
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
    valid_methods = XESMF_METHODS + ("cressman",)
    if method not in valid_methods:
        raise ValueError(f"method={method!r}: choose one of {valid_methods}.")
    method_options = dict(method_options or {})

    mesh_files = _is_path(src) or _is_path(dst)
    if mesh_files and not (_is_path(src) and _is_path(dst)):
        raise ValueError(
            "Give src and dst both as ESMF mesh files or both as xarray Datasets, not one of each."
        )

    if mesh_files:
        for p in (src, dst):
            if not Path(p).exists():
                raise FileNotFoundError(f"ESMF mesh file {p} does not exist.")
        s = d = None
        n_in, n_out = _mesh_size(src), _mesh_size(dst)
        dims_in, shape_in, dims_out, shape_out = (
            ("n_a",),
            (n_in,),
            ("n_b",),
            (n_out,),
        )
        coords_out = {}
        fingerprint = _hash(
            method,
            _file_fingerprint(src),
            _file_fingerprint(dst),
            periodic,
            ignore_degenerate,
        )
    else:
        s, d = _horizontal(src, "src"), _horizontal(dst, "dst")
        dims_in, shape_in, dims_out, shape_out = s.dims, s.shape, d.dims, d.shape
        coords_out = d.coords
        if d.mask is not None:
            unmapped_to_nan = True
        fingerprint = _hash(
            method,
            s.fingerprint,
            d.fingerprint,
            periodic,
            ignore_degenerate,
            sorted(method_options.items()),
            _data_fingerprint(src, method),
        )

    backend = _choose_backend(backend, method, s, d, mesh_files)
    common = dict(
        dims_in=dims_in,
        shape_in=shape_in,
        dims_out=dims_out,
        shape_out=shape_out,
        method=method,
        backend=backend,
        unmapped_to_nan=unmapped_to_nan,
        coords_out=coords_out,
        fingerprint=fingerprint,
    )
    dst_mask = None if d is None else d.mask

    if isinstance(weights_file, xr.Dataset):  # weights already in memory
        loaded, why = _load(weights_file, common, dst_mask)
        if loaded is None:
            raise ValueError(f"The weights Dataset given cannot be used: it {why}.")
        return loaded
    if weights_file is not None:
        weights_file = Path(weights_file)
        if weights_file.exists():
            loaded, why = _load(weights_file, common, dst_mask)
            if loaded is not None:
                _say(verbose, f"Regridding weights: reusing {weights_file} ({method}).")
                return loaded
            if backend == "offline":
                raise WeightsPending(
                    f"{weights_file} exists but cannot be used: {why}. If ESMF_RegridWeightGen "
                    "is still running, wait for it; otherwise delete the file and call again "
                    "to get the command."
                )
            _say(verbose, f"Regridding weights: {weights_file} {why}; rebuilding it.")
    elif backend in ("esmpy", "offline"):
        raise ValueError(
            f"backend={backend!r} needs weights_file: the path ESMF writes the weights to."
        )

    if backend == "offline":
        _offline(src, dst, s, d, method, weights_file, periodic, ignore_degenerate)

    _say(
        verbose,
        f"Regridding weights: building {method} with backend={backend!r}, "
        f"{int(np.prod(shape_in)):,} source -> {int(np.prod(shape_out)):,} destination points.",
    )
    extra = None
    if backend == "native":
        matrix, extra = _native(src, dst, s, d, method, periodic, method_options)
    elif backend == "xesmf":
        matrix = _xesmf(src, dst, s, d, method, periodic, ignore_degenerate)
    else:  # esmpy
        matrix = _esmpy(src, dst, method, weights_file, ignore_degenerate)

    matrix = _finish(matrix, shape_in, shape_out, dst_mask)
    weights = Weights(matrix=matrix, extra=extra, **common)

    if weights_file is not None and backend != "esmpy":
        weights.to_netcdf(weights_file)
        _say(verbose, f"Regridding weights: written to {weights_file}.")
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
        out = xr.Dataset(
            {v: apply_weights(weights, data[v], keep_attrs) for v in names},
            attrs=data.attrs if keep_attrs else {},
        )
        return out

    missing = [d for d in weights.dims_in if d not in data.dims]
    if missing:
        raise ValueError(
            f"{data.name or 'data'} has dimensions {data.dims}; these weights were built for "
            f"a source with horizontal dimensions {weights.dims_in}."
        )
    sizes = tuple(data.sizes[d] for d in weights.dims_in)
    if sizes != weights.shape_in:
        raise ValueError(
            f"{data.name or 'data'} has horizontal shape {sizes}; these weights expect "
            f"{weights.shape_in}. Were they built for another source?"
        )

    matrix, n_in = weights.matrix, int(np.prod(weights.shape_in))
    cols = np.unique(matrix.indices)
    use_subset = cols.size < n_in // 2  # read only the source points the weights touch
    sub = matrix[:, cols] if use_subset else matrix
    fill = np.nan if weights.unmapped_to_nan else 0.0
    unmapped = weights.unmapped.ravel()

    def _apply(x):
        lead = x.shape[: x.ndim - len(weights.shape_in)]
        flat = x.reshape(-1, n_in)
        if use_subset:
            flat = flat[:, cols]
        y = np.asarray(sub @ flat.T).T
        if unmapped.any():
            y[:, unmapped] = fill
        return y.reshape(*lead, *weights.shape_out)

    tmp = tuple(f"__regrid_out_{i}" for i in range(len(weights.dims_out)))
    out = xr.apply_ufunc(
        _apply,
        data,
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


# ----------------------------------------------------------------------------------
# Inputs
# ----------------------------------------------------------------------------------


@dataclass
class _Horizontal:
    kind: str  # "rectilinear", "curvilinear" or "points"
    dims: tuple
    shape: tuple
    lon: np.ndarray  # as given: 1-D per axis (rectilinear), else matching shape
    lat: np.ndarray
    mask: np.ndarray | None
    coords: dict
    fingerprint: str


def _horizontal(ds, which):
    if not isinstance(ds, xr.Dataset):
        raise TypeError(
            f"{which} must be an xarray Dataset (or an ESMF mesh file path), not "
            f"{type(ds).__name__}. Wrap a DataArray with .to_dataset()."
        )
    lon, lat = _lonlat(ds, which)
    if lon.ndim == 1 and lat.ndim == 1 and lon.dims != lat.dims:
        kind, dims = "rectilinear", (lat.dims[0], lon.dims[0])
        shape = (lat.size, lon.size)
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
        mask_da = ds["mask"]
        if set(mask_da.dims) != set(dims):
            raise ValueError(
                f"{which}: 'mask' has dimensions {mask_da.dims}, expected {dims}."
            )
        mask = np.asarray(mask_da.transpose(*dims).values) != 0
    coords = {lon.name: lon.variable, lat.name: lat.variable} if which == "dst" else {}
    fingerprint = _hash(
        kind, shape, _array_hash(lon.values), _array_hash(lat.values), _array_hash(mask)
    )
    return _Horizontal(
        kind,
        tuple(dims),
        tuple(shape),
        lon.values,
        lat.values,
        mask,
        coords,
        fingerprint,
    )


def _lonlat(ds, which):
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


def _choose_backend(backend, method, s, d, mesh_files):
    if mesh_files:
        if backend == "auto":
            if method in ESMPY_METHODS:
                return "esmpy"
            raise ValueError(
                f"From ESMF mesh files, {method!r} needs backend='offline' (ESMF_RegridWeightGen "
                f"in a batch job); backend='esmpy' does {ESMPY_METHODS}."
            )
        if backend not in ("esmpy", "offline"):
            raise ValueError(
                f"backend={backend!r} cannot read ESMF mesh files; use 'esmpy' or "
                "'offline', or open the meshes as Datasets with lon, lat and mask."
            )
        if backend == "esmpy" and method not in ESMPY_METHODS:
            raise ValueError(
                f"backend='esmpy' supports {ESMPY_METHODS}, not {method!r}; use 'offline'."
            )
        return backend

    native_ok, why = _native_supports(method, s, d)
    if backend == "auto":
        return "native" if native_ok else "xesmf"
    if backend == "native" and not native_ok:
        raise ValueError(f"backend='native' cannot do this regrid: {why}.")
    if backend == "esmpy":
        raise ValueError("backend='esmpy' takes ESMF mesh files for src and dst.")
    if method == "cressman" and backend != "native":
        raise ValueError(
            "method='cressman' is computed by mom6_forge: use backend='native'."
        )
    if backend == "offline" and method.startswith("conservative"):
        raise ValueError(
            "backend='offline' writes cell centres only, so ESMF_RegridWeightGen cannot do "
            f"{method!r} from Datasets. Give ESMF mesh files instead, or use backend='xesmf'."
        )
    if backend == "offline" and "points" in (s.kind, d.kind):
        raise ValueError(
            "backend='offline' needs grids: ESMF_RegridWeightGen cannot read a list of "
            "points. Use backend='xesmf'."
        )
    return backend


def _native_supports(method, s, d):
    if method not in NATIVE_METHODS:
        return False, f"method {method!r} needs ESMF (native does {NATIVE_METHODS})"
    if method == "cressman":
        return True, ""
    if s.kind != "rectilinear":
        return False, f"the source is {s.kind}; native needs 1-D lon and lat"
    if s.mask is not None and method == "nearest_s2d":
        return False, (
            "nearest_s2d with a source mask needs the nearest *unmasked* point, a search "
            "native does not do"
        )
    for name, axis in (("lon", s.lon), ("lat", s.lat)):
        dx = np.diff(axis.astype(float))
        if axis.size < 2 or not (np.all(dx > 0) or np.all(dx < 0)):
            return False, f"the source {name} is not strictly monotonic"
    return True, ""


# ----------------------------------------------------------------------------------
# Backends
# ----------------------------------------------------------------------------------


def _native(src, dst, s, d, method, periodic, method_options):
    if method == "cressman":
        from mom6_forge.mapping import compute_cressman_weights

        ds = compute_cressman_weights(src, dst, **method_options)
        n_out, n_in = int(np.prod(d.shape)), int(np.prod(s.shape))
        matrix = sparse.coo_matrix(
            (ds["S"].values, (ds["row"].values - 1, ds["col"].values - 1)),
            shape=(n_out, n_in),
        )
        return matrix, ds

    lon_order, lon = _sorted_axis(s.lon)
    lat_order, lat = _sorted_axis(s.lat)
    covers, duplicate_seam = _covers_globe(lon)
    if periodic and not covers:
        raise ValueError(
            f"periodic=True, but the source longitudes cover {lon[-1] - lon[0]:.3f} "
            "degrees, not the whole circle."
        )
    # Nearest neighbour wraps whenever the source goes round the globe, as ESMF's does.
    wrap = covers if (periodic is None or method == "nearest_s2d") else bool(periodic)
    if wrap and duplicate_seam:  # the last column repeats the first one, 360 degrees on
        lon, lon_order = lon[:-1], lon_order[:-1]

    x = _broadcast(d.lon, d.shape, axis=1 if d.kind == "rectilinear" else None).ravel()
    y = _broadcast(d.lat, d.shape, axis=0 if d.kind == "rectilinear" else None).ravel()
    x = _into_window(x.astype(float), lon, wrap)
    y = y.astype(float)
    nlon_src = s.shape[1]
    n_out = x.size

    if method == "nearest_s2d":
        i = lon_order[_nearest(lon, x, wrap)]
        j = lat_order[_nearest(lat, y, False)]
        rows, cols, w = np.arange(n_out), j * nlon_src + i, np.ones(n_out)
    else:
        i0, i1, fx, ok_x = _bracket(lon, x, wrap)
        j0, j1, fy, ok_y = _bracket(lat, y, False)
        i0, i1, j0, j1 = lon_order[i0], lon_order[i1], lat_order[j0], lat_order[j1]
        rows = np.repeat(np.arange(n_out), 4)
        cols = np.stack(
            [
                j0 * nlon_src + i0,
                j0 * nlon_src + i1,
                j1 * nlon_src + i0,
                j1 * nlon_src + i1,
            ],
            axis=1,
        ).ravel()
        w = np.stack(
            [(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy], axis=1
        )
        keep = ok_x & ok_y  # outside the source: unmapped
        if s.mask is not None:  # as ESMF: any masked corner leaves the point unmapped
            keep &= s.mask.ravel()[cols.reshape(-1, 4)].all(axis=1)
        rows, cols, w = rows.reshape(-1, 4)[keep], cols.reshape(-1, 4)[keep], w[keep]
        rows, cols, w = rows.ravel(), cols.ravel(), w.ravel()

    return (
        sparse.coo_matrix((w, (rows, cols)), shape=(n_out, int(np.prod(s.shape)))),
        None,
    )


def _xesmf(src, dst, s, d, method, periodic, ignore_degenerate):
    try:
        import xesmf as xe
    except ImportError as err:
        raise ImportError(
            "backend='xesmf' needs xesmf and esmpy: conda install -c conda-forge xesmf. "
            "Rectilinear sources with bilinear or nearest_s2d work without them "
            "(backend='native')."
        ) from err
    if periodic is None:
        periodic = s.kind == "rectilinear" and _covers_globe(_sorted_axis(s.lon)[1])[0]
    masked = s.mask is not None or d.mask is not None
    if s.kind == "points" and s.mask is not None:
        raise ValueError(
            "xESMF ignores masks when the source is a list of points. Drop the masked "
            "points from the source instead."
        )
    if d.kind == "points" and masked:
        # xESMF drops every mask when either side is a list of points (ESMF limitation),
        # so give it the points as a one-row grid; build_weights restores the shape.
        dst = xr.Dataset(
            {
                "lon": (("__y", "__x"), d.lon[None, :]),
                "lat": (("__y", "__x"), d.lat[None, :]),
            }
        )
        if d.mask is not None:
            dst["mask"] = (("__y", "__x"), d.mask[None, :].astype(np.int32))
    regridder = xe.Regridder(
        src,
        dst,
        method,
        periodic=bool(periodic),
        locstream_in=s.kind == "points",
        locstream_out=d.kind == "points" and not masked,
        ignore_degenerate=ignore_degenerate or None,
    )
    w = regridder.weights.data  # sparse.COO, (n_out, n_in)
    return sparse.coo_matrix((w.data, (w.coords[0], w.coords[1])), shape=w.shape)


def _esmpy(src, dst, method, weights_file, ignore_degenerate):
    try:
        import esmpy
    except ImportError as err:
        raise ImportError(
            "backend='esmpy' needs esmpy: conda install -c conda-forge esmpy."
        ) from err

    def mesh(path):
        m = esmpy.Mesh(
            filename=str(path),
            filetype=esmpy.FileFormat.ESMFMESH,
            mask_flag=esmpy.api.constants.MeshLoc.ELEMENT,
            varname="elementMask",
        )
        return esmpy.Field(m, meshloc=esmpy.MeshLoc.ELEMENT)

    regrid_method = {
        "nearest_d2s": esmpy.RegridMethod.NEAREST_DTOS,
        "nearest_s2d": esmpy.RegridMethod.NEAREST_STOD,
    }[method]
    Path(weights_file).parent.mkdir(parents=True, exist_ok=True)
    esmpy.Regrid(  # collective under mpirun; ESMF writes the file
        mesh(src),
        mesh(dst),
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
            shape=(_mesh_size(dst), _mesh_size(src)),
        )


def _offline(src, dst, s, d, method, weights_file, periodic, ignore_degenerate):
    """Write ESMF_RegridWeightGen's inputs and command next to weights_file, then stop."""
    stem = weights_file.with_suffix("")
    if _is_path(src):
        src_file, dst_file, loc = (
            Path(src),
            Path(dst),
            " --src_loc center --dst_loc center",
        )
    else:
        src_file, dst_file, loc = Path(f"{stem}_src.nc"), Path(f"{stem}_dst.nc"), ""
        for ds, h, path in ((src, s, src_file), (dst, d, dst_file)):
            if not path.exists():
                _write_cf_grid(ds, h, path)
        loc += " --src_coordinates lon,lat --dst_coordinates lon,lat"
        if s.mask is not None:
            loc += " --src_missingvalue mask_var"
        if d.mask is not None:
            loc += " --dst_missingvalue mask_var"
        if periodic is None:
            periodic = (
                s.kind == "rectilinear" and _covers_globe(_sorted_axis(s.lon)[1])[0]
            )
        if not periodic:
            loc += " --src_regional"
        if not (d.kind == "rectilinear" and _covers_globe(_sorted_axis(d.lon)[1])[0]):
            loc += " --dst_regional"
    flags = " --ignore_unmapped --netcdf4" + (
        " --ignore_degenerate" if ignore_degenerate else ""
    )
    command = (
        f"mpirun -np <ncpus> ESMF_RegridWeightGen -s {src_file} -d {dst_file} "
        f"-w {weights_file} -m {_ESMF_CLI_METHOD[method]}{loc}{flags}"
    )
    script = Path(f"{stem}_esmf_command.sh")
    script.write_text(
        "#!/bin/bash\n# Run inside a batch job (PBS, Slurm) with ESMF on PATH; set <ncpus>.\n"
        + command
        + "\n"
    )
    raise WeightsPending(
        f"Regridding weights for {method} are not built yet. Run, in a batch job with ESMF "
        f"on PATH:\n\n  {command}\n\n(also written to {script}). Then call again with the same "
        f"weights_file ({weights_file}) to load them."
    )


# ----------------------------------------------------------------------------------
# Weights files
# ----------------------------------------------------------------------------------


def _load(source, expected, dst_mask):
    """(Weights, None) if ``source`` (a path or Dataset) holds usable weights for
    ``expected``, else (None, why)."""
    try:
        opened = (
            nullcontext(source)
            if isinstance(source, xr.Dataset)
            else xr.open_dataset(source)
        )
        with opened as ds:
            if not {"S", "row", "col"} <= set(ds.variables):
                return None, "has no S/row/col weights"
            attrs = dict(ds.attrs)
            n_in, n_out = int(np.prod(expected["shape_in"])), int(
                np.prod(expected["shape_out"])
            )
            if "n_a" in ds.sizes and "n_b" in ds.sizes:
                sizes = (ds.sizes["n_a"], ds.sizes["n_b"])
            else:
                sizes = (attrs.get("n_in"), attrs.get("n_out"))
            if None not in sizes and tuple(map(int, sizes)) != (n_in, n_out):
                return None, (
                    f"was made for {sizes[0]} source and {sizes[1]} destination points, "
                    f"not {n_in} and {n_out}"
                )
            method = attrs.get("mom6_forge_method")
            if method is not None and method != expected["method"]:
                return (
                    None,
                    f"was made with method {method!r}, not {expected['method']!r}",
                )
            fingerprint = attrs.get("mom6_forge_fingerprint")
            if fingerprint and fingerprint != expected["fingerprint"]:
                return None, "was made for a different source or destination grid"
            rows, cols = (
                ds["row"].values.astype(np.int64) - 1,
                ds["col"].values.astype(np.int64) - 1,
            )
            if rows.size and (
                rows.max() >= n_out
                or cols.max() >= n_in
                or min(rows.min(), cols.min()) < 0
            ):
                return None, "has row/col indices outside the source or destination"
            matrix = sparse.csr_matrix(
                (ds["S"].values, (rows, cols)), shape=(n_out, n_in)
            )
            extra = ds.load() if expected["method"] == "cressman" else None
    except (OSError, ValueError, KeyError, RuntimeError) as err:
        return None, f"cannot be read ({err})"
    matrix = _finish(matrix, expected["shape_in"], expected["shape_out"], dst_mask)
    params = dict(expected)
    if "mom6_forge_backend" in attrs:
        params["backend"] = attrs["mom6_forge_backend"]
    return Weights(matrix=matrix, extra=extra, **params), None


def _write_cf_grid(ds, h, path):
    """A CF lon/lat file that ESMF_RegridWeightGen reads as a GRIDSPEC grid."""
    if h.kind == "rectilinear":
        lon = xr.DataArray(h.lon, dims=("lon",))
        lat = xr.DataArray(h.lat, dims=("lat",))
    else:
        lon = xr.DataArray(h.lon, dims=("nj", "ni"))
        lat = xr.DataArray(h.lat, dims=("nj", "ni"))
    out = xr.Dataset(coords={"lon": lon, "lat": lat})
    encoding = {}
    if h.mask is not None:  # ESMF masks the points where this variable is missing
        dims = lon.dims if lon.ndim == 2 else ("lat", "lon")
        out["mask_var"] = (dims, np.where(h.mask, 1.0, -9999.0))
        out["mask_var"].attrs["coordinates"] = "lon lat"
        encoding["mask_var"] = {
            "_FillValue": -9999.0
        }  # not NaN: NaN never equals itself
    out.lon.attrs.update(units="degrees_east", standard_name="longitude")
    out.lat.attrs.update(units="degrees_north", standard_name="latitude")
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_netcdf(path, encoding=encoding)


# ----------------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------------


def _finish(matrix, shape_in, shape_out, dst_mask):
    """CSR weights, without the NaN entries xESMF uses to mark unmapped rows, and with no
    weights on masked destination points (every backend, so also where xESMF ignores
    masks). Zero weights stay: as in ESMF, a NaN source value with a zero weight still
    makes the destination NaN."""
    matrix = sparse.coo_matrix(
        matrix, shape=(int(np.prod(shape_out)), int(np.prod(shape_in)))
    )
    keep = np.isfinite(matrix.data)
    if dst_mask is not None:
        keep &= dst_mask.ravel()[matrix.row]
    matrix = sparse.coo_matrix(
        (matrix.data[keep], (matrix.row[keep], matrix.col[keep])), shape=matrix.shape
    )
    return matrix.tocsr()


def _sorted_axis(axis):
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


def _into_window(x, lon_sorted, wrap):
    """Destination longitudes shifted by whole turns into the source's longitude range."""
    if wrap:
        return (x - lon_sorted[0]) % 360.0 + lon_sorted[0]
    mid = (lon_sorted[0] + lon_sorted[-1]) / 2
    return (x - mid + 180.0) % 360.0 - 180.0 + mid


def _bracket(axis, x, wrap, tol=1e-9):
    """Left/right neighbours (i0, i1), fraction f of the way from i0 to i1, and whether x
    lies inside the axis (always, when it wraps)."""
    ext = np.append(axis, axis[0] + 360.0) if wrap else axis
    i0 = np.clip(np.searchsorted(ext, x, side="right") - 1, 0, ext.size - 2)
    with np.errstate(invalid="ignore"):
        f = (x - ext[i0]) / (ext[i0 + 1] - ext[i0])
        inside = (f >= -tol) & (f <= 1 + tol)
    f = np.clip(np.nan_to_num(f), 0.0, 1.0)
    i1 = (i0 + 1) % axis.size if wrap else i0 + 1
    return i0, i1, f, inside


def _nearest(axis, x, wrap):
    """Index of the axis value nearest to each x (between midpoints)."""
    ext = np.append(axis, axis[0] + 360.0) if wrap else axis
    i = np.searchsorted((ext[1:] + ext[:-1]) / 2, x)
    return i % axis.size if wrap else np.clip(i, 0, axis.size - 1)


def _broadcast(values, shape, axis):
    if axis is None:
        return np.asarray(values)
    return np.broadcast_to(np.expand_dims(values, 1 - axis), shape)


def _is_path(x):
    return isinstance(x, (str, Path))


def _mesh_size(path):
    with xr.open_dataset(path) as ds:
        if "elementCount" not in ds.sizes:
            raise ValueError(
                f"{path} is not an ESMF mesh file (no elementCount dimension)."
            )
        return int(ds.sizes["elementCount"])


def _say(verbose, message):
    if verbose:
        print(message)


def _array_hash(a):
    if a is None:
        return "none"
    a = np.ascontiguousarray(np.asarray(a, dtype=float).round(10))
    return hashlib.sha1(a.tobytes()).hexdigest()


def _file_fingerprint(path):
    with xr.open_dataset(path) as ds:
        parts = [
            _array_hash(ds[v].values)
            for v in ("centerCoords", "elementMask")
            if v in ds
        ]
    return _hash(*parts)


def _data_fingerprint(src, method):
    """Cressman weights depend on the source depths, not only on the grid."""
    if method != "cressman" or "depth" not in src:
        return ""
    return _array_hash(src["depth"].values)


def _hash(*parts):
    return hashlib.sha1(repr(parts).encode()).hexdigest()
