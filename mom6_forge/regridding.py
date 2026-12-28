"""Regridding for mom6_forge: build the weights once, then regrid any field on the same grids.

``Regridder`` takes what ``xesmf.Regridder`` takes and passes it on to xESMF; mom6_forge only
adds a weights file that loads without xESMF and, later, other backends. Don't add options
xESMF already has.

Weights files use xESMF's format (``S``, ``col``, ``row``), so either package reads the
other's. This is the only module in mom6_forge that imports xESMF.
"""

from pathlib import Path

import cf_xarray  # noqa: F401  (registers the .cf accessor)
import numpy as np
import xarray as xr
import xesmf as xe
from scipy import sparse


class Regridder:
    """Regrid from the grid of ``src`` to the grid of ``dst``; call it on the data.

    ``src`` and ``dst`` are Datasets as xESMF expects them: ``lon`` and ``lat`` (or
    CF-tagged) coordinates and an optional ``mask`` variable (1 = use, 0 = skip).
    ``xesmf_kwargs`` (``periodic``, ``locstream_out``, ``unmapped_to_nan``, ...) go to
    ``xesmf.Regridder`` unchanged.

    ``weights_file`` is a path or an in-memory Dataset in xESMF's format. An existing file
    or a Dataset is read without building ESMF grids; a path that does not exist yet
    receives the new weights.

    Attributes: ``weights`` (sparse, destination points x source points, both flattened in
    C order), ``dims_in``/``shape_in`` and ``dims_out``/``shape_out`` (horizontal
    dimensions), ``coords_out`` (put on the result) and ``method``.
    """

    def __init__(self, src, dst, method="bilinear", weights_file=None, **xesmf_kwargs):
        self.method = method
        self.dims_in = xesmf_kwargs.get("input_dims") or _horizontal_dims(
            src, "src", xesmf_kwargs.get("locstream_in", False)
        )
        self.dims_out = _horizontal_dims(
            dst, "dst", xesmf_kwargs.get("locstream_out", False)
        )
        self.shape_in = tuple(src.sizes[d] for d in self.dims_in)
        self.shape_out = tuple(dst.sizes[d] for d in self.dims_out)
        self.coords_out = xr.Coordinates(
            {
                name: c
                for name, c in dst.coords.items()
                if c.dims and set(c.dims) <= set(self.dims_out)
            }
        )
        shape = (int(np.prod(self.shape_out)), int(np.prod(self.shape_in)))

        if isinstance(weights_file, xr.Dataset) or (
            weights_file is not None and Path(weights_file).exists()
        ):
            ds = weights_file
            if not isinstance(ds, xr.Dataset):
                ds = xr.load_dataset(weights_file)
            self.weights = _read_weights(ds, shape, weights_file)
            # xESMF turns destination points no weight reaches into NaN when dst has a mask.
            dst_masked = "mask" in dst.variables and not xesmf_kwargs.get(
                "locstream_out", False
            )
            if dst_masked or xesmf_kwargs.get("unmapped_to_nan", False):
                self.weights = _nan_for_unmapped(self.weights)
            return

        print(
            f"Building {method} weights with xESMF: "
            f"{dict(zip(self.dims_in, self.shape_in))} -> "
            f"{dict(zip(self.dims_out, self.shape_out))}"
        )
        regridder = xe.Regridder(src, dst, method, **xesmf_kwargs)
        self.weights = sparse.csr_matrix(regridder.weights.data.to_scipy_sparse())
        if weights_file is not None:
            self.to_netcdf(weights_file)

    def __call__(self, data, keep_attrs=False):
        """Regrid a DataArray or Dataset.

        Other dimensions (time, depth) are kept and dask arrays stay lazy. In a Dataset,
        variables without the source's horizontal dimensions are dropped, as in xESMF.
        """
        if isinstance(data, xr.Dataset):
            names = [
                v for v in data.data_vars if set(self.dims_in) <= set(data[v].dims)
            ]
            if not names:
                raise ValueError(
                    f"No variable in the dataset has the source dimensions "
                    f"{self.dims_in}. Its dimensions are {dict(data.sizes)}."
                )
            return xr.Dataset(
                {v: self(data[v], keep_attrs) for v in names},
                attrs=data.attrs if keep_attrs else {},
            )

        sizes = tuple(data.sizes.get(dim) for dim in self.dims_in)
        if sizes != self.shape_in:
            raise ValueError(
                f"{data.name or 'data'} has dimensions {dict(data.sizes)}; this regridder "
                f"takes a source of shape {self.shape_in} on {self.dims_in}."
            )
        tmp = tuple(f"__regrid_out_{i}" for i in range(len(self.dims_out)))
        out = xr.apply_ufunc(
            self._regrid_array,
            data,
            input_core_dims=[list(self.dims_in)],
            output_core_dims=[list(tmp)],
            dask="parallelized",
            output_dtypes=[np.result_type(data.dtype, np.float64)],
            dask_gufunc_kwargs={
                "output_sizes": dict(zip(tmp, self.shape_out)),
                "allow_rechunk": True,
            },
            keep_attrs=keep_attrs,
        )
        out = out.rename(dict(zip(tmp, self.dims_out))).assign_coords(self.coords_out)
        out.attrs["regrid_method"] = self.method
        return out

    def to_netcdf(self, path):
        """Write the weights in xESMF's format: ``S``, ``col``, ``row`` (1-based)."""
        coo = self.weights.tocoo()
        xr.Dataset(
            {
                "S": ("n_s", coo.data),
                "col": ("n_s", coo.col + 1),
                "row": ("n_s", coo.row + 1),
            },
            attrs={"regrid_method": self.method},
        ).to_netcdf(path)
        print(f"Regridding weights written to {path}")

    def _regrid_array(self, x):
        """The weights applied to a numpy array whose last dimensions are the source's."""
        lead = x.shape[: x.ndim - len(self.shape_in)]
        y = (self.weights @ x.reshape(-1, int(np.prod(self.shape_in))).T).T
        return y.reshape(*lead, *self.shape_out)


def _horizontal_dims(ds, which, locstream):
    """The horizontal dimensions of ``ds``, chosen as xESMF chooses them."""
    if "lon" in ds.variables and "lat" in ds.variables:
        lon, lat = ds["lon"], ds["lat"]
    else:
        try:
            lon, lat = ds.cf["longitude"], ds.cf["latitude"]
        except KeyError:
            raise ValueError(
                f"{which} needs longitude and latitude: variables named lon and lat, or "
                f"CF attributes (units degrees_east / degrees_north). It has "
                f"{list(ds.variables)}."
            ) from None
    if lat.ndim == 2 or locstream:
        return lat.dims
    return (lat.dims[0], lon.dims[0])


def _read_weights(ds, shape, source):
    """The weights matrix from an xESMF-format Dataset, checked against the grids."""
    name = source if isinstance(source, (str, Path)) else "Dataset"
    if not {"S", "col", "row"} <= set(ds.variables):
        raise ValueError(
            f"Weights {name} need variables S, col and row (xESMF's format); found "
            f"{list(ds.variables)}."
        )
    row, col = ds["row"].values - 1, ds["col"].values - 1
    if row.max(initial=-1) >= shape[0] or col.max(initial=-1) >= shape[1]:
        raise ValueError(
            f"Weights {name} index up to {row.max() + 1} destination and {col.max() + 1} "
            f"source points, but the grids have {shape[0]} and {shape[1]}. They were built "
            "for other grids: delete the file to rebuild it."
        )
    return sparse.csr_matrix((ds["S"].values, (row, col)), shape=shape)


def _nan_for_unmapped(matrix):
    """Drop zero weights and give each empty row one NaN, as xESMF's add_nans_to_weights."""
    matrix = matrix.copy()
    matrix.eliminate_zeros()
    empty = np.flatnonzero(np.diff(matrix.indptr) == 0)
    coo = matrix.tocoo()
    return sparse.csr_matrix(
        (
            np.concatenate([coo.data, np.full(empty.size, np.nan)]),
            (np.concatenate([coo.row, empty]), np.concatenate([coo.col, 0 * empty])),
        ),
        shape=matrix.shape,
    )
