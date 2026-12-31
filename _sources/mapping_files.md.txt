# Generate Mapping Files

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

`generate_ESMF_map_via_esmpy` does the same via `ESMPy` directly, which can
be preferable in MPI/HPC contexts.
