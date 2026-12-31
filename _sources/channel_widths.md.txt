# Channel Width Constraints

Some straits and channels are too narrow to be resolved at a given grid
resolution, but still need to permit flow in MOM6. `ChannelWidth` and
`ChannelWidthList` (in `mom6_forge.channel_width`) record effective
channel-width overrides that are applied on top of the bathymetry at runtime,
rather than by editing the depth/mask fields themselves:

```python
from mom6_forge.channel_width import ChannelWidth, ChannelWidthList

channel_widths = ChannelWidthList()
channel_widths.add(
    ChannelWidth(
        component="U_width",
        lon1=-6.50, lon2=-4.75,
        lat1=35.60, lat2=36.30,
        width=12000.0,
        place="Strait of Gibraltar",
    )
)
```

A `ChannelWidthList` can be passed directly to the `Topo` constructor
(`Topo(grid, min_depth=10.0, channel_widths=channel_widths)`) or loaded from
an existing ASCII file (`ChannelWidthList(filepath="channel_widths.txt")`).
Unlike depth/mask edits, channel width constraints are **not** tracked by the
`Topo` version-control history (see {doc}`topo_version_control`) — they must be written out
separately:

```python
topo.channel_widths.write("channel_widths.txt")
```
