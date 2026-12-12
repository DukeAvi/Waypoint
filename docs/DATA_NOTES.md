# Data notes

Everything below comes from `python -m waypoint eda` (`waypoint/experiments/eda.py`),
which writes `results/eda/summary.json`, `trips.csv` (one row per trip, about 60 columns),
`anomalous_trips.csv` and the figures in `results/eda/`. Numbers between
`<!-- n:... -->` markers are pasted from those files by `scripts/update_docs.py`.

## What a trip is

Each trip is four files with a shared id:

| File | Content | Shape |
|---|---|---|
| `.track` | GPS fixes: longitude, latitude, unix time (s) | float64, one row per fix |
| `.nodes` | road network nodes: longitude, latitude | float64, row index is the node id |
| `.arcs` | directed arcs: from-node, to-node | int64, row index is the arc id |
| `.route` | reference arcs in driving order | int64, far fewer rows than the track |

Every trip comes with its own local network clipped around the drive. Arc ids are local to
the trip, so nothing can be learnt about specific arc ids across trips, and the models
only see geometric and kinematic features.

| | train | student_test |
|---|---|---|
| Trips | <!-- n:train_trips -->80<!-- /n --> | <!-- n:student_test_trips -->10<!-- /n --> |
| GPS fixes | <!-- n:train_fixes -->208,417<!-- /n --> | <!-- n:student_test_fixes -->19,160<!-- /n --> |
| Fixes per trip, min / median / max | <!-- n:train_fixes_min -->361<!-- /n --> / <!-- n:train_fixes_median -->1,529<!-- /n --> / <!-- n:train_fixes_max -->19,313<!-- /n --> | <!-- n:student_test_fixes_min -->262<!-- /n --> / <!-- n:student_test_fixes_median -->1,420<!-- /n --> / <!-- n:student_test_fixes_max -->3,958<!-- /n --> |
| UTM zones | <!-- n:train_epsg_zones -->25<!-- /n --> | <!-- n:student_test_epsg_zones -->9<!-- /n --> |
| Network nodes, median per trip | <!-- n:train_nodes_median -->9,608<!-- /n --> | <!-- n:student_test_nodes_median -->6,596<!-- /n --> |
| Network arcs, median per trip | <!-- n:train_arcs_median -->19,526<!-- /n --> | <!-- n:student_test_arcs_median -->13,145<!-- /n --> |
| Arcs with a reverse twin, median | <!-- n:train_twin_frac -->95%<!-- /n --> | <!-- n:student_test_twin_frac -->93%<!-- /n --> |
| Weakly connected components, median | <!-- n:train_components_median -->20<!-- /n --> | <!-- n:student_test_components_median -->11<!-- /n --> |
| Nodes in largest component, median | <!-- n:train_largest_component -->98.1%<!-- /n --> | <!-- n:student_test_largest_component -->97.1%<!-- /n --> |
| Isolated nodes | <!-- n:train_isolated_nodes -->0<!-- /n --> | <!-- n:student_test_isolated_nodes -->0<!-- /n --> |

## Checks on the raw files

- Types are as expected (`float64` tracks and nodes, `int64` arcs and routes) and no file
  has a NaN, an infinite value or a coordinate out of range.
- Column order is longitude then latitude. Every fix of every trip lies inside the
  bounding box of its own network's nodes, which would fail for most trips if the order
  were swapped.
- Timestamps are strictly increasing in every trip: no duplicates and no reordering was
  needed. `waypoint/io.py` still drops non-finite and out-of-range rows, sorts stably and
  drops duplicate timestamps, and records each action, so a new trip file with those
  problems is cleaned the same way.
- Sampling is 1 Hz for <!-- n:train_dt_1s -->96.5%<!-- /n --> of steps in train and
  <!-- n:student_test_dt_1s -->98.6%<!-- /n --> in student_test. There are
  <!-- n:train_gaps_over_30s -->133<!-- /n --> gaps over 30 s in
  <!-- n:train_trips_gap_over_30s -->28<!-- /n --> training trips; the longest is
  <!-- n:max_gap_h -->42.5<!-- /n --> hours in trip <!-- n:max_gap_trip -->00000090<!-- /n -->,
  so some files hold more than one drive. The decoder restarts its chain after a gap
  (see `docs/METHODOLOGY.md`).
- Implied speeds above 70 m/s occur in <!-- n:trips_with_jumps -->10<!-- /n --> training
  trips; trip <!-- n:jump_trip -->00000013<!-- /n --> has
  <!-- n:jump_count -->95<!-- /n --> of them. These are GPS jumps, not driving. They are
  kept, because the model and decoder have to cope with them at inference time anyway.

![Trip sizes](../results/eda/trip_sizes.png)

![Sampling interval and speed](../results/eda/sampling_and_speed.png)

## Projection

Trips are spread across <!-- n:train_epsg_zones -->25<!-- /n --> UTM zones in both
hemispheres, so there is no single good projected CRS. Each trip is projected to the UTM
zone of its median fix (decision D2). All distances, offsets and bearings are computed in
metres in that projection.

![Geography and connectivity](../results/eda/geography_and_connectivity.png)

## The reference route and how far to trust it

`.route` lists the arcs driven, in order, but does not say which fix was on which arc.
A per-fix label is derived by a monotone alignment (decision D3): each fix gets a route
position, never moving backwards in time, chosen to minimise the summed distance from the
fixes to their arcs.

How well the alignment fits:

| | train | student_test |
|---|---|---|
| Median fix-to-reference-arc distance | <!-- n:train_align_resid_median_m -->5.7<!-- /n --> m | <!-- n:student_test_align_resid_median_m -->5.3<!-- /n --> m |
| 95th percentile | <!-- n:train_align_resid_p95_m -->142.1<!-- /n --> m | <!-- n:student_test_align_resid_p95_m -->16.9<!-- /n --> m |
| Fixes more than 30 m from their reference arc | <!-- n:train_align_far -->12.5%<!-- /n --> | <!-- n:student_test_align_far -->0.8%<!-- /n --> |
| Trips with more than 5% such fixes | <!-- n:train_trips_far_over_5pct -->7<!-- /n --> | <!-- n:student_test_trips_far_over_5pct -->0<!-- /n --> |
| Breaks in the route (consecutive arcs that do not join) | <!-- n:train_route_breaks -->13<!-- /n --> in <!-- n:train_trips_route_breaks -->10<!-- /n --> trips | <!-- n:student_test_route_breaks -->1<!-- /n --> in <!-- n:student_test_trips_route_breaks -->1<!-- /n --> trip |
| Reference arc equals the nearest arc | <!-- n:train_nearest_agree -->50.2%<!-- /n --> | <!-- n:student_test_nearest_agree -->53.9%<!-- /n --> |
| Reference arc is the nearest arc or its reverse twin | <!-- n:train_nearest_street_agree -->78.7%<!-- /n --> | <!-- n:student_test_nearest_street_agree -->89.0%<!-- /n --> |

The large training tail is concentrated in a few trips. In
<!-- n:excluded_trips -->00000033, 00000054<!-- /n --> the route file stops well before the
drive does: only <!-- n:route_cover_00000054 -->11%<!-- /n --> and
<!-- n:route_cover_00000033 -->29%<!-- /n --> of their fixes lie within 30 m of any arc of
the route, in any order. Those two trips are excluded from training and scoring. In the
other trips, a fix more than 30 m from its aligned arc is left out of training and
scoring but kept for inference, so the decoder still has to pass through it.

The last two rows show why a nearest-arc rule is not enough: on
<!-- n:train_trips -->80<!-- /n --> training trips the nearest arc is the reference arc only
about half the time, and most of the rest is the opposite-direction twin of the same
street.

![Reference alignment](../results/eda/reference_alignment.png)

Limits of the reference that remain after filtering:

- the reference is itself the output of some matching process, and nothing in the files
  says how it was produced;
- near intersections, the boundary between two consecutive route arcs is placed by the
  alignment, so a fix a few metres from the junction can carry either label;
- where the route has a break, the alignment assigns the fixes in the gap to the arcs on
  either side.

Scores against the reference should be read with these limits in mind.

## Maps

`waypoint/viz/maps.py` draws every map in the project: GPS fixes, the trip's network
around the drive, the reference route, optional predicted layers, a legend and a layer
switcher.

- `results/eda/maps/eda_typical_00000069.html` (and `.png`): a typical trip.
- `results/eda/maps/eda_worst_reference_00000054.html` (and `.png`): the trip whose route
  file covers the least of the drive.

![Worst reference trip](../results/eda/maps/eda_worst_reference_00000054.png)
