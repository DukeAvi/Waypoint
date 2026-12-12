"""Folium maps: GPS fixes, road network, reference route and predicted route."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import folium
import numpy as np
from branca.element import MacroElement, Template

from waypoint.context import TripContext

COLORS = {
    "gps": "#2563eb",
    "network": "#9ca3af",
    "reference": "#16a34a",
    "predicted": "#ea580c",
    "classifier": "#9333ea",
    "error": "#dc2626",
}


def chain_arcs(arcs: Sequence[int], arc_from: np.ndarray, arc_to: np.ndarray) -> list[list[int]]:
    """Split an arc sequence into runs of connected arcs (node lists).

    Consecutive repeats are collapsed. A new run starts wherever arc i does
    not end where arc i+1 begins, so no straight line is ever drawn across a
    gap in the network.
    """
    runs: list[list[int]] = []
    prev = None
    for a in arcs:
        a = int(a)
        if a < 0:
            prev = None
            continue
        if a == prev:
            continue
        if prev is not None and runs and arc_to[prev] == arc_from[a]:
            runs[-1].append(int(arc_to[a]))
        else:
            runs.append([int(arc_from[a]), int(arc_to[a])])
        prev = a
    return runs


@dataclass
class Layer:
    name: str
    color: str
    arcs: Sequence[int]
    weight: float = 5.0
    opacity: float = 0.85
    dash: str | None = None
    show: bool = True


@dataclass
class PointLayer:
    name: str
    color: str
    index: np.ndarray  # observation indices
    radius: float = 4.0
    show: bool = True
    tooltips: list[str] | None = None


@dataclass
class MapSpec:
    title: str
    line_layers: list[Layer] = field(default_factory=list)
    point_layers: list[PointLayer] = field(default_factory=list)
    network_radius_m: float = 120.0
    show_gps: bool = True
    bounds: tuple[tuple[float, float], tuple[float, float]] | None = None  # (lat, lon) corners
    collapse_controls: bool = False
    gps_index: np.ndarray | None = None  # draw only these fixes


_LEGEND = """
{% macro html(this, kwargs) %}
<div style="position: fixed; bottom: 24px; left: 24px; z-index: 9999;
     background: white; padding: 10px 14px; border: 1px solid #d1d5db;
     border-radius: 6px; font: 13px/1.5 system-ui, sans-serif; color: #111827;
     box-shadow: 0 1px 3px rgba(0,0,0,.15);">
  <div style="font-weight: 600; margin-bottom: 4px;">{{ this.title }}</div>
  {% for label, color, kind in this.items %}
  <div><span style="display:inline-block; width:18px; height:{{ '10px; border-radius:50%' if kind == 'point' else '4px' }};
       background:{{ color }}; margin-right:8px; vertical-align:middle;"></span>{{ label }}</div>
  {% endfor %}
</div>
{% endmacro %}
"""


class Legend(MacroElement):
    def __init__(self, title: str, items: list[tuple[str, str, str]]) -> None:
        super().__init__()
        self._name = "Legend"
        self.title = title
        self.items = items
        self._template = Template(_LEGEND)


def nearby_network_arcs(ctx: TripContext, radius_m: float) -> np.ndarray:
    """Arcs within radius of any fix, one per two-way street (twins merged)."""
    step = max(1, ctx.trip.n_obs // 3000)
    hits = ctx.index.arcs_within(ctx.x[::step], ctx.y[::step], radius_m)
    arcs = np.unique(hits.arc)
    twin = ctx.network.twin[arcs]
    keep = (twin < 0) | (arcs < twin) | ~np.isin(twin, arcs)
    return arcs[keep]


def build_map(ctx: TripContext, spec: MapSpec) -> folium.Map:
    trip, net = ctx.trip, ctx.network
    lat, lon = trip.node_lat, trip.node_lon
    m = folium.Map(
        location=[float(np.mean(trip.lat)), float(np.mean(trip.lon))],
        tiles=None,
        control_scale=True,
        prefer_canvas=True,
    )
    folium.TileLayer("OpenStreetMap", name="Basemap (OpenStreetMap)", opacity=0.55).add_to(m)

    legend: list[tuple[str, str, str]] = []
    net_group = folium.FeatureGroup(name="Road network (nearby)", show=True)
    for a in nearby_network_arcs(ctx, spec.network_radius_m):
        f, t = net.arc_from[a], net.arc_to[a]
        folium.PolyLine(
            [(lat[f], lon[f]), (lat[t], lon[t])], color=COLORS["network"], weight=2, opacity=0.6
        ).add_to(net_group)
    net_group.add_to(m)
    legend.append(("Road network", COLORS["network"], "line"))

    # Fixes go under the routes so the lines stay readable.
    if spec.show_gps:
        group = folium.FeatureGroup(name="GPS fixes", show=True)
        idx = np.arange(trip.n_obs) if spec.gps_index is None else np.asarray(spec.gps_index)
        step = max(1, len(idx) // 2500)
        for i in idx[::step]:
            folium.CircleMarker(
                (trip.lat[i], trip.lon[i]),
                radius=1.8,
                color=COLORS["gps"],
                fill=True,
                fill_opacity=0.35,
                weight=0,
                tooltip=f"fix {i}, t={trip.t[i]:.0f}s",
            ).add_to(group)
        group.add_to(m)
        legend.append(
            ("GPS fixes" + (f" (every {step}th)" if step > 1 else ""), COLORS["gps"], "point")
        )

    for layer in spec.line_layers:
        group = folium.FeatureGroup(name=layer.name, show=layer.show)
        for run in chain_arcs(layer.arcs, net.arc_from, net.arc_to):
            folium.PolyLine(
                [(lat[n], lon[n]) for n in run],
                color=layer.color,
                weight=layer.weight,
                opacity=layer.opacity,
                dash_array=layer.dash,
            ).add_to(group)
        group.add_to(m)
        legend.append((layer.name, layer.color, "line"))

    for pl in spec.point_layers:
        group = folium.FeatureGroup(name=pl.name, show=pl.show)
        for j, i in enumerate(pl.index):
            folium.CircleMarker(
                (trip.lat[i], trip.lon[i]),
                radius=pl.radius,
                color=pl.color,
                fill=True,
                fill_opacity=0.9,
                weight=1,
                tooltip=pl.tooltips[j] if pl.tooltips else f"fix {int(i)}",
            ).add_to(group)
        group.add_to(m)
        legend.append((pl.name, pl.color, "point"))

    if spec.gps_index is None:  # start and end only make sense for the whole trip
        folium.Marker(
            (trip.lat[0], trip.lon[0]),
            tooltip="Start",
            icon=folium.Icon(color="green", icon="play"),
        ).add_to(m)
        folium.Marker(
            (trip.lat[-1], trip.lon[-1]), tooltip="End", icon=folium.Icon(color="red", icon="stop")
        ).add_to(m)
    if spec.bounds is not None:
        m.fit_bounds([list(spec.bounds[0]), list(spec.bounds[1])])
    else:
        m.fit_bounds(
            [
                [float(trip.lat.min()), float(trip.lon.min())],
                [float(trip.lat.max()), float(trip.lon.max())],
            ]
        )
    folium.LayerControl(collapsed=spec.collapse_controls).add_to(m)
    m.get_root().add_child(Legend(spec.title, legend))
    return m


def save_map(m: folium.Map, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    m.save(str(path))
    return path


def screenshot(
    html: Path, png: Path, width: int = 1400, height: int = 900, wait_ms: int = 2500
) -> Path:
    """Render a saved map to PNG with a headless browser (Playwright)."""
    from playwright.sync_api import sync_playwright

    png.parent.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        try:
            browser = p.chromium.launch()
        except Exception:  # bundled Chromium missing: fall back to installed Edge/Chrome
            try:
                browser = p.chromium.launch(channel="msedge")
            except Exception:
                browser = p.chromium.launch(channel="chrome")
        page = browser.new_page(viewport={"width": width, "height": height}, device_scale_factor=2)
        page.goto(html.resolve().as_uri())
        page.wait_for_timeout(wait_ms)
        page.screenshot(path=str(png))
        browser.close()
    return png
