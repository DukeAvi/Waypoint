// Waypoint UI. Talks to the API only; it never receives reference routes, only the
// aggregate accuracy the server computes after prediction.
(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const TIMEOUT = { health: 8000, trips: 15000, predict: 90000 };
  const state = {
    apiBase: "", trips: [], filter: "", selected: null, cursor: -1,
    result: null, lastAction: null, runSeq: 0, connSeq: 0, controller: null,
  };

  // small helpers
  const el = (tag, cls, text) => {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text;
    return e;
  };
  const has = (v) => v !== null && v !== undefined && !Number.isNaN(v);
  const pct = (v) => (has(v) ? `${(100 * v).toFixed(1)}%` : "n/a");
  const num = (v, d = 3) => (has(v) ? Number(v).toFixed(d) : "n/a");
  const int = (v) => (has(v) ? Number(v).toLocaleString() : "n/a");
  const cssVar = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const store = {
    get: (k) => { try { return localStorage.getItem(k); } catch (_) { return null; } },
    set: (k, v) => { try { localStorage.setItem(k, v); } catch (_) { /* private mode */ } },
  };

  // API
  function initialApiBase() {
    const fromQuery = new URLSearchParams(location.search).get("api");
    if (fromQuery) return fromQuery;
    const stored = store.get("waypoint.apiBase");
    if (stored) return stored;
    const configured = (window.WAYPOINT_CONFIG || {}).apiBase;
    if (configured) return configured;
    if (location.protocol.startsWith("http") && location.pathname.startsWith("/ui")) {
      return location.origin; // served by the API itself
    }
    return "http://localhost:8000";
  }
  const normalise = (base) => base.trim().replace(/\/+$/, "");

  async function api(path, { timeout, signal, ...options } = {}) {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort("timeout"), timeout || 15000);
    const onOuterAbort = () => ctrl.abort("cancelled");
    if (signal) signal.addEventListener("abort", onOuterAbort, { once: true });
    let response;
    try {
      response = await fetch(state.apiBase + path, {
        ...options, signal: ctrl.signal,
        headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      });
    } catch (err) {
      if (ctrl.signal.aborted && ctrl.signal.reason === "cancelled") throw Object.assign(new Error("cancelled"), { cancelled: true });
      if (ctrl.signal.aborted) throw new Error(`The server at ${state.apiBase} did not answer within ${Math.round((timeout || 15000) / 1000)} s.`);
      throw new Error(`Cannot reach ${state.apiBase}. Check the address, that the server is running, and the firewall.`);
    } finally {
      clearTimeout(timer);
      if (signal) signal.removeEventListener("abort", onOuterAbort);
    }
    let body = null;
    try { body = await response.json(); } catch (_) { /* non-JSON error page */ }
    if (!response.ok) {
      const msg = body && body.error ? `${body.error.code}: ${body.error.message}` : `HTTP ${response.status}`;
      throw new Error(msg);
    }
    return body;
  }

  // map
  const map = L.map("map", { preferCanvas: true, zoomControl: true, attributionControl: true }).setView([20, 0], 2);
  map.attributionControl.setPrefix('<a href="https://leafletjs.com">Leaflet</a>');
  const renderer = L.canvas({ padding: 0.3 });
  const basemap = L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
    maxZoom: 19, attribution: "&copy; OpenStreetMap contributors",
  });
  const layers = {
    basemap,
    network: L.layerGroup(),
    gps: L.layerGroup(),
    route: L.layerGroup(),
    ends: L.layerGroup(),
  };
  ["basemap", "network", "route", "gps", "ends"].forEach((k) => layers[k].addTo(map));

  // Offline: if tiles fail and none ever loaded, drop the basemap quietly.
  let tilesLoaded = 0, tileErrors = 0;
  basemap.on("tileload", () => { tilesLoaded += 1; });
  basemap.on("tileerror", () => {
    tileErrors += 1;
    if (tilesLoaded === 0 && tileErrors >= 4 && map.hasLayer(basemap)) {
      map.removeLayer(basemap);
      const box = document.querySelector('.legend input[data-layer="basemap"]');
      if (box) { box.checked = false; box.closest("label").classList.add("off"); box.closest("label").title = "Map tiles could not be loaded (offline?)"; }
    }
  });

  const legend = L.control({ position: "bottomleft" });
  legend.onAdd = () => {
    const div = L.DomUtil.create("div", "legend");
    const rows = [
      ["route", "Predicted route", "sw", "--route"],
      ["gps", "GPS fixes", "sw pt", "--gps"],
      ["network", "Nearby roads", "sw", "--network"],
      ["basemap", "Base map", null, null],
    ];
    rows.forEach(([key, label, sw, colorVar]) => {
      const row = el("label");
      const box = el("input");
      box.type = "checkbox"; box.checked = true; box.dataset.layer = key;
      box.addEventListener("change", () => {
        if (box.checked) layers[key].addTo(map); else map.removeLayer(layers[key]);
        if (key === "route") { if (box.checked) layers.ends.addTo(map); else map.removeLayer(layers.ends); }
        row.classList.toggle("off", !box.checked);
        if (box.checked && state.result && key !== "basemap") draw(state.result, false);
      });
      row.appendChild(box);
      if (sw) { const s = el("span", sw); s.dataset.color = colorVar; row.appendChild(s); }
      row.appendChild(document.createTextNode(label));
      div.appendChild(row);
    });
    L.DomEvent.disableClickPropagation(div);
    return div;
  };
  legend.addTo(map);

  function paintLegend() {
    document.querySelectorAll(".legend [data-color]").forEach((s) => { s.style.background = cssVar(s.dataset.color); });
  }

  const toLatLng = (c) => [c[1], c[0]]; // GeoJSON is [lon, lat]; Leaflet wants [lat, lon]

  function clearMap() {
    ["network", "gps", "route", "ends"].forEach((k) => layers[k].clearLayers());
  }

  // GPS fixes sit on top of the route. Fixes closer than a few pixels to the last one drawn
  // are skipped at the current zoom, so the route stays visible between them when zoomed
  // out and every fix shows when zoomed in.
  function drawGps(result) {
    layers.gps.clearLayers();
    const coords = (result.gps && result.gps.coordinates) || [];
    const color = cssVar("--gps");
    const minPx = 5;
    let last = null;
    coords.forEach((c, i) => {
      const ll = toLatLng(c);
      const p = map.latLngToLayerPoint(ll);
      if (last && i !== coords.length - 1 && Math.abs(p.x - last.x) < minPx && Math.abs(p.y - last.y) < minPx) return;
      last = p;
      L.circleMarker(ll, {
        renderer, radius: 1.8, stroke: false, fillColor: color, fillOpacity: 0.75, interactive: false,
      }).addTo(layers.gps);
    });
  }
  map.on("zoomend", () => {
    if (!state.result) return;
    drawGps(state.result);
    layers.ends.eachLayer((m) => m.bringToFront());
  });

  function draw(result, fit) {
    clearMap();
    const c = { route: cssVar("--route"), casing: cssVar("--route-casing"), gps: cssVar("--gps"), network: cssVar("--network") };
    const net = (result.network && result.network.coordinates) || [];
    if (net.length) {
      L.polyline(net.map((seg) => seg.map(toLatLng)), {
        renderer, color: c.network, weight: 1.2, opacity: 0.9, interactive: false,
      }).addTo(layers.network);
    }

    // Drawing order on the shared canvas: roads, route, then GPS fixes on top so they stay
    // visible at full-trip zoom, then the start and end markers.
    const coords = (result.gps && result.gps.coordinates) || [];
    const segs = ((result.route && result.route.features) || []).map((f) => f.geometry.coordinates.map(toLatLng));
    if (segs.length) {
      L.polyline(segs, { renderer, color: c.casing, weight: 6, opacity: 0.7, interactive: false, lineJoin: "round" }).addTo(layers.route);
      L.polyline(segs, { renderer, color: c.route, weight: 3, opacity: 0.85, lineJoin: "round" })
        .bindTooltip(`${segs.length} route segment${segs.length === 1 ? "" : "s"}`, { sticky: true })
        .addTo(layers.route);
    }

    if (fit && coords.length) map.fitBounds(L.latLngBounds(coords.map(toLatLng)), { padding: [28, 28] });
    drawGps(result);

    if (coords.length) {
      const first = toLatLng(coords[0]), last = toLatLng(coords[coords.length - 1]);
      L.circleMarker(first, { renderer, radius: 5, color: c.route, weight: 2, fillColor: c.casing, fillOpacity: 1 })
        .bindTooltip("Start").addTo(layers.ends);
      L.circleMarker(last, { renderer, radius: 5, color: c.casing, weight: 2, fillColor: c.route, fillOpacity: 1 })
        .bindTooltip("End").addTo(layers.ends);
    }
  }

  // theme
  function applyTheme(theme) {
    document.documentElement.dataset.theme = theme;
    $("theme-toggle").setAttribute("aria-label", theme === "dark" ? "Switch to light theme" : "Switch to dark theme");
    paintLegend();
    if (state.result) draw(state.result, false);
  }
  $("theme-toggle").addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    store.set("waypoint.theme", next);
    applyTheme(next);
  });

  // panel
  function setConn(kind, text) {
    const b = $("conn-toggle");
    b.className = `conn ${kind}`;
    $("conn-label").textContent = text;
    b.title = state.apiBase ? `API: ${state.apiBase} (click to change)` : "Set the API address";
  }

  function showError(message, retry) {
    $("error-text").textContent = message || "";
    $("error-box").hidden = !message;
    $("retry-btn").hidden = !retry;
    state.lastAction = retry || null;
  }

  function setBusy(busy, text) {
    $("progress").hidden = !busy;
    $("map-status").hidden = !busy;
    $("map-status").textContent = text || "";
  }

  function visibleTrips() {
    const f = state.filter.toLowerCase();
    return f ? state.trips.filter((t) => t.trip_id.toLowerCase().includes(f)) : state.trips;
  }

  function renderTrips() {
    const list = $("trip-list");
    const trips = visibleTrips();
    list.replaceChildren();
    $("trip-count").textContent = state.trips.length ? String(state.trips.length) : "";
    trips.forEach((t, i) => {
      const li = el("li", "trip");
      li.id = `trip-${t.trip_id}`;
      li.setAttribute("role", "option");
      li.setAttribute("aria-selected", String(t.trip_id === state.selected));
      if (i === state.cursor) li.classList.add("cursor");
      li.append(el("span", "id", t.trip_id),
        el("span", "meta", `${int(t.fixes)} fixes · ${Math.round(t.duration_s / 60)} min`));
      li.addEventListener("click", () => { state.cursor = i; selectTrip(t.trip_id); });
      list.appendChild(li);
    });
    const empty = $("trip-empty");
    if (state.trips.length && !trips.length) { empty.textContent = "No trip matches that filter."; empty.hidden = false; }
    else if (!state.trips.length && state.apiBase && $("conn-toggle").classList.contains("ok")) { empty.textContent = "The server has no trips in its data folder."; empty.hidden = false; }
    else if (state.trips.length) empty.hidden = true;
    if (state.selected) list.setAttribute("aria-activedescendant", `trip-${state.selected}`);
    $("hint").hidden = !state.trips.length || !!state.result;
  }

  function clearResult() {
    state.result = null;
    $("result").hidden = true;
    $("hint").hidden = !state.trips.length;
    clearMap();
  }

  function renderMetrics(r) {
    const m = r.metrics;
    $("result").hidden = false;
    $("hint").hidden = true;
    $("result-trip").textContent = r.trip_id;
    $("m-acc").textContent = m.reference_available ? pct(m.pointwise_accuracy) : "–";

    const delta = $("m-delta");
    if (has(m.pointwise_accuracy) && has(m.classifier_only_accuracy)) {
      const pts = 100 * (m.pointwise_accuracy - m.classifier_only_accuracy);
      delta.textContent = `${pts >= 0 ? "+" : "−"}${Math.abs(pts).toFixed(1)} pts vs classifier alone (${pct(m.classifier_only_accuracy)})`;
      delta.classList.toggle("neg", pts < 0);
    } else {
      delta.textContent = "";
    }

    const bar = (id, v) => { $(id).style.width = has(v) ? `${Math.max(0, Math.min(1, v)) * 100}%` : "0"; };
    $("m-cont").textContent = pct(m.route_continuity); bar("b-cont", m.route_continuity);
    $("m-f1").textContent = num(m.route_f1); bar("b-f1", m.route_f1);

    const events = Object.entries(r.decoder_events || {}).map(([k, v]) => `${k.replace(/_/g, " ")} ${v}`).join(", ") || "none";
    const time = r.timings_ms ? Math.round((r.timings_ms.total || 0) + (r.timings_ms.scoring || 0)) : null;
    const rows = [
      ["GPS fixes", int(r.fixes)],
      ["Fixes scored", int(m.scored_fixes)],
      ["Accuracy over all fixes", pct(m.pointwise_accuracy_all_fixes)],
      ["Continuity, classifier alone", pct(m.classifier_only_continuity)],
      ["Route precision / recall", `${num(m.route_precision)} / ${num(m.route_recall)}`],
      ["Route edit similarity", num(m.route_edit_similarity)],
      ["Unmatched fixes", int(m.unmatched_fixes)],
      ["Road candidates scored", int(r.candidates)],
      ["Decoder events", events],
      ["Model", r.model ? `${r.model.name} (${r.model.params_source})` : "n/a"],
      ["Server time", has(time) ? `${time.toLocaleString()} ms` : "n/a"],
    ];
    const body = $("m-details");
    body.replaceChildren(...rows.map(([k, v]) => {
      const tr = el("tr");
      tr.append(el("td", "", k), el("td", "", String(v)));
      return tr;
    }));
    $("m-note").textContent = m.reference_available
      ? (m.note || "")
      : "The server has no reference route for this trip, so it cannot score accuracy.";
  }

  // actions
  function selectTrip(id) {
    if (!id) return;
    state.selected = id;
    renderTrips();
    const t = state.trips.find((x) => x.trip_id === id);
    clearResult();
    if (t && t.center) map.setView(t.center, 13);
    const url = new URL(location.href);
    url.searchParams.set("trip", id);
    history.replaceState(null, "", url);
    run(id);
  }

  async function run(id) {
    if (state.controller) state.controller.abort();
    const ctrl = new AbortController();
    state.controller = ctrl;
    const seq = ++state.runSeq;
    showError("");
    setBusy(true, `Matching trip ${id}…`);
    try {
      const result = await api("/predict", {
        method: "POST", body: JSON.stringify({ trip_id: id }), timeout: TIMEOUT.predict, signal: ctrl.signal,
      });
      if (seq !== state.runSeq) return; // a newer run started
      state.result = result;
      draw(result, true);
      renderMetrics(result);
    } catch (err) {
      if (err.cancelled || seq !== state.runSeq) return;
      showError(`Prediction for ${id} failed. ${err.message}`, () => run(id));
    } finally {
      if (seq === state.runSeq) { setBusy(false); state.controller = null; }
    }
  }

  async function connect(base) {
    state.apiBase = normalise(base);
    $("api-base").value = state.apiBase;
    store.set("waypoint.apiBase", state.apiBase);
    const seq = ++state.connSeq;
    setConn("busy", "connecting…");
    showError("");
    $("trip-empty").textContent = "Connecting…"; $("trip-empty").hidden = false;
    try {
      const health = await api("/health", { timeout: TIMEOUT.health });
      const trips = (await api("/trips", { timeout: TIMEOUT.trips })).trips || [];
      if (seq !== state.connSeq) return;
      let host = state.apiBase;
      try { host = new URL(state.apiBase).host; } catch (_) { /* keep as typed */ }
      setConn("ok", `${host} · ${health.trips_loaded} trips`);
      state.trips = trips;
      $("api-form").hidden = true; $("conn-toggle").setAttribute("aria-expanded", "false");
      if (!trips.some((t) => t.trip_id === state.selected)) { state.selected = null; clearResult(); }
      renderTrips();
      const wanted = new URLSearchParams(location.search).get("trip");
      if (!state.selected && wanted && trips.some((t) => t.trip_id === wanted)) selectTrip(wanted);
    } catch (err) {
      if (seq !== state.connSeq) return;
      setConn("bad", "not connected");
      state.trips = [];
      renderTrips();
      $("trip-empty").textContent = "Connect to an API to see its trips.";
      $("trip-empty").hidden = false;
      $("api-form").hidden = false; $("conn-toggle").setAttribute("aria-expanded", "true");
      showError(err.message, () => connect(state.apiBase));
    }
  }

  // wiring
  $("conn-toggle").addEventListener("click", () => {
    const form = $("api-form");
    form.hidden = !form.hidden;
    $("conn-toggle").setAttribute("aria-expanded", String(!form.hidden));
    if (!form.hidden) $("api-base").focus();
  });
  $("api-form").addEventListener("submit", (e) => { e.preventDefault(); connect($("api-base").value); });
  $("retry-btn").addEventListener("click", () => { if (state.lastAction) state.lastAction(); });
  $("trip-filter").addEventListener("input", (e) => { state.filter = e.target.value; state.cursor = -1; renderTrips(); });

  // Arrow keys move through the list from the filter box or the list; Enter runs.
  function onListKey(e) {
    const trips = visibleTrips();
    if (!trips.length) return;
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      const cur = state.cursor >= 0 ? state.cursor : trips.findIndex((t) => t.trip_id === state.selected);
      state.cursor = Math.max(0, Math.min(trips.length - 1, cur + (e.key === "ArrowDown" ? 1 : -1)));
      renderTrips();
      const li = $(`trip-${trips[state.cursor].trip_id}`);
      if (li) li.scrollIntoView({ block: "nearest" });
    } else if (e.key === "Enter" && state.cursor >= 0) {
      e.preventDefault();
      selectTrip(trips[state.cursor].trip_id);
    }
  }
  $("trip-filter").addEventListener("keydown", onListKey);
  $("trip-list").tabIndex = 0;
  $("trip-list").addEventListener("keydown", onListKey);

  applyTheme(document.documentElement.dataset.theme || "light");
  connect(initialApiBase());
})();
