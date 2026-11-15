// The offline world map: country borders from Natural Earth on a plain lat/lon plane.
//
// We use Leaflet's CRS.Simple: a point (lat, lon) is drawn at y = lat, x = lon, a linear
// mapping. The precomputed hill pictures use the same mapping, so they fit with imageOverlay.

const L = window.L;

export const WORLD = L.latLngBounds([-60, -180], [85, 180]); // no Antarctica

let countries = null; // the GeoJSON, loaded once and shared by every map

async function loadCountries() {
  if (!countries) {
    const response = await fetch("vendor/countries.geojson");
    countries = await response.json();
  }
  return countries;
}

/** A Leaflet map in the element with this id, showing the whole world. */
export async function createMap(elementId) {
  const map = L.map(elementId, {
    crs: L.CRS.Simple,
    attributionControl: false,
    zoomControl: false,
    zoomSnap: 0, // any zoom, so the world fills the map exactly
    zoomDelta: 0.5,
    wheelPxPerZoomLevel: 90,
    maxBounds: WORLD.pad(0.05),
    maxBoundsViscosity: 1.0,
    doubleClickZoom: false, // a double click sets the pin twice, it should not zoom too
    inertia: false,
  });
  L.geoJSON(await loadCountries(), {
    interactive: false,
    style: {
      color: getCss("--border"),
      weight: 0.8,
      fillColor: getCss("--land"),
      fillOpacity: 1,
    },
  }).addTo(map);
  fitWorld(map);
  return map;
}

/** Show the whole world, as large as it fits. */
export function fitWorld(map) {
  map.invalidateSize();
  map.fitBounds(WORLD, { animate: false });
  map.setMinZoom(map.getZoom());
  map.setMaxZoom(map.getZoom() + 6);
}

/** A yellow pin (a Leaflet marker; it can be dragged unless draggable is false). */
export function makePin(latlng, draggable = true) {
  const icon = L.divIcon({ className: "", html: '<div class="pin"></div>', iconSize: [0, 0] });
  return L.marker(latlng, { icon, draggable, interactive: draggable, keyboard: false });
}

function getCss(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

/** The right place: a white dot with a green ring (not draggable). */
export function makeTruth(latlng) {
  const icon = L.divIcon({ className: "", html: '<div class="truth"></div>', iconSize: [0, 0] });
  return L.marker(latlng, { icon, interactive: false, keyboard: false });
}

/**
 * A dashed line from a to b ({lat, lon}). The map is flat, so a line that would be shorter
 * across the date line (lon 180) is drawn as two pieces, one leaving each side of the map.
 */
export function makeLine(a, b, options = {}) {
  const style = { color: "#ffffff", weight: 3, dashArray: "8 8", opacity: 0.9, interactive: false, ...options };
  let lonB = b.lon;
  if (lonB - a.lon > 180) lonB -= 360;
  if (lonB - a.lon < -180) lonB += 360;
  if (lonB === b.lon) return L.polyline([[a.lat, a.lon], [b.lat, b.lon]], style);
  // where the line meets the edge: straight-line interpolation on the flat map
  const edge = lonB < a.lon ? -180 : 180;
  const t = (edge - a.lon) / (lonB - a.lon);
  const latEdge = a.lat + t * (b.lat - a.lat);
  return L.polyline(
    [
      [[a.lat, a.lon], [latEdge, edge]],
      [[latEdge, -edge], [b.lat, b.lon]],
    ],
    style,
  );
}

/** The model's top guess: a teal dot with a white border. */
export function makeModelMark(latlng) {
  const icon = L.divIcon({ className: "", html: '<div class="model-mark"></div>', iconSize: [0, 0] });
  return L.marker(latlng, { icon, interactive: false, keyboard: false });
}
