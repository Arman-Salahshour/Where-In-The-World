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
    zoomSnap: 0.25,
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

/** A round yellow pin (a Leaflet marker that can be dragged). */
export function makePin(latlng) {
  const icon = L.divIcon({ className: "", html: '<div class="pin"></div>', iconSize: [0, 0] });
  return L.marker(latlng, { icon, draggable: true, keyboard: false });
}

function getCss(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}
