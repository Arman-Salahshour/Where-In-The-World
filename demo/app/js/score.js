// Distance and points, the same formulas as the Python code (g07.location.sphere and
// g07.location.metrics.geoscore), so the app and the precompute always agree.

const EARTH_RADIUS_KM = 6371.0088; // mean Earth radius
const SCORE_SCALE_KM = 1492.7; // the GeoGuessr world-map scale
export const MAX_POINTS = 5000;

/** Great-circle distance in km between two {lat, lon} points (haversine formula). */
export function haversineKm(a, b) {
  const rad = Math.PI / 180;
  const dLat = (b.lat - a.lat) * rad;
  const dLon = (b.lon - a.lon) * rad;
  const h =
    Math.sin(dLat / 2) ** 2 +
    Math.cos(a.lat * rad) * Math.cos(b.lat * rad) * Math.sin(dLon / 2) ** 2;
  return 2 * EARTH_RADIUS_KM * Math.asin(Math.min(1, Math.sqrt(h)));
}

/** Points for a distance: 5000 at 0 km, falling off exponentially. */
export function geoscore(km) {
  return MAX_POINTS * Math.exp(-km / SCORE_SCALE_KM);
}

/** A distance as short text, e.g. "8.4 km" or "1,234 km". */
export function formatKm(km) {
  if (km < 10) return `${km.toFixed(1)} km`;
  return `${Math.round(km).toLocaleString("en-US")} km`;
}
