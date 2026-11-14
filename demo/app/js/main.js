// Milestone 1: load the data, show one photo and the pin map, set a pin on click.
// Open with ?id=<image id> to see a given image, otherwise a random one is shown.

import { loadRounds } from "./data.js";
import { createMap, fitWorld, makePin } from "./pinmap.js";
import { PhotoViewer } from "./photo.js";

const panel = document.getElementById("guess-panel");
const guessButton = document.getElementById("guess");

let map = null;
let pin = null;
let locked = false; // the map stays big after a click/tap, until the pointer leaves it

async function start() {
  const rounds = await loadRounds();
  const wanted = new URLSearchParams(location.search).get("id");
  const entry =
    rounds.images.find((e) => e.id === wanted) ||
    rounds.images[Math.floor(Math.random() * rounds.images.length)];

  new PhotoViewer(document.getElementById("photo")).show(entry.image);
  map = await createMap("map");
  window.__map = map; // for the automatic browser test
  setUpPanel();
  map.on("click", (e) => placePin(e.latlng));
  console.log("showing", entry.id, entry.country_name); // for us, not on screen
}

/** Put the pin at a place, or move it there. */
function placePin(latlng) {
  if (!panel.classList.contains("big")) {
    // a tap on the small map (touch, no hover) only opens it
    grow(true);
    return;
  }
  if (pin) {
    pin.setLatLng(latlng);
  } else {
    pin = makePin(latlng).addTo(map);
    window.__pin = pin;
  }
  guessButton.disabled = false;
  guessButton.textContent = "Guess";
}

// The map grows when the mouse is over it, and after a click or tap.
function setUpPanel() {
  panel.addEventListener("mouseenter", () => grow(false));
  panel.addEventListener("mouseleave", () => {
    locked = false;
    shrink();
  });
  // a tap on the photo closes a map that was opened by a tap
  document.getElementById("photo").addEventListener("pointerdown", () => {
    if (locked) {
      locked = false;
      shrink();
    }
  });
  panel.addEventListener("transitionend", (e) => {
    if (e.propertyName === "width") map.invalidateSize({ pan: false });
  });
}

function grow(lock) {
  locked = locked || lock;
  if (panel.classList.contains("big")) return;
  const center = map.getCenter();
  const zoom = map.getZoom();
  panel.classList.add("big");
  // keep the same part of the world in view while the map grows
  setTimeout(() => {
    fitWorld(map);
    if (zoom > map.getMinZoom()) map.setView(center, zoom + 1, { animate: false });
  }, 260);
}

function shrink() {
  if (locked || !panel.classList.contains("big")) return;
  panel.classList.remove("big");
  setTimeout(() => fitWorld(map), 260);
}

start().catch((err) => {
  const box = document.getElementById("error");
  box.textContent = err.message;
  box.hidden = false;
  console.error(err);
});
