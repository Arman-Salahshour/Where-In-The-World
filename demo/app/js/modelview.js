// The model's view (information only, no points):
//  left:  the hill map of the model's guesses, with your pin, the right place and the model's
//         best guess; "Close-up" (precomputed zoom picture) or "Whole world".
//  right: the photo as the model saw it, with the attribution heatmap (Shapley: which parts
//         pushed the model towards its guess) and the clue boxes found by Grounding DINO.

import { createMap, fitWorld, makePin, makeTruth } from "./pinmap.js";

const L = window.L;

const box = document.getElementById("model-view");
const photo = document.getElementById("mv-photo");
const heatButton = document.getElementById("toggle-heat");
const boxesButton = document.getElementById("toggle-boxes");
const hillsSwitch = document.getElementById("hills-switch");

let map = null; // made the first time the view is shown (a hidden map has no size)
let layers = null;
let entry = null;
let guess = null;
let palettes = {};
let hills = "zoom"; // which hill picture is shown: "zoom" or "world"

/** Wire up the switches once. `allPalettes` is rounds.palettes (name -> colours). */
export function setUpModelView(allPalettes) {
  palettes = allPalettes;
  heatButton.addEventListener("click", () => toggle(heatButton, "no-heat"));
  boxesButton.addEventListener("click", () => toggle(boxesButton, "no-boxes"));
  for (const button of hillsSwitch.querySelectorAll("button")) {
    button.addEventListener("click", () => {
      hills = button.dataset.hills;
      drawMap();
    });
  }
}

/** Show the view for this image; `yourGuess` is {lat, lon} or null (no pin). */
export async function showModelView(thisEntry, yourGuess) {
  entry = thisEntry;
  guess = yourGuess;
  hills = "zoom";
  box.hidden = false;

  // the photo with heatmap and boxes, both switched on
  document.getElementById("mv-img").src = entry.image;
  const heat = document.getElementById("mv-heat");
  heat.hidden = !entry.heat;
  if (entry.heat) heat.src = entry.heat;
  drawBoxes(entry.boxes || []);
  photo.classList.remove("no-heat", "no-boxes");
  heatButton.classList.add("on");
  boxesButton.classList.add("on");

  // the legend shows this image's hill colours
  const colours = palettes[entry.palette] || ["#ffe29a", "#a4245f"];
  document.querySelector(".dot-hills").style.background =
    `linear-gradient(90deg, ${colours.join(", ")})`;

  if (!map) {
    map = await createMap("mv-map");
    // the hills get their own layer: above the countries (400), below the markers (600)
    map.createPane("hills").style.zIndex = 450;
    layers = L.layerGroup().addTo(map);
    window.__mvMap = map; // for the automatic browser test
  }
  drawMap();
}

export function hideModelView() {
  box.hidden = true;
}

function toggle(button, offClass) {
  const off = photo.classList.toggle(offClass);
  button.classList.toggle("on", !off);
}

// The hills picture is a plain lat/lon image, so it goes on the map at its extent.
function drawMap() {
  for (const b of hillsSwitch.querySelectorAll("button")) {
    b.classList.toggle("on", b.dataset.hills === hills);
  }
  const picture = hills === "zoom" ? entry.zoom : entry.hills;
  const [lon0, lon1, lat0, lat1] = picture.extent;
  const bounds = L.latLngBounds([lat0, lon0], [lat1, lon1]);

  fitWorld(map);
  map.setMaxZoom(map.getMinZoom() + 8); // the close-up of a small country needs more zoom
  layers.clearLayers();
  // a little see-through, so the countries below the hills still show
  L.imageOverlay(picture.path, bounds, { pane: "hills", interactive: false, opacity: 0.8 }).addTo(layers);
  document.getElementById("mv-map").classList.toggle("world", hills === "world");
  makeTruth([entry.lat, entry.lon]).addTo(layers);
  modelMark([entry.model_guess.lat, entry.model_guess.lon]).addTo(layers);
  if (guess) makePin([guess.lat, guess.lon], false).addTo(layers);

  if (hills === "zoom") map.fitBounds(bounds, { animate: false });
}

function modelMark(latlng) {
  const icon = L.divIcon({ className: "", html: '<div class="model-mark"></div>', iconSize: [0, 0] });
  return L.marker(latlng, { icon, interactive: false, keyboard: false });
}

// The boxes are relative (0..1) to the square photo, so they are placed in percent.
function drawBoxes(boxes) {
  const layer = document.getElementById("mv-boxes");
  layer.replaceChildren();
  for (const b of boxes) {
    const div = document.createElement("div");
    div.className = b.y < 0.07 ? "clue below" : "clue"; // keep the label inside the photo
    div.style.left = `${100 * b.x}%`;
    div.style.top = `${100 * b.y}%`;
    div.style.width = `${100 * b.w}%`;
    div.style.height = `${100 * b.h}%`;
    const label = document.createElement("span");
    label.textContent = b.label.replaceAll("_", " ");
    div.append(label);
    layer.append(div);
  }
}
