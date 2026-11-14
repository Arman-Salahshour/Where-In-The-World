// One round after another. Look at the photo, pin a guess within 30 s, then see the map
// with the right place, and your points and distance counting up next to the model's.
//
// URL options (for testing): ?id=<image id> starts with that image, ?seconds=<n> sets the timer.

import { loadRounds } from "./data.js";
import { createMap, fitWorld, makeLine, makePin, makeTruth } from "./pinmap.js";
import { PhotoViewer } from "./photo.js";
import { animate, pause, stopCounting } from "./countup.js";
import { hideModelView, setUpModelView, showModelView } from "./modelview.js";
import { formatKm, geoscore, haversineKm, MAX_POINTS } from "./score.js";

const params = new URLSearchParams(location.search);
const ROUND_SECONDS = Number(params.get("seconds")) || 30;

const panel = document.getElementById("guess-panel");
const guessButton = document.getElementById("guess");
const timerBox = document.getElementById("timer");
const timerText = document.getElementById("timer-text");
const timerBar = document.getElementById("timer-bar");
const resultBox = document.getElementById("result");

let rounds = null; // rounds.json
let entry = null; // the image of this round
let viewer = null; // the photo viewer
let map = null; // the small pin map
let pin = null; // the player's pin, or null
let lastGuess = null; // the submitted guess {lat, lon}, or null without a pin
let locked = false; // the map stays big after a click/tap, until the pointer leaves it
let seen = new Set(); // ids shown already; cleared when every image was shown
let deadline = 0; // when the round ends (performance.now() time)
let ticking = false; // is the timer running?

let resultMap = null; // made the first time the result is shown (a hidden map has no size)
let resultLayers = null;

async function start() {
  rounds = await loadRounds();
  viewer = new PhotoViewer(document.getElementById("photo"));
  map = await createMap("map");
  window.__map = map; // for the automatic browser test
  setUpPanel();
  map.on("click", (e) => placePin(e.latlng));
  guessButton.addEventListener("click", submit);
  document.getElementById("next").addEventListener("click", () => startRound(pickImage()));
  document.getElementById("mv-next").addEventListener("click", () => startRound(pickImage()));
  document.getElementById("show-model").addEventListener("click", () => showModelView(entry, lastGuess));
  document.getElementById("mv-back").addEventListener("click", hideModelView);
  setUpModelView(rounds.palettes);

  const wanted = rounds.images.find((e) => e.id === params.get("id"));
  startRound(wanted || pickImage());
}

/** A random image that was not shown yet (all images again once every one was shown). */
function pickImage() {
  let left = rounds.images.filter((e) => !seen.has(e.id));
  if (left.length === 0) {
    seen = new Set(entry ? [entry.id] : []); // start over, but not with the same photo
    left = rounds.images.filter((e) => !seen.has(e.id));
  }
  return left[Math.floor(Math.random() * left.length)];
}

// ---------------------------------------------------------------- the round

function startRound(next) {
  stopCounting(); // the result's animation, if it still runs
  entry = next;
  seen.add(entry.id);
  console.log("showing", entry.id, entry.country_name); // for us, not on screen

  resultBox.hidden = true;
  hideModelView();
  viewer.show(entry.image);
  if (pin) pin.remove();
  pin = null;
  window.__pin = null;
  guessButton.disabled = true;
  guessButton.textContent = "Place a pin";
  locked = false;
  panel.classList.remove("big");
  setTimeout(() => fitWorld(map), 260);

  deadline = performance.now() + ROUND_SECONDS * 1000;
  ticking = true;
  requestAnimationFrame(tick);
}

// The timer: the number counts down whole seconds, the bar shrinks smoothly.
function tick(now) {
  if (!ticking) return;
  const left = Math.max(0, deadline - now) / 1000;
  timerText.textContent = Math.ceil(left);
  timerBar.style.transform = `scaleX(${left / ROUND_SECONDS})`;
  timerBox.classList.toggle("hurry", left <= 10);
  if (left <= 0) {
    submit(); // time is up: the pin counts where it is (no pin = 0 points)
    return;
  }
  requestAnimationFrame(tick);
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

// ---------------------------------------------------------------- the result

/** End the round: score the pin (if there is one) and show the result. */
function submit() {
  if (!ticking) return; // already submitted
  ticking = false;

  const truth = { lat: entry.lat, lon: entry.lon };
  let guess = null;
  let km = null;
  let points = 0;
  if (pin) {
    const p = pin.getLatLng();
    guess = { lat: p.lat, lon: p.lng };
    km = haversineKm(guess, truth);
    points = Math.round(geoscore(km));
  }
  lastGuess = guess;
  showResult(truth, guess, km, points);
}

function showResult(truth, guess, km, points) {
  const place = entry.country_name || "an unknown place";
  document.getElementById("result-text").innerHTML = guess
    ? `The photo was taken in <b>${place}</b>.`
    : `Time is up, and there was no pin. The photo was taken in <b>${place}</b>.`;
  resultBox.hidden = false;
  drawResultMap(truth, guess); // after unhiding, so the map knows its size
  countUp(km, points);
}

const COUNT_MS = 1300; // how long one count-up takes

/** You first, then the model, then who won. Distances and points run up from 0. */
async function countUp(km, points) {
  const you = { points: "you-points", bar: "you-bar", km: "you-km" };
  const model = { points: "model-points", bar: "model-bar", km: "model-km" };
  const verdict = document.getElementById("verdict");
  verdict.className = "verdict";
  for (const side of [you, model]) {
    setText(side.points, "0");
    setBar(side.bar, 0);
    setText(side.km, "");
  }

  if (!(await pause(400))) return; // let the map appear first
  if (km === null) {
    setText(you.km, "no pin");
  } else if (!(await countSide(you, km, points))) {
    return;
  }
  if (!(await pause(250))) return;
  if (!(await countSide(model, entry.model_km, entry.model_score))) return;
  if (!(await pause(250))) return;

  if (points > entry.model_score) {
    verdict.textContent = "You beat the model!";
    verdict.classList.add("win");
  } else if (points < entry.model_score) {
    verdict.textContent = "The model wins";
    verdict.classList.add("lose");
  } else {
    verdict.textContent = "A tie!";
    verdict.classList.add("tie");
  }
  verdict.classList.add("show");
}

/** Count one side up from 0; false if the round was left meanwhile. */
function countSide(side, km, points) {
  return animate(COUNT_MS, (f) => {
    setText(side.points, Math.round(f * points).toLocaleString("en-US"));
    setBar(side.bar, f * points);
    document.getElementById(side.km).innerHTML = `<b>${formatKm(f * km)}</b> away`;
  });
}

function setText(id, text) {
  document.getElementById(id).textContent = text;
}

function setBar(id, points) {
  document.getElementById(id).style.width = `${(100 * points) / MAX_POINTS}%`;
}

async function drawResultMap(truth, guess) {
  if (!resultMap) {
    resultMap = await createMap("result-map");
    resultLayers = L.layerGroup().addTo(resultMap);
    window.__resultMap = resultMap; // for the automatic browser test
  }
  fitWorld(resultMap);
  resultLayers.clearLayers();
  makeTruth([truth.lat, truth.lon]).addTo(resultLayers);
  if (!guess) {
    resultMap.setView([truth.lat, truth.lon], resultMap.getMinZoom() + 1.5, { animate: false });
    return;
  }
  makeLine(guess, truth).addTo(resultLayers);
  makePin([guess.lat, guess.lon], false).addTo(resultLayers);
  if (Math.abs(guess.lon - truth.lon) > 180) return; // the line crosses the date line: whole world
  // show both places, but do not zoom in further than about one country
  const both = L.latLngBounds([guess.lat, guess.lon], [truth.lat, truth.lon]);
  resultMap.fitBounds(both.pad(0.4), {
    maxZoom: resultMap.getMinZoom() + 3,
    animate: false,
  });
}

// ---------------------------------------------------------------- the pin map panel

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
