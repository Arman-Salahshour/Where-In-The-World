// The game: start screen -> 5 rounds -> end screen -> play again.
// A round: look at the photo, pin a guess within 30 s, then see the map with the right place,
// and your points and distance counting up next to the model's.
//
// Kiosk: "Play" switches to fullscreen (F toggles it), and after 90 s without any input the
// game goes back to the start screen.
//
// URL options (for testing): ?id=<image id> puts that image in round 1, ?seconds=<n> sets
// the timer, ?idle=<n> the seconds until the reset.

import { loadDemoRound, loadRounds } from "./data.js";
import { createMap, fitWorld, makeLine, makeModelMark, makePin, makeTruth } from "./pinmap.js";
import { PhotoViewer } from "./photo.js";
import { animate, pause, stopCounting } from "./countup.js";
import { hideModelView, setUpModelView, showModelView } from "./modelview.js";
import { formatKm, geoscore, haversineKm, MAX_POINTS } from "./score.js";
import { Deck } from "./deck.js";
import * as sound from "./sound.js";

const params = new URLSearchParams(location.search);
const ROUND_SECONDS = Number(params.get("seconds")) || 30;
const IDLE_SECONDS = Number(params.get("idle")) || 90;

const panel = document.getElementById("guess-panel");
const guessButton = document.getElementById("guess");
const timerBox = document.getElementById("timer");
const timerText = document.getElementById("timer-text");
const timerBar = document.getElementById("timer-bar");
const resultBox = document.getElementById("result");
const demoIds = ["489528185623429", "1157350064713592"];
let mode = "regular";
let demoRound = null;

let rounds = null; // rounds.json
let entry = null; // the image of this round
let viewer = null; // the photo viewer
let map = null; // the small pin map
let pin = null; // the player's pin, or null
let lastGuess = null; // the submitted guess {lat, lon}, or null without a pin
let locked = false; // the map stays big after a click/tap, until the pointer leaves it
let deck = null; // deals the images of each game
let game = []; // the images of this game, one per round
let results = []; // per round: {entry, km, points} (km null without a pin)
let deadline = 0; // when the round ends (performance.now() time)
let ticking = false; // is the timer running?
let lastSecond = 0; // the last whole second shown, for the tick sound

let resultMap = null; // made the first time the result is shown (a hidden map has no size)
let resultLayers = null;

async function start() {
  rounds = await loadRounds();
  viewer = new PhotoViewer(document.getElementById("photo"));
  map = await createMap("map");
  window.__map = map; // for the automatic browser test
  setUpPanel();
  map.on("click", (e) => placePin(e.latlng));
  guessButton.addEventListener("click", () => {
    sound.guess();
    submit();
  });
  document.getElementById("next").addEventListener("click", nextRound);
  document.getElementById("mv-next").addEventListener("click", nextRound);
  document.getElementById("play").addEventListener("click", newGame);
  for (const button of document.querySelectorAll("[data-mode]")) {
    button.addEventListener("click", () => {
      mode = button.dataset.mode;
      document.querySelectorAll("[data-mode]").forEach((choice) => {
        choice.classList.toggle("on", choice === button);
        choice.setAttribute("aria-pressed", String(choice === button));
      });
      document.getElementById("rules").textContent =
        `${mode === "demo" ? 3 : 5} photos · 30 seconds each · up to 5,000 points per photo`;
    });
  }
  document.getElementById("again").addEventListener("click", newGame);
  document.getElementById("show-model").addEventListener("click", () => showModelView(entry, lastGuess));
  document.getElementById("mv-back").addEventListener("click", hideModelView);
  setUpModelView(rounds.palettes);

  deck = new Deck(rounds.images);
  setUpKiosk();
  sound.setUpSound();
  // the start screen is showing; the game begins with "Play"
}

// ---------------------------------------------------------------- the game

async function newGame() {
  const play = document.getElementById("play");
  const again = document.getElementById("again");
  play.disabled = true;
  again.disabled = true;
  try {
    if (mode === "demo" && !demoRound) demoRound = await loadDemoRound();
  } catch (error) {
    const box = document.getElementById("error");
    box.textContent = error.message;
    box.hidden = false;
    play.disabled = false;
    again.disabled = false;
    return;
  }
  play.disabled = false;
  again.disabled = false;
  document.getElementById("error").hidden = true;
  enterFullscreen(); // a click is needed for fullscreen, and "Play" is one
  const wanted = rounds.images.find((e) => e.id === params.get("id"));
  if (mode === "demo") {
    game = [...demoIds.map((id) => {
      const image = rounds.images.find((item) => item.id === id);
      if (!image) throw new Error(`Demo image ${id} is missing from rounds.json`);
      return image;
    }), demoRound];
  } else {
    game = deck.deal(results.length === 0 ? wanted : null); // ?id only for the first game
  }
  results = [];
  document.getElementById("start").hidden = true;
  document.getElementById("end").hidden = true;
  startRound(game[0]);
}

/** After a result: the next round, or the end screen after the last one. */
function nextRound() {
  if (results.length < game.length) startRound(game[results.length]);
  else showEnd();
}

function totalPoints() {
  return results.reduce((sum, r) => sum + r.points, 0);
}

// ---------------------------------------------------------------- the round

function startRound(next) {
  stopCounting(); // the result's animation, if it still runs
  entry = next;
  const round = results.length + 1;
  document.getElementById("hud-round").textContent = `${round} / ${game.length}`;
  document.getElementById("hud-score").textContent = totalPoints().toLocaleString("en-US");
  const label = round === game.length ? "See the final score" : "Next round";
  document.getElementById("next").textContent = label;
  document.getElementById("mv-next").textContent = label;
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
  lastSecond = ROUND_SECONDS;
  ticking = true;
  requestAnimationFrame(tick);
}

// The timer: the number counts down whole seconds, the bar shrinks smoothly.
function tick(now) {
  if (!ticking) return;
  const left = Math.max(0, deadline - now) / 1000;
  const second = Math.ceil(left);
  timerText.textContent = second;
  if (second !== lastSecond) {
    lastSecond = second;
    if (second >= 1 && second <= 5) sound.tick(second); // the last five seconds tick
  }
  timerBar.style.transform = `scaleX(${left / ROUND_SECONDS})`;
  timerBox.classList.toggle("hurry", left <= 10);
  if (left <= 0) {
    sound.timeUp();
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
  sound.click();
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
  results.push({ entry, km, points });
  showResult(truth, guess, km, points);
}

function showResult(truth, guess, km, points) {
  const place = entry.country_name || "an unknown place";
  document.getElementById("result-text").innerHTML = guess
    ? `The photo was taken in <b>${place}</b>.`
    : `Time is up, and there was no pin. The photo was taken in <b>${place}</b>.`;
  resultBox.hidden = false;
  drawResultMap(truth, guess, entry.model_guess); // after unhiding, so the map knows its size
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
    sound.win();
  } else if (points < entry.model_score) {
    verdict.textContent = "The model wins";
    verdict.classList.add("lose");
    sound.lose();
  } else {
    verdict.textContent = "A tie!";
    verdict.classList.add("tie");
    sound.tie();
  }
  verdict.classList.add("show");
}

/** Count one side up from 0; false if the round was left meanwhile. */
function countSide(side, km, points) {
  return animate(COUNT_MS, (f) => {
    setText(side.points, Math.round(f * points).toLocaleString("en-US"));
    if (f < 1 && points > 0) sound.countTick((f * points) / MAX_POINTS);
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

async function drawResultMap(truth, guess, modelGuess) {
  if (!resultMap) {
    resultMap = await createMap("result-map");
    resultLayers = L.layerGroup().addTo(resultMap);
    window.__resultMap = resultMap; // for the automatic browser test
  }
  fitWorld(resultMap);
  resultLayers.clearLayers();

  // Distinct dashed connections show both distances to the ground truth.
  if (guess) {
    makeLine(guess, truth).addTo(resultLayers);
    makePin([guess.lat, guess.lon], false).addTo(resultLayers);
  }
  if (modelGuess) {
    makeLine(modelGuess, truth, {
      color: "#4fd1c5",
      dashArray: "5 7",
      weight: 3,
    }).addTo(resultLayers);
    makeModelMark([modelGuess.lat, modelGuess.lon]).addTo(resultLayers);
  }
  makeTruth([truth.lat, truth.lon]).addTo(resultLayers);

  const locations = [truth, guess, modelGuess].filter(Boolean);
  const crossesDateLine = locations.some((location) =>
    Math.abs(location.lon - truth.lon) > 180
  );
  if (crossesDateLine) return; // show the whole world for wrapped lines

  // Frame both predictions and the answer, including when no user pin was placed.
  const bounds = L.latLngBounds(locations.map((location) => [location.lat, location.lon]));
  resultMap.fitBounds(bounds.pad(0.4), {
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

// ---------------------------------------------------------------- the end screen

function showEnd() {
  stopCounting();
  resultBox.hidden = true;
  hideModelView();
  const you = totalPoints();
  const model = results.reduce((sum, r) => sum + r.entry.model_score, 0);
  document.getElementById("end-you").textContent = you.toLocaleString("en-US");
  document.getElementById("end-model").textContent = model.toLocaleString("en-US");
  const verdict = document.getElementById("end-verdict");
  verdict.className = "verdict show";
  if (you > model) {
    verdict.textContent = "You beat the model!";
    verdict.classList.add("win");
    sound.win();
  } else if (you < model) {
    verdict.textContent = "The model wins";
    verdict.classList.add("lose");
    sound.lose();
  } else {
    verdict.textContent = "A tie!";
    verdict.classList.add("tie");
    sound.tie();
  }

  // one table row per round: photo, place, your points and km, the model's points and km
  const rows = results.map((r, i) => {
    const e = r.entry;
    const youWon = r.points > e.model_score;
    const modelWon = e.model_score > r.points;
    const yourKm = r.km === null ? "no pin" : formatKm(r.km);
    return `<tr>
      <td>${i + 1}</td>
      <td><img src="${e.image}" alt=""></td>
      <td class="where">${e.country_name || "?"}<small>${e.difficulty}</small></td>
      <td class="num${youWon ? " won" : ""}"><b>${r.points.toLocaleString("en-US")}</b><small>${yourKm}</small></td>
      <td class="num${modelWon ? " won" : ""}"><b>${e.model_score.toLocaleString("en-US")}</b><small>${formatKm(e.model_km)}</small></td>
    </tr>`;
  });
  document.getElementById("end-rows").innerHTML = rows.join("");
  document.getElementById("end").hidden = false;
}

// ---------------------------------------------------------------- kiosk

let idleTimer = 0;

function setUpKiosk() {
  // any input restarts the idle countdown
  for (const type of ["pointerdown", "pointermove", "wheel", "keydown"]) {
    window.addEventListener(type, restartIdle, { passive: true });
  }
  restartIdle();
  window.addEventListener("keydown", (e) => {
    if (e.key === "f" || e.key === "F") toggleFullscreen();
  });
  window.addEventListener("contextmenu", (e) => e.preventDefault()); // no right-click menu
  document.getElementById("reset").addEventListener("click", goHome); // the faint corner button
}

function restartIdle() {
  clearTimeout(idleTimer);
  idleTimer = setTimeout(goHome, IDLE_SECONDS * 1000);
}

/** Back to the start screen: stop the round and every animation, hide all other screens. */
function goHome() {
  ticking = false;
  stopCounting();
  resultBox.hidden = true;
  hideModelView();
  document.getElementById("end").hidden = true;
  document.getElementById("start").hidden = false;
  results = [];
  game = [];
}

function enterFullscreen() {
  if (!document.fullscreenElement) {
    document.documentElement.requestFullscreen?.().catch(() => {}); // may be refused: fine
  }
}

function toggleFullscreen() {
  if (document.fullscreenElement) document.exitFullscreen();
  else enterFullscreen();
}
