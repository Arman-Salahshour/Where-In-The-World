// Small game sounds, made in the browser with the Web Audio API (no sound files, works offline).
// The speaker button (top right) mutes them; the choice is remembered in this browser.

let ctx = null; // the AudioContext, made on the first click (browsers need a click for sound)
let master = null; // one volume for everything
let muted = load();
let lastCount = 0; // time of the last count-up tick, so they do not come too fast

const button = document.getElementById("sound");

export function setUpSound() {
  showButton();
  button.addEventListener("click", () => {
    muted = !muted;
    save();
    showButton();
    if (!muted) click();
  });
  // the first click anywhere unlocks the audio
  window.addEventListener("pointerdown", unlock, { passive: true });
}

function unlock() {
  if (!ctx) {
    ctx = new AudioContext();
    master = ctx.createGain();
    master.gain.value = 0.35;
    master.connect(ctx.destination);
  }
  if (ctx.state === "suspended") ctx.resume();
}

/** One note: frequency in Hz, start delay and length in seconds, a wave shape and a volume. */
function note(freq, delay, length, type = "sine", volume = 0.5, slideTo = null) {
  if (muted || !ctx) return;
  const t = ctx.currentTime + delay;
  const osc = ctx.createOscillator();
  const gain = ctx.createGain();
  osc.type = type;
  osc.frequency.setValueAtTime(freq, t);
  if (slideTo) osc.frequency.exponentialRampToValueAtTime(slideTo, t + length);
  // quick fade in and a smooth fade out, so there are no clicks in the sound
  gain.gain.setValueAtTime(0.0001, t);
  gain.gain.exponentialRampToValueAtTime(volume, t + 0.01);
  gain.gain.exponentialRampToValueAtTime(0.0001, t + length);
  osc.connect(gain).connect(master);
  osc.start(t);
  osc.stop(t + length + 0.02);
}

/** A pin is set: a short soft "plop". */
export function click() {
  note(392, 0, 0.12, "triangle", 0.5, 587);
}

/** The guess is sent. */
export function guess() {
  note(330, 0, 0.09, "triangle", 0.45);
  note(494, 0.07, 0.14, "triangle", 0.45);
}

/** One second of the last five; the very last one is higher. */
export function tick(secondsLeft) {
  note(secondsLeft <= 1 ? 784 : 587, 0, 0.07, "triangle", 0.3);
}

/** Time is up. */
export function timeUp() {
  note(262, 0, 0.3, "triangle", 0.4, 131);
}

/** While the points count up: a tick that rises with the share f (0..1) of 5000 points. */
export function countTick(f) {
  const now = performance.now();
  if (now - lastCount < 55) return;
  lastCount = now;
  note(196 + 392 * f, 0, 0.05, "triangle", 0.25);
}

/** You won the round or the game: a short rising jingle. */
export function win() {
  [262, 330, 392, 523].forEach((f, i) => note(f, i * 0.09, 0.22, "triangle", 0.5));
}

/** The model won: two low falling notes. */
export function lose() {
  note(196, 0, 0.18, "triangle", 0.45);
  note(147, 0.16, 0.32, "triangle", 0.45, 110);
}

/** A tie. */
export function tie() {
  note(262, 0, 0.15, "triangle", 0.4);
  note(262, 0.16, 0.15, "triangle", 0.4);
}

function showButton() {
  button.classList.toggle("off", muted);
  button.setAttribute("aria-label", muted ? "Sound is off" : "Sound is on");
  button.title = muted ? "Sound off (click to turn on)" : "Sound on (click to mute)";
}

// remember the choice in this browser (may fail in private windows: then it is just not kept)
function load() {
  try {
    return localStorage.getItem("beat-the-model-muted") === "1";
  } catch {
    return false;
  }
}

function save() {
  try {
    localStorage.setItem("beat-the-model-muted", muted ? "1" : "0");
  } catch {
    // not kept, fine
  }
}
