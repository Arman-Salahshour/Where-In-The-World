// Count-up animations for the result: numbers run from 0 to their value, bars fill up.

/** Fast at first, then slowing down (an "ease out"), for t from 0 to 1. */
function easeOut(t) {
  return 1 - (1 - t) ** 3;
}

let generation = 0; // a new result stops the animations of the old one

/** Stop every running count-up (e.g. when the next round starts). */
export function stopCounting() {
  generation += 1;
}

/**
 * Run draw(f) for f from 0 to 1 over `ms` milliseconds (eased); resolves when done.
 * Resolves false (and stops) if stopCounting() was called in the meantime.
 */
export function animate(ms, draw) {
  const mine = generation;
  return new Promise((resolve) => {
    const t0 = performance.now();
    function frame(now) {
      if (mine !== generation) return resolve(false);
      const t = Math.min(1, (now - t0) / ms);
      draw(easeOut(t));
      if (t < 1) requestAnimationFrame(frame);
      else resolve(true);
    }
    requestAnimationFrame(frame);
  });
}

/** Wait `ms` milliseconds; false if stopCounting() was called meanwhile. */
export function pause(ms) {
  const mine = generation;
  return new Promise((resolve) => setTimeout(() => resolve(mine === generation), ms));
}
