// Choosing the images of a game, like dealing from a shuffled deck of cards:
//  - no image twice inside a game,
//  - an image comes back only after every other image was shown (then the deck is reshuffled),
//  - at least one hard image per game (if there is one),
//  - if possible, every round has a different hill colour (palette).

export const ROUNDS_PER_GAME = 5;

export class Deck {
  constructor(images) {
    this.images = images;
    this.queue = []; // images not shown yet in this pass through the pool
  }

  /** The images for one game; `first` (optional) is put in round 1. */
  deal(first = null) {
    const count = Math.min(ROUNDS_PER_GAME, this.images.length);
    const game = first ? [first] : [];
    this.queue = this.queue.filter((e) => e !== first);

    while (game.length < count) {
      if (this.queue.length === 0) {
        // the pool is used up: shuffle all images again (but not the ones of this game)
        this.queue = shuffle(this.images.filter((e) => !game.includes(e)));
      }
      // take the next image with a hill colour not used yet in this game, else just the next
      const used = new Set(game.map((e) => e.palette));
      const i = Math.max(0, this.queue.findIndex((e) => !used.has(e.palette)));
      game.push(this.queue.splice(i, 1)[0]);
    }

    if (!game.some(isHard)) this.addHard(game, first);
    // the hard image should not always be last; the image asked for (first) stays first
    return first ? [first, ...shuffle(game.slice(1))] : shuffle(game);
  }

  // Swap one image of the game for a hard one, preferring one still waiting in the deck.
  addHard(game, first) {
    const hard =
      this.queue.find(isHard) || this.images.find((e) => isHard(e) && !game.includes(e));
    if (!hard) return; // no hard image in the pool at all
    this.queue = this.queue.filter((e) => e !== hard);
    // swap out an image with the same palette if there is one, so the colours stay different
    let out = game.findIndex((e) => e !== first && e.palette === hard.palette);
    if (out < 0) out = game.length - 1;
    if (game[out] === first) return; // a one-image game asked for a given image: keep it
    this.queue.push(game[out]); // it was not shown, so it stays in the deck
    game[out] = hard;
  }
}

function isHard(entry) {
  return entry.difficulty === "hard";
}

/** A shuffled copy of a list (Fisher-Yates). */
function shuffle(list) {
  const out = [...list];
  for (let i = out.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [out[i], out[j]] = [out[j], out[i]];
  }
  return out;
}
