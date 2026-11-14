// Choosing the images of a game, like dealing from shuffled decks of cards:
//  - every game has the same mix: 2 easy, 2 medium and 1 hard image (MIX below). The
//    difficulty is how far off the model was, so a hard image is where a human can win;
//  - no image twice inside a game;
//  - one deck per difficulty: an image comes back only after every other image of its
//    difficulty was shown, then that deck is reshuffled;
//  - if possible, every round has a different hill colour (palette);
//  - the order of the 5 rounds is random.

export const MIX = { easy: 2, medium: 2, hard: 1 };
export const ROUNDS_PER_GAME = Object.values(MIX).reduce((a, b) => a + b, 0);

export class Deck {
  constructor(images) {
    this.images = images;
    this.queues = {}; // difficulty -> images not shown yet in this pass
  }

  /** The images for one game; `first` (optional) is put in round 1. */
  deal(first = null) {
    const count = Math.min(ROUNDS_PER_GAME, this.images.length);
    const game = first ? [first] : [];
    const want = { ...MIX };
    if (first && want[first.difficulty] > 0) want[first.difficulty] -= 1;
    for (const level in this.queues) {
      this.queues[level] = this.queues[level].filter((e) => e !== first);
    }

    // the planned mix first; if a difficulty has too few images, any other fills the gap
    for (const [level, n] of Object.entries(want)) {
      for (let i = 0; i < n && game.length < count; i++) this.take(level, game);
    }
    for (const level of Object.keys(MIX)) {
      while (game.length < count && this.take(level, game));
    }

    return first ? [first, ...shuffle(game.slice(1))] : shuffle(game);
  }

  /** Add one image of this difficulty to the game; false if there is none left to add. */
  take(level, game) {
    let queue = this.queues[level] || [];
    if (queue.length === 0) {
      // this difficulty is used up: shuffle its images again (not the ones of this game)
      queue = shuffle(this.images.filter((e) => e.difficulty === level && !game.includes(e)));
      this.queues[level] = queue;
    }
    if (queue.length === 0) return false;
    // the next image with a hill colour not used yet in this game, else just the next one
    const used = new Set(game.map((e) => e.palette));
    const i = Math.max(0, queue.findIndex((e) => !used.has(e.palette)));
    game.push(queue.splice(i, 1)[0]);
    return true;
  }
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
