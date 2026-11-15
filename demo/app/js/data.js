// Loading the precomputed game data (demo/data/rounds.json, served as ../data/).

export const DATA = "../data/";

/** rounds.json with every image path made relative to the app. */
export async function loadRounds() {
  const response = await fetch(DATA + "rounds.json", { cache: "no-store" });
  if (!response.ok) {
    throw new Error("Could not load ../data/rounds.json. Run demo/precompute/build_data.py first.");
  }
  const rounds = await response.json();
  for (const entry of rounds.images) {
    entry.image = DATA + entry.image;
    if (entry.heat) entry.heat = DATA + entry.heat;
    entry.hills.path = DATA + entry.hills.path;
    entry.zoom.path = DATA + entry.zoom.path;
  }
  return rounds;
}
