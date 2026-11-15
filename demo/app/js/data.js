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

/** The modified third demo round has its own model outputs, never the original's. */
export async function loadDemoRound() {
  const response = await fetch(DATA + "demo_round.json", { cache: "no-store" });
  if (!response.ok) {
    throw new Error(
      "Demo Mode needs a recomputed prediction for the infused image. " +
      "Run demo/precompute/build_demo_image.py with the trained model available."
    );
  }
  const entry = await response.json();
  if (entry.id !== "metadata_infused_image" ||
      entry.image !== "images/metadata_infused_image.jpg" ||
      !entry.model_guess || !entry.hills || !entry.zoom || !entry.heat) {
    throw new Error("Demo Mode prediction data is missing or incomplete.");
  }
  entry.image = DATA + entry.image;
  entry.heat = DATA + entry.heat;
  entry.hills.path = DATA + entry.hills.path;
  entry.zoom.path = DATA + entry.zoom.path;
  return entry;
}
