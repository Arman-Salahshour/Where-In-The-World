# Demo for the poster session: "Beat the Flow"

A GeoGuessr-style game. The player sees a photo, pins a guess on a map within 30 s, and is compared
with our flow matching model (the flagship, trained on 4M images). 5 rounds per game.
The look should be close to GeoGuessr (dark blue/purple background, big round buttons, green
"Guess" button, score count-up with a bar), but with its own name and no GeoGuessr logo or text.

## Rules for this work

- Everything lives in `demo/`. Do not change anything outside `demo/` (except one line in `.gitignore`).
- The app is static HTML/CSS/vanilla JS, no build step, no CDN. Libraries (e.g. Leaflet) are copied
  into `demo/app/vendor/`. It must run offline: `python -m http.server 8000 -d demo` (open http://localhost:8000, it redirects to `app/`).
- The map is offline: country borders from a bundled Natural Earth GeoJSON, no online tiles.
- All model results are precomputed. The app only reads `demo/data/`. Nothing is computed live.
- The game files in `demo/data/` are committed so the team can play without rebuilding; the
  cache (`_cache/`) and the check pictures (`preview/`) are not.
- Work in milestones. After each one: tell me how to test it, wait for my OK, then commit.
- If something is missing (weights, files, GPU, Arman's explain code), stop and ask me.

## Game

- 5 rounds from a fixed pool (30 images). No repeats inside a game, and the pool is reshuffled
  when it is used up. Every game has 2 easy, 2 medium and 1 hard image (see `difficulty` in the data).
- Round: photo fills the screen (zoom with the mouse wheel, drag to pan). Bottom-right: a small
  map that grows on hover and on click. Click sets one pin, moving it is allowed. Button "Guess"
  is active when a pin exists. A 30 s timer is at the top. At timeout the pin is submitted,
  without a pin the round scores 0.
- Score: `5000 * exp(-d / 1492.7)`, distance `d` in km (haversine, R = 6371.0088). The same formula
  is in `src/g07/metrics.py` (`geoscore`). The JS and Python results must agree.
- After the guess, a result view like GeoGuessr: map with your pin, the true place and a line,
  distance and points count up with a short animation (bar from 0 to 5000). Next to it the
  model's distance and points. A button "Show the model's view".
- Model's view (information only, no points): (a) the hill map of the model's distribution with
  your pin, the true place and the model's best guess, (b) the photo with the attribution heatmap
  and the DINO clue boxes, switchable on and off, with a short text: "what the model looked at".
  Then "Next round".
- End screen after 5 rounds: total points you vs model, a table per round, button "Play again".
- Kiosk: fullscreen, large text (poster session, read from 1 m), reset to the start screen after
  90 s without input, no scrolling, works with mouse and touch.

## Milestone 0: precompute (`demo/precompute/`)

Write `demo/precompute/build_data.py` (re-runnable, with a `--limit N` flag for a quick test).
Find in the repo what is needed. Hints:
- Pool: `demo_selection.csv` from the demo images notebook 12 (ids of the game images).
  Images from the test split via `g07.data.osv5m.image_by_id`, embeddings via
  `g07.data.embeddings.load_embedding_set`.
- Model: the final flow matching network from notebook 11 (`g07.location.model.flow_matching`,
  weights in `output/location/flow_matching/`). Use the same predictor and settings as the
  notebook (best guess = medoid of the samples, fixed seed). Also draw 2000 samples for the hills.
- Hills: render one transparent PNG per image with `g07.location.viz.static_map.plot_hills`
  in the style of `g07.location.viz.showcase_map`, with a fixed extent (lon -180..180,
  lat -58..92), so that the JS can place pins on it with a linear mapping. Same colour for all.
- Explainability: attribution heatmap (Shapley, the most faithful method on our poster) and the
  DINO clue boxes from the explainability part of the project (Arman's notebook/code, look for
  "explain" in `notebooks/`). Save the heatmap as a transparent PNG with the size of the photo
  and the boxes as a list of `{x, y, w, h, label, score}` in relative coordinates (0..1).
- Output in `demo/data/`: `images/<id>.jpg` (max 1280 px wide), `hills/<id>.png`,
  `heat/<id>.png`, and `rounds.json` with, per image: `id`, `image`, `lat`, `lon`, `country`,
  `difficulty` (easy, medium, hard, from the model's distance), `model_guess` (lat, lon),
  `model_km`, `model_score`, `hills` (path and extent), `heat` (path), `boxes`.
- Add a test that checks `rounds.json` (all files exist, scores recomputed from the distances).

## Milestones 1 to 6 (the app, `demo/app/`)

1. Page that loads `rounds.json`, shows one photo and the pin map, pin on click.
2. Timer, guess, distance and points (JS), result map with line.
3. GeoGuessr-style count-up animation and model comparison.
4. Model's view: hills map, heatmap and DINO boxes with toggles.
5. Full game: 5 rounds, end screen, play again.
6. Polish: kiosk mode, idle reset, fullscreen, small sounds (made in the browser) with a mute button, a README in `demo/` for the poster
   session (how to start, how to reset).
