# Beat the Flow

A guessing game for the poster session: see a photo, pin where it was taken (30 s, 5 photos per
game) and play against our flow matching model. After each photo, "Show the model's view" shows
the model's guesses as hills and what it looked at in the photo. Runs offline, no GPU needed.

## Play

From the repository folder (`g07-p3`, not the folder above it):

```
python -m http.server 8000 -d demo/app
```

Open **http://localhost:8000** in Chrome and press **Play** (it goes fullscreen).
For a kiosk window without browser bars (macOS, quit with Cmd+Q):

```
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --kiosk --user-data-dir=/tmp/kiosk http://localhost:8000
```

- **Reset:** automatic after 90 s without input, or the faint **↺** in the bottom-left corner.
- **F** toggles fullscreen. The speaker button (top right) mutes the sounds.
- 404s or "Could not load rounds.json": the server was started in the wrong folder.
- Testing: `?seconds=5` (short timer), `?idle=10` (fast reset).

## Rebuild the data (only if the model or the pool changes)

The game files in `demo/data/` are in git. To make them again (a few hours, mostly Shapley):

```
.venv/bin/python demo/precompute/build_data.py   # --limit 2 for a quick test
.venv/bin/pytest demo/precompute                 # checks the output
```
