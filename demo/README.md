# Beat the Flow

A guessing game for the poster session: see a photo, pin where it was taken (30 s, 5 photos per
game) and play against our flow matching model. After each photo, "Show the model's view" shows
the model's guesses as hills and what it looked at in the photo. Runs offline, no GPU needed.

## Play

Works the same on Windows, macOS and Linux. You only need Python 3 (no packages) and Chrome.

1. Open a terminal (Windows: PowerShell or cmd) **in the repository folder `g07-p3`**, the folder
   that contains `demo/`. Not the folder above it, and not `demo/` itself.
2. Start the server:

   ```
   python -m http.server 8000 -d demo
   ```

   (On Windows `py -m http.server 8000 -d demo` also works if `python` is not found.)
3. Open **http://localhost:8000** in Chrome (it jumps to `/app/`) and press **Play** (it goes
   fullscreen). Stop the server with Ctrl+C.

Kiosk window without browser bars (quit with Alt+F4 on Windows, Cmd+Q on macOS):

```
# Windows
"C:\Program Files\Google\Chrome\Application\chrome.exe" --kiosk --user-data-dir=%TEMP%\kiosk http://localhost:8000/app/
# macOS
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --kiosk --user-data-dir=/tmp/kiosk http://localhost:8000/app/
```

- **Reset:** automatic after 90 s without input, or the faint **↺** in the bottom-left corner.
- **F** toggles fullscreen. The speaker button (top right) mutes the sounds.
- 404s or "Could not load ../data/rounds.json": the server was started in the wrong folder (it must be `g07-p3`, with `-d demo`). Pull the latest version if you still have the old `demo/app/data` link.
- Testing: `http://localhost:8000/app/?seconds=5` (short timer), `?idle=10` (fast reset).

## Rebuild the data (only if the model or the pool changes)

The game files in `demo/data/` are in git. To make them again (a few hours, mostly Shapley):

```
.venv/bin/python demo/precompute/build_data.py   # --limit 2 for a quick test
.venv/bin/pytest demo/precompute                 # checks the output
```
