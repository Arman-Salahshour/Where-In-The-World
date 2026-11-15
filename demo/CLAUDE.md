# Demo (branch demo/geoguesser)

Read `demo/SPEC.md` first. Rules:
- Only work inside `demo/`. Never edit `src/`, `notebooks/` or tests outside `demo/`.
- Static web app, no build step, no CDN, offline. Start: `python -m http.server 8000 -d demo` (open http://localhost:8000, it redirects to `app/`).
- Precompute with the repo's Python environment, output only to `demo/data/` (not in git).
- Small steps, one milestone at a time, ask before large changes, commit after each milestone.
- Keep the code simple and commented in plain English.
