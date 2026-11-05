# FAIE2 Studio (React + TypeScript)

FAIE2's own engine app: a narrow left navigation rail with twelve sections and a scrolling
content pane, in a Windows 11 Fluent-inspired look. Private, loopback only.

Every number on screen comes from the FAIE2-FN server at request time — its
OpenAI-compatible API, `/bench/*`, `/studio/measurements` and the app's own
read-only endpoints (`/api/studio/*`, `serve/studio_api.py`). Nothing is hard-coded.

## Sections

Health, Process, Startup, Deep clean, PC boost, Protection (Isnad), Storage,
Apps, AI toolbox (Chat + Benchmark + Engine), Restore, Agents, Settings.

## Run

```powershell
cd E:\ABU\FAIE2\serve\studio
npm install   # once
npm run dev   # http://127.0.0.1:5310, API proxied to the engine on :8310
```

## Build

```powershell
npm run build   # tsc + vite build -> serve/studio/dist
```

The engine server (`serve/fn_server.py`) serves `dist/index.html` at `/` once a
build exists, and falls back to the classic single-file `serve/studio.html`
(also kept at `/classic`) otherwise. No server restart is needed after a build.

## Notes

- Chat, benchmark history and settings live in the browser's localStorage
  (`f2.*` keys, shared with the classic page).
- The benchmark hashes exact streamed bytes (SHA-256, first 12 hex chars):
  speculative runs must hash-identical their plain twins.
