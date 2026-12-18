# Dashboard application

A web dashboard over the in-process Python services (`PredictionService`, `SimulationService`).
The ML code is unchanged. `backend/` is a thin HTTP adapter and `frontend/` is the React app.

## Run it locally

Windows, from the repository root. The `data/*.h5ad` archives and `checkpoints/phase30/` must exist.

```powershell
# 1. backend (port 8000)
.\.venv\Scripts\python.exe -B -m uvicorn backend.app:app --port 8000

# 2. frontend (port 5173, proxies /api to the backend)
cd frontend
npm install        # first time only
npm run dev
```

Open http://localhost:5173. The landing page leads to the dashboard at `/app/overview`.
If a data file or checkpoint is missing, the affected page says exactly which path is required.

## What each page calls

| Page | Backend calls |
|---|---|
| Overview | `/api/config`, `/api/prediction/state`, `/api/simulation/state`, `/api/prediction/evaluate` |
| Prediction Explorer | `/api/prediction/load`, `targets`, `run` (predicted shifts and member predictions) |
| Active Learning Lab | `/api/simulation/initialize`, `step` (one round per call), `round/{n}`, `state`, `reset`, `replays`, `replay`, `replay/upload`, `export` |
| Uncertainty | `/api/prediction/uncertainty`, `/api/simulation/uncertainty?arm=&round=` |
| Evaluation | `/api/prediction/evaluate`, `/api/simulation/state` (baseline comparison), `/api/benchmarks` |

The browser sends an `X-Session` id (kept in `localStorage`). The server keeps one Prediction and one
Simulation service per session. Each has its own job queue (one worker thread each), so a model load never
makes the simulation wait and vice versa. Requests for the same service queue in arrival order instead of
failing. Stage 1 state and the development-target list are cached, and `/api/simulation/state` is served from
a cache while a round runs. A page refresh rejoins the running job through `/api/simulation/state`.

## Honesty rules built into the UI

- **Live and replay are never mixed.** The mode badge reads IDLE, LIVE or REPLAY. A replay is a stored file.
- **A round is one backend call.** The Lab shows "Live computation" while the backend works, then plays back
  the recorded trace of the completed round. Per-candidate computation is never invented.
- **Explanations are pre-query.** Each acquired target shows the diagnostics recorded before the Simulated
  Oracle revealed its label. Older replays lack some fields and show "not recorded".
- **Stage 1 and Stage 2 stay separate.** Different models, partitions and protocols; never on one chart.
  `des_overlap_proxy` (Stage 1) and `des_surrogate` (Stage 2) are both labelled proxies.
- **Uncertainty is advisory.** No confidence percentages, no reliable/unreliable colours.
- **The protected final partition** is only a locked count. Replays are copied into `backend/runtime/` and
  validated by the existing `SimulationService.load_replay` before anything is shown.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest backend/tests -m "not slow"   # fast, no model fitting
.\.venv\Scripts\python.exe -m pytest backend/tests -m slow         # real fits, about a minute
cd frontend; npm test; npm run typecheck
```

## Assistant

The panel in the top bar calls `POST /api/chat`. The model runs on the server through Groq; the browser never sees a key.

Setup: copy `backend/.env.example` to `backend/.env` (it is gitignored) and fill in `GROQ_API_KEY`, optional `GROQ_API_KEY_2`, `GROQ_API_KEY_3` and `GROQ_MODEL`. Keys are tried in turn when one is rate limited.

Scope and safety:
- It answers only about the run on the page (live, live-complete or replay), what the datasets and the project are, and how to read the dashboard. The server builds the run context from the session; the browser sends only the conversation.
- Greetings are answered briefly. Anything else is declined and shown with a **Flagged** badge: off-topic, abusive, medical advice, requests to invent results, instruction overrides and requests for secrets. Obvious overrides and secret requests are caught before any model call.
- Five flagged messages in a row trigger a two-minute cooldown. Messages are limited to 1,500 characters, 8 turns of history and about one request per second.
- Gene names appear only when the run recorded them; older replays say so instead.

### Voice

The microphone button asks by voice and the speaker button (or **Listen** on a reply) reads answers aloud, using Gnani Vachana. Set `GNANI_API_KEY`, `GNANI_STT_MODEL` (for example `prisma-v3.0`), `GNANI_TTS_MODEL` and `GNANI_TTS_VOICE` in `backend/.env`.
- The browser records, converts to 16 kHz mono WAV (30 s maximum) and posts it to `/api/chat/stt`; the transcript is then sent like a typed question, so the same scope and misuse checks apply.
- `/api/chat/tts` only speaks text the assistant itself returned in this session, so it cannot be used as a general speech service.
- The EN / Hindi switch sets the recognition language, the reply language and the voice. Gnani allows one request per second per key; calls are serialised and a rate limit is retried once.
- The microphone needs `localhost` or HTTPS.

