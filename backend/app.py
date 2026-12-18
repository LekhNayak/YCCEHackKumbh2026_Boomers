"""HTTP adapter for the Virtual Cell dashboard. Run: uvicorn backend.app:app --port 8000"""
from __future__ import annotations

import asyncio

from fastapi import FastAPI, File, Header, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from . import adapter as A
from . import chat as C
from . import speech as V

app = FastAPI(title="Virtual Cell dashboard API", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
                   allow_methods=["*"], allow_headers=["*"], expose_headers=["Content-Disposition"])


def fail(status, code, message, **extra):
    return JSONResponse({"detail": {"code": code, "message": message, **extra}}, status_code=status)


@app.exception_handler(C.ChatError)
async def _chat_error(_: Request, e: C.ChatError):
    return fail(e.status, e.code, str(e))


@app.exception_handler(A.Unavailable)
async def _unavailable(_: Request, e: A.Unavailable):
    return fail(503, "unavailable", str(e), requires=e.requires)


@app.exception_handler(FileNotFoundError)
async def _missing(_: Request, e: FileNotFoundError):
    return fail(503, "unavailable", f"A required file is missing: {e}", requires=[str(e)])


@app.exception_handler(FileExistsError)
async def _exists(_: Request, e: FileExistsError):
    return fail(409, "exists", str(e))


@app.exception_handler(ValueError)
@app.exception_handler(TypeError)
async def _invalid(_: Request, e: Exception):
    return fail(400, "invalid", str(e))


@app.exception_handler(RuntimeError)
async def _state(_: Request, e: RuntimeError):
    return fail(409, "state", str(e))


def ok(obj):
    return JSONResponse(A.clean(obj))


def session(x_session: str | None) -> A.Session:
    return A.get_session(x_session or "")


async def job(s: A.Session, op: str, fn):
    """Run fn on the session worker. shield() keeps the job alive if the browser disconnects."""
    return ok(await asyncio.shield(asyncio.wrap_future(s.start(op, fn))))


async def read(s: A.Session, fn):
    return ok(await run_in_threadpool(fn))


# --- request bodies -------------------------------------------------------------------
class LoadModel(BaseModel):
    line: str
    name: str = "phase30"


class Target(BaseModel):
    index: int
    limit: int = Field(default=100, ge=1, le=100)


class SimInit(BaseModel):
    dataset: str | None = None
    model: str | None = None
    policy: str | None = None
    ensemble: str | None = None
    split_mode: str | None = None
    split_seed: int | None = None
    start_seed: int | None = None
    random_seeds: list[int] | None = None


class ChatReq(BaseModel):
    messages: list[dict]
    page: str = ""
    language: str = "en-IN"


class SpeakReq(BaseModel):
    text: str = Field(min_length=1, max_length=4000)
    language: str = "en-IN"
    part: int = Field(0, ge=0, le=20)


class ReplayReq(BaseModel):
    id: str
    verify_dataset: bool = False


# --- general --------------------------------------------------------------------------
@app.get("/api/health")
def health():
    data, ckpt = A.availability()
    return {"ok": True, "data_files": data, "checkpoints": ckpt}


@app.get("/api/config")
def config():
    return ok(A.config_payload())


@app.get("/api/benchmarks")
def benchmarks():
    return ok(A.benchmarks())


# --- Stage 1 --------------------------------------------------------------------------
@app.get("/api/prediction/state")
async def prediction_state(x_session: str | None = Header(None)):
    s = session(x_session)
    return ok({"busy": s.pred_busy, **A.pred_state(s)})


@app.post("/api/prediction/load")
async def prediction_load(body: LoadModel, x_session: str | None = Header(None)):
    s = session(x_session)
    return await job(s, "prediction.load", lambda: A.load_model(s, body.line, body.name))


@app.get("/api/prediction/targets")
async def prediction_targets(x_session: str | None = Header(None)):
    s = session(x_session)
    # queued behind a model load that is still running, so the list never races it
    return await job(s, "prediction.targets", lambda: A.pred_targets(s))


@app.post("/api/prediction/run")
async def prediction_run(body: Target, x_session: str | None = Header(None)):
    s = session(x_session)
    return await job(s, "prediction.run", lambda: A.run_prediction(s, body.index, body.limit))


@app.post("/api/prediction/uncertainty")
async def prediction_uncertainty(body: Target, x_session: str | None = Header(None)):
    s = session(x_session)
    return await job(s, "prediction.uncertainty", lambda: A.run_uncertainty(s, body.index))


@app.post("/api/prediction/evaluate")
async def prediction_evaluate(x_session: str | None = Header(None)):
    s = session(x_session)
    return await job(s, "prediction.evaluate", lambda: A.run_evaluation(s))


@app.get("/api/prediction/evaluations")
async def prediction_evaluations(x_session: str | None = Header(None)):
    s = session(x_session)
    return ok({"evaluations": [{"cell_line": k[0], "model": k[1], **v} for k, v in s.eval_cache.items()]})


# --- Stage 2 --------------------------------------------------------------------------
@app.get("/api/simulation/status")
async def simulation_status(x_session: str | None = Header(None)):
    s = session(x_session)
    return ok({"status": s.snap["status"], "busy": s.busy, "error": s.last_error})


@app.get("/api/simulation/state")
async def simulation_state(x_session: str | None = Header(None)):
    s = session(x_session)
    return ok(A.public_state(s))


@app.post("/api/simulation/initialize")
async def simulation_initialize(body: SimInit, x_session: str | None = Header(None)):
    s = session(x_session)
    opts = body.model_dump(exclude_none=True)
    return await job(s, "simulation.initialize", lambda: A.initialize(s, opts))


@app.post("/api/simulation/step")
async def simulation_step(x_session: str | None = Header(None)):
    s = session(x_session)
    return await job(s, "simulation.step", lambda: A.step(s))


@app.post("/api/simulation/reset")
async def simulation_reset(x_session: str | None = Header(None)):
    s = session(x_session)
    return await job(s, "simulation.reset", lambda: A.reset(s))


@app.get("/api/simulation/curves")
async def simulation_curves(x_session: str | None = Header(None)):
    s = session(x_session)
    return await read(s, lambda: s.sim.get_learning_curves())


@app.get("/api/simulation/history")
async def simulation_history(x_session: str | None = Header(None)):
    s = session(x_session)
    return await read(s, lambda: s.sim.get_acquisition_history())


@app.get("/api/simulation/summary")
async def simulation_summary(x_session: str | None = Header(None)):
    s = session(x_session)
    return await read(s, lambda: s.sim.get_baseline_comparison())


@app.get("/api/simulation/round/{round_index}")
async def simulation_round(round_index: int, x_session: str | None = Header(None)):
    s = session(x_session)
    if round_index in s.round_cache:
        return ok(s.round_cache[round_index])
    return await read(s, lambda: A.round_detail(s, round_index))


@app.get("/api/simulation/uncertainty")
async def simulation_uncertainty(arm: str = "selected", round: int | None = None,
                                 x_session: str | None = Header(None)):
    s = session(x_session)
    if round is not None and (arm, round) in s.unc_cache:
        return ok(s.unc_cache[(arm, round)])

    def go():
        n = round if round is not None else s.sim.get_simulation_status()["round"]
        return A.sim_uncertainty(s, arm, n)
    return await read(s, go)


@app.get("/api/simulation/replays")
def simulation_replays():
    return ok({"replays": A.list_replays()})


@app.post("/api/simulation/replay")
async def simulation_replay(body: ReplayReq, x_session: str | None = Header(None)):
    s = session(x_session)
    return await job(s, "simulation.replay", lambda: A.load_replay_id(s, body.id, body.verify_dataset))


@app.post("/api/simulation/replay/upload")
async def simulation_replay_upload(file: UploadFile = File(...), verify_dataset: bool = False,
                                   x_session: str | None = Header(None)):
    s = session(x_session)
    data = await file.read(A.MAX_UPLOAD + 1)

    def go():  # the temp copy is written inside the job so a busy session never leaves one behind
        tmp = A.save_upload(s, data)
        try:
            return A.load_replay_file(s, tmp, f"upload: {(file.filename or 'replay')[:60]}", verify_dataset)
        finally:
            tmp.unlink(missing_ok=True)
    return await job(s, "simulation.replay", go)


@app.post("/api/simulation/export")
async def simulation_export(x_session: str | None = Header(None)):
    s = session(x_session)
    path, name = await run_in_threadpool(lambda: A.export_file(s))
    return FileResponse(path, media_type="application/json", filename=name)


# --- assistant ------------------------------------------------------------------------
@app.post("/api/chat")
async def chat(body: ChatReq, x_session: str | None = Header(None)):
    s = session(x_session)
    if body.language not in V.LANGS:
        raise ValueError("language must be en-IN or hi-IN")
    return ok(await C.respond(s, body.messages, body.page, body.language))


@app.post("/api/chat/stt")
async def chat_stt(file: UploadFile = File(...), language: str = "en-IN", x_session: str | None = Header(None)):
    session(x_session)
    return ok(await V.transcribe(await file.read(V.MAX_AUDIO_BYTES + 1), language))


@app.post("/api/chat/tts")
async def chat_tts(body: SpeakReq, x_session: str | None = Header(None)):
    audio, mime = await V.synthesize(session(x_session), body.text, body.language, body.part)
    return Response(audio, media_type=mime, headers={"X-Parts": str(len(V.split_parts(body.text)))})
