"""Hugging Face Space entrypoint mounting FastAPI (/health, /transcribe) + Gradio UI."""

from __future__ import annotations

import os
import spaces
from fastapi import FastAPI, Header, HTTPException, Query, Request
import gradio as gr
import uvicorn

from server import ASR_SEMAPHORE, ASR_TOKEN, OnnxKannadaAsr

ENGINE: OnnxKannadaAsr | None = None
api = FastAPI(title="Mathadu Mallige Cloud ASR")


def get_engine() -> OnnxKannadaAsr:
    global ENGINE
    if ENGINE is None:
        ENGINE = OnnxKannadaAsr()
    return ENGINE


@api.api_route("/", methods=["GET", "HEAD"])
def root() -> dict[str, str]:
    return {"status": "ok"}


@api.get("/health")
def health() -> dict[str, bool]:
    return {"ok": True}


@api.post("/transcribe")
async def transcribe(
    request: Request,
    mode: str = Query(default="casual"),
    authorization: str = Header(default=""),
) -> dict[str, str]:
    if ASR_TOKEN and authorization != f"Bearer {ASR_TOKEN}":
        raise HTTPException(status_code=401, detail="Unauthorized")
    body = await request.body()
    if not body or len(body) > 3 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Invalid audio size")
    if not ASR_SEMAPHORE.acquire(timeout=15):
        raise HTTPException(status_code=503, detail="Server busy")
    try:
        text = get_engine().transcribe_wav(body, mode=mode)
        return {"text": text}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Transcription failed: {type(exc).__name__}")
    finally:
        ASR_SEMAPHORE.release()


@spaces.GPU
def _zerogpu_noop() -> str:
    return "ready"


with gr.Blocks(title="Mathadu Mallige Cloud ASR") as demo:
    gr.Markdown("## Mathadu Mallige Cloud ASR Worker\nEndpoints: `GET /health`, `POST /transcribe?mode=casual`")
    btn = gr.Button("Status", visible=False)
    out = gr.Textbox(visible=False)
    btn.click(fn=_zerogpu_noop, outputs=out)

app = gr.mount_gradio_app(api, demo, path="/ui", ssr_mode=False)

if __name__ == "__main__":
    app, _, _ = demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", "7860")),
        ssr_mode=False,
        prevent_thread_lock=True,
    )
    app.add_api_route("/health", health, methods=["GET"])
    app.add_api_route("/transcribe", transcribe, methods=["POST"])
    demo.block_thread()