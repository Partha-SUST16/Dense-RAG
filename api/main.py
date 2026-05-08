import json
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse

app = FastAPI(title="RAG Eval Harness")

_STATIC = Path(__file__).parent / "static"
_LATEST = Path("runs") / "latest.json"


@app.get("/metrics")
def metrics() -> JSONResponse:
    if not _LATEST.exists():
        return JSONResponse({"error": "no run found"}, status_code=404)
    return JSONResponse(json.loads(_LATEST.read_text()))


@app.get("/")
def index() -> FileResponse:
    return FileResponse(_STATIC / "index.html")
