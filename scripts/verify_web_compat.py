"""Exercise the locally patched FastAPI/Starlette stack without a public server."""
from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, WebSocket
from fastapi.testclient import TestClient
from pydantic import BaseModel


@asynccontextmanager
async def lifespan(app):
    app.state.ready = True
    yield
    app.state.ready = False


app = FastAPI(lifespan=lifespan)


class JointCommand(BaseModel):
    position: float


@app.get("/health")
def health():
    return {"ready": app.state.ready}


@app.post("/command")
def command(value: JointCommand):
    return value


@app.post("/upload")
async def upload(file: UploadFile):
    return {"size": len(await file.read())}


@app.websocket("/ws")
async def websocket(ws: WebSocket):
    await ws.accept()
    await ws.send_text(await ws.receive_text())
    await ws.close()


with TestClient(app) as client:
    assert client.get("/health").json() == {"ready": True}
    response = client.post("/command", json={"position": 0.25})
    assert response.status_code == 200 and response.json() == {"position": 0.25}
    assert client.post("/command", json={"position": "invalid"}).status_code == 422
    assert client.get("/openapi.json").status_code == 200
    assert client.post("/upload", files={"file": ("sample.txt", b"sample")}).json() == {"size": 6}
    with client.websocket_connect("/ws") as ws:
        ws.send_text("ready")
        assert ws.receive_text() == "ready"
assert app.state.ready is False
print("WEB_COMPAT_OK: lifespan, JSON, validation, OpenAPI, multipart upload, WebSocket")
