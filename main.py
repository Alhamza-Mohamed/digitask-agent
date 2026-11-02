import hmac
import json
import os

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Request

load_dotenv()

from agent import MODEL_LABEL, run_turn  # noqa: E402  (agent.py reads .env, so load it first)

SECRET = os.environ["AGENT_SECRET"]
NAME = os.environ.get("AGENT_NAME", "hamza-agent")
SAVE_LAST_TURN = os.environ.get("SAVE_LAST_TURN") == "1"

app = FastAPI()


@app.post("/")
async def handle(request: Request, authorization: str = Header(default="")):
    # Only DigiTask knows the secret.
    if not hmac.compare_digest(authorization.encode(), f"Bearer {SECRET}".encode()):
        raise HTTPException(status_code=401, detail="bad secret")

    body = await request.json()

    if body.get("type") == "ping":
        return {"ok": True, "agent": f"{NAME} ({MODEL_LABEL})"}

    if body.get("type") == "turn":
        if SAVE_LAST_TURN:
            safe = {**body, "tools_api": {k: v for k, v in body["tools_api"].items() if k != "key"}}
            with open("last_turn.json", "w", encoding="utf-8") as f:
                json.dump(safe, f, ensure_ascii=False, indent=2)
        return await run_turn(body)

    raise HTTPException(status_code=400, detail="unknown type")