import os

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Request

load_dotenv()
SECRET = os.environ["AGENT_SECRET"]
NAME = os.environ.get("AGENT_NAME", "hamza-agent")

app = FastAPI()

@app.post("/")
async def agent (request: Request, authorization: str = Header(default = "")):
    #  Only DigiTask knows the secret.
    if authorization != "Bearer{SECRET}":
        raise HTTPException(status_code=401, detail="bad secret")

    body = await request.json()

    if body.get("type") == "ping":
        return {"ok": True, "agent": NAME}

    if body.get("type") == "turn":

        return {"reply": "Hamza's agent is alive. AI coming soon.", "usage": {"model": "none"}}

    raise HTTPException(status_code=400, detail = "unknown type")