import json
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
    if authorization != f"Bearer {SECRET}":
        raise HTTPException(status_code=401, detail="bad secret")

    body = await request.json()

    if body.get("type") == "ping":
        return {"ok": True, "agent": NAME}

    if body.get("type") == "turn":
        safe = {**body, "tools_api": {k: v for k, v in body["tools_api"].items() if k != "key"}}
        with open("last_turn.json", "w", encoding="utf-8") as f:
            json.dump(safe, f , ensure_ascii= False, indent = 2)
        
        tool_names = ", ".join(t["name"] for t in body ["tools"])
        return {"reply": f"I got: \"{body['message']}\". History: {len(body['history'])} messages. Tools: {tool_names}.", "usage": {"model": "none"}}

    raise HTTPException(status_code=400, detail = "unknown type")