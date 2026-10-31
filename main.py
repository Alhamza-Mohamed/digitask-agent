import json
import os

import httpx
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

        tools_api= body["tools_api"]
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(
                f"{tools_api['base_url']}/tools/list_overdue",
                headers={"Authorization": f"Bearer {tools_api['key']}"},
                json= {"input": {"scope": "mine"}},
            )
            result = resp.json()

            if resp.status_code == 200:
                tool_summary = f"list_overdue: {result['count']} overdue item(s)"
            else:
                tool_summary =  f"list_overdue error ({result.get('code')}): {result.get('error')}"



            return {
                "reply": f"I got: \"{body['message']}\". History: {len(body['history'])} messages. " 
                f"Tools: {tool_names}. {tool_summary}",
                "usage": {"model": "none", "tool_calls": 1},
                }

    raise HTTPException(status_code=400, detail = "unknown type")