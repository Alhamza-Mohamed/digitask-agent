# PURPOSE:
# Entry point of the FastAPI application.
# Receives HTTP requests from DigiTask, validates authentication,
# handles health checks (ping), and forwards user requests (turn)
# to the AI agent through run_turn().
# Returns the agent's response to DigiTask.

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



# ============================================================
#                    APPLICATION EXECUTION FLOW
# ============================================================
#
# 1. DigiTask sends an HTTP POST request to main.py.
#
# 2. main.py validates the authentication secret.
#
# 3. If the request type is "turn", main.py calls run_turn().
#
# 4. run_turn() selects the primary available LLM
#    (Claude or Gemini).
#
# 5. run_loop() constructs the conversation:
#    - System instructions and playbooks
#    - Previous conversation history
#    - Current user message
#    - Available tool definitions
#
# 6. The LLM processes the request and decides whether
#    to generate a response or call one or more tools.
#
# 7. If tools are requested, tools.py sends asynchronous
#    HTTP POST requests to DigiTask's API.
#    Multiple tool calls can execute concurrently.
#
# 8. DigiTask executes the tools and returns their results.
#
# 9. The results are added to the conversation as ToolMessages.
#
# 10. The LLM processes the results and decides whether to:
#     - Call additional tools (repeat steps 6-10).
#     - Generate the final response.
#
# 11. run_loop() returns the response and usage statistics
#     to run_turn(), which returns them to main.py.
#
# 12. main.py sends the final JSON response to DigiTask.
#
# NOTE:
# The agent loop is limited by model calls, time, and tokens.
# Model fallback is attempted when a ModelUnavailable error occurs.
#
# ============================================================