# PURPOSE:
# Communication layer between the AI agent and DigiTask's API.
# Executes tool calls requested by the LLM using asynchronous
# HTTP POST requests.
#
# Sends tool arguments to DigiTask, receives the results,
# and returns them to the agent.
# Converts HTTP/network failures into structured error responses.
#
# The actual tool implementations reside in DigiTask, not here.

import httpx

async def call_tool(tools_api: dict, name: str, args: dict) -> dict:
    """Run one DigiTask tool. Errors come back as data for the model, never as exceptions."""
    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.post(
                f"{tools_api['base_url']}/tools/{name}",
                headers={"Authorization": f"Bearer {tools_api['key']}"},
                json={"input": args},
            )
    except httpx.HTTPError as e:
        return {"error": f"Tool call failed ({type(e).__name__}).", "code": "unavailable"}

    try:
        data = resp.json()
    except ValueError:
        data = {}

    if resp.status_code != 200:
        return {"error": data.get("error", f"HTTP {resp.status_code}"), "code": data.get("code", "error")}
    return data