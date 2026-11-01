import json
import os

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Request
from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

load_dotenv()
SECRET = os.environ["AGENT_SECRET"]
NAME = os.environ.get("AGENT_NAME", "hamza-agent")
MODEL = os.environ["GEMINI_MODEL"]

llm = init_chat_model(
    MODEL,
    model_provider="google_genai",
    api_key=os.environ["GOOGLE_GENERATIVE_AI_API_KEY"],
)

app = FastAPI()


def to_messages(body: dict) -> list:
    messages = [SystemMessage(body["instructions"])]
    for m in body["history"]:
        if m["role"] == "user":
            messages.append(HumanMessage(m["content"]))
        else:
            messages.append(AIMessage(m["content"]))
    messages.append(HumanMessage(body["message"]))
    return messages


@app.post("/")
async def agent(request: Request, authorization: str = Header(default="")):
    # Only DigiTask knows the secret.
    if authorization != f"Bearer {SECRET}":
        raise HTTPException(status_code=401, detail="bad secret")

    body = await request.json()

    if body.get("type") == "ping":
        return {"ok": True, "agent": f"{NAME} ({MODEL})"}

    if body.get("type") == "turn":
        ...
        ai = await llm.ainvoke(to_messages(body))
        u = ai.usage_metadata or {}
        reply = ai.text.strip()
        if not reply:
            print("EMPTY REPLY:", ai.response_metadata.get("finish_reason"), repr(ai.content)[:300])
            reply = "Sorry, I couldn't produce an answer. Please try again."
        return {
            "reply": reply,
            "usage": {
                "model": MODEL,
                "input_tokens": u.get("input_tokens", 0),
                "output_tokens": u.get("output_tokens", 0),
                "tool_calls": 0,
            },
        }

    raise HTTPException(status_code=400, detail="unknown type")


    """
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
        """