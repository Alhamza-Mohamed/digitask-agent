import asyncio
import json
import os
import time

from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from tools import call_tool

MODEL = os.environ["GEMINI_MODEL"]
MAX_MODEL_CALLS = 8
TIME_LIMIT_S = 45

llm = init_chat_model(
    MODEL,
    model_provider="google_genai",
    api_key=os.environ["GOOGLE_GENERATIVE_AI_API_KEY"],
)


def to_messages(body: dict) -> list:
    messages = [SystemMessage(body["instructions"])]
    for m in body["history"]:
        if m["role"] == "user":
            messages.append(HumanMessage(m["content"]))
        else:
            messages.append(AIMessage(m["content"]))
    messages.append(HumanMessage(body["message"]))
    return messages


def to_tool_specs(tools: list) -> list:
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["input_schema"],
            },
        }
        for t in tools
    ]


async def run_turn(body: dict) -> dict:
    started = time.monotonic()
    model = llm.bind_tools(to_tool_specs(body["tools"]))
    messages = to_messages(body)
    input_tokens = output_tokens = tool_calls = 0
    reply = "I couldn't finish this in time. Please try a narrower request."

    for _ in range(MAX_MODEL_CALLS):
        if time.monotonic() - started > TIME_LIMIT_S:
            break

        ai = await model.ainvoke(messages)
        u = ai.usage_metadata or {}
        input_tokens += u.get("input_tokens", 0)
        output_tokens += u.get("output_tokens", 0)
        messages.append(ai)

        if not ai.tool_calls:
            reply = ai.text.strip()
            if not reply:
                print("EMPTY REPLY:", ai.response_metadata.get("finish_reason"), repr(ai.content)[:300])
                reply = "Sorry, I couldn't produce an answer. Please try again."
            break

        results = await asyncio.gather(
            *(call_tool(body["tools_api"], c["name"], c["args"]) for c in ai.tool_calls)
        )
        tool_calls += len(ai.tool_calls)
        for c, result in zip(ai.tool_calls, results):
            print("TOOL", c["name"], "->", "error" if "error" in result else "ok")
            messages.append(
                ToolMessage(json.dumps(result, ensure_ascii=False), tool_call_id=c["id"], name=c["name"])
            )

    return {
        "reply": reply,
        "usage": {
            "model": MODEL,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "tool_calls": tool_calls,
        },
    }