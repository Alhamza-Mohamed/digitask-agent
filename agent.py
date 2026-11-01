import os

from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

MODEL = os.environ["GEMINI_MODEL"]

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


async def run_turn(body: dict) -> dict:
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