# DigiTask Agent

A tool-calling AI agent built with **Python, LangChain, and FastAPI**, designed to connect large language models with external business tools.

The application receives a user request, provides the language model with available tools, executes the model's requested tool calls, and returns a final response.

It supports multiple LLM providers, configurable provider fallback, and execution controls to manage time, token usage, and model availability.

## Overview

DigiTask Agent acts as an orchestration layer between an LLM and an external tool API.

Rather than relying exclusively on the model's generated text, the agent can interact with external systems through tools exposed by the connected application.

The implementation focuses on:

- Tool calling and multi-step agent execution.
- Integration with external APIs.
- Support for multiple LLM providers.
- Provider fallback when a model becomes unavailable.
- Execution limits and usage tracking.
- A lightweight FastAPI interface.

## Architecture

The application consists of three main components:

### 1. FastAPI Interface — `main.py`

Provides the HTTP interface for the agent.

The application exposes a POST endpoint at `/` and supports two request types:

- **Ping:** Returns the agent name and configured model information.
- **Turn:** Processes a user request through the agent execution loop.

Requests are authenticated using a bearer token.

### 2. Agent Orchestration — `agent.py`

Contains the main agent execution logic.

The agent:

1. Receives the user message, conversation history, instructions, and available tools.
2. Converts the supplied tool definitions into function specifications.
3. Sends the conversation to the selected language model.
4. Checks whether the model requested any tool calls.
5. Executes requested tools through the external tool API.
6. Appends tool results to the conversation.
7. Continues the model interaction until a final response is produced or an execution limit is reached.

The agent can execute multiple tool calls in parallel when the model requests them in the same step.

### 3. External Tool Integration — `tools.py`

Handles communication with the external DigiTask tool API.

It sends tool requests using HTTP POST, passing the tool arguments as JSON and authenticating with the API's bearer key.

HTTP errors and unsuccessful responses are returned as structured error data for the agent to process.

## Agent Execution Flow

```mermaid
flowchart TD
    A[Client Request] --> B[FastAPI]
    B --> C{Request Type}
    C -->|Ping| D[Return Status]
    C -->|Turn| E[Agent]
    E --> F[Prepare Messages and Tools]
    F --> G[LLM Provider]
    G --> H{Tool Calls?}
    H -->|No| I[Final Response]
    H -->|Yes| J[Execute Tools]
    J --> K[Append Tool Results]
    K --> G
    I --> L[Return Response and Usage]
```

## Key Features

### Tool Calling

The agent supports dynamically supplied tool definitions. The model receives the available tool specifications and can request their execution based on the user's message.

Tool results are added back into the conversation, allowing the model to use external information before producing its final response.

### Multiple LLM Providers

The implementation supports:

- Google Gemini
- Anthropic Claude

The configured provider order determines which model is attempted first.

When both providers are configured, the agent can fall back to the alternative provider if the current model becomes unavailable.

### Execution Controls

The agent includes several limits to keep individual executions bounded:

- Maximum of 8 model calls per turn.
- Model-call timeout.
- Overall execution deadline.
- Maximum token budget per turn.
- Claude output-token limit.
- Configurable daily Claude token budget.
- Model cooldown after failures.

### Parallel Tool Execution

When a model requests multiple tools in the same interaction step, the agent executes those calls concurrently using asynchronous operations.

This avoids waiting for each independent tool request to finish before starting the next one.

### Usage Tracking

The agent tracks:

- Model used.
- Input tokens.
- Output tokens.
- Number of tool calls.
- Estimated API cost.

The usage information is returned alongside the agent's response.

## Project Structure

```text
digitask-agent/
├── agent.py          # LLM orchestration and execution loop
├── main.py           # FastAPI application and authentication
├── tools.py          # External tool API communication
├── requirements.txt  # Python dependencies
├── Procfile          # Application startup command
└── .gitignore
```

## Installation and Setup

### Prerequisites

- Python 3.11 or later
- Google Gemini API key
- Anthropic API key (optional, when using Claude)
- Access to a compatible external tool API

### 1. Clone the repository

```bash
git clone https://github.com/Alhamza-Mohamed/digitask-agent.git
cd digitask-agent
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it:

**Windows:**

```powershell
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root.

```env
# Required
AGENT_SECRET=your_agent_secret
GEMINI_MODEL=your_gemini_model
GOOGLE_GENERATIVE_AI_API_KEY=your_google_api_key

# Optional: Anthropic provider
CLAUDE_MODEL=your_claude_model
ANTHROPIC_API_KEY=your_anthropic_api_key

# Provider preference
PRIMARY_PROVIDER=anthropic

# Optional execution and usage settings
AGENT_NAME=digitask-agent
CLAUDE_MAX_OUTPUT_TOKENS=2048
TURN_TOKEN_LIMIT=60000
CLAUDE_DAILY_TOKEN_LIMIT=300000

# Optional debugging
SAVE_LAST_TURN=0
```

The application requires the Gemini configuration. Claude is enabled when both `CLAUDE_MODEL` and `ANTHROPIC_API_KEY` are provided.

`PRIMARY_PROVIDER` controls which configured provider is attempted first.

### 5. Start the application

```bash
uvicorn main:app --host 127.0.0.1 --port 8000
```

The API will be available at:

```text
http://127.0.0.1:8000
```

## API Interface

The application exposes a single POST endpoint:

```text
POST /
```

Requests require bearer-token authentication:

```text
Authorization: Bearer your_agent_secret
```

### Ping Request

Used to check whether the agent is available.

```json
{
  "type": "ping"
}
```

Example response:

```json
{
  "ok": true,
  "agent": "digitask-agent (configured-model)"
}
```

### Turn Request

A turn request contains the conversation context, available tools, and external API configuration.

The main fields consumed by the agent are:

- `type`: Set to `turn`.
- `instructions`: System-level instructions supplied to the agent.
- `history`: Previous conversation messages.
- `message`: Current user message.
- `tools`: Available tool definitions, including names, descriptions, and input schemas.
- `tools_api`: External tool API configuration, including its base URL and authentication key.

The agent returns a response containing the generated reply and usage information.

## Configuration and Design Decisions

### LangChain Model Interface

The project uses LangChain's chat model initialization interface to work with different providers through a common interaction pattern.

This reduces provider-specific orchestration logic and makes provider selection more flexible.

### Dynamic Tool Definitions

Tool specifications are constructed from the tools supplied in each request rather than being permanently hardcoded into the model-binding step.

This allows the agent to work with the tools made available by the connected application.

### Asynchronous Execution

The implementation uses asynchronous model calls and HTTP requests. Independent tool calls can run concurrently, while timeouts prevent individual operations from running indefinitely.

### Provider Fallback

The agent maintains an ordered list of configured models. When a provider encounters an execution error, it can be placed into a temporary cooldown period before the next provider is attempted.

### Execution and Usage Management

Model calls, elapsed time, token usage, and estimated costs are tracked during each turn.

These controls help prevent an agent interaction from consuming unbounded execution time or model resources.

## Current Limitations

- The application depends on an external tool API; it does not implement the underlying business tools itself.
- Tool definitions and API configuration are supplied by the caller.
- The current implementation uses a fixed maximum number of model calls per turn.
- Token budgets and cooldown tracking are maintained in application memory.
- The Claude daily token counter is process-local rather than persistent across restarts.
- The API currently accepts request JSON directly rather than defining dedicated Pydantic request models.
- The repository does not currently include an automated test suite.

## Project Scope

DigiTask Agent explores the implementation of a tool-using LLM agent as a backend service.

The main focus is the orchestration layer: connecting language models to external tools, managing multi-step interactions, handling provider availability, and controlling execution resources.

It demonstrates practical backend engineering concepts involved in building AI agents that interact with external systems.