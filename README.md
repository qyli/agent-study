# Agent Study

A minimal Python project for AI agent development using the OpenAI SDK.

## Requirements

- Python 3.15+

## Setup

```bash
cd ~/project/agent-study
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

## Run an interactive chat

After configuring an OpenAI model or a running local Ollama model, start the CLI:

```bash
python -m agent_study.main
```

Enter a message to chat. Type `exit` or `quit` to stop; the conversation history is sent on each turn.

The OpenAI SDK reads `OPENAI_API_KEY` from the process environment. This project also accepts the key from the local `config` file; keep real credentials out of tracked files.

## Chat model configuration

Copy `config.example` to `config` in the project working directory and set `LLM_MODEL` and `OPENAI_API_KEY`. The local `config` file is ignored by Git. Environment variables override values from the config file. If no project `config` exists, the loader checks `~/config`.

To use local Ollama instead, set `LLM_PROVIDER = "ollama"`, set `LLM_MODEL` to a model already installed in Ollama, and use the default endpoint `http://localhost:11434/v1` or set `OLLAMA_BASE_URL`.

Example call:

```python
from agent_study.models import LLMClient

with LLMClient() as model:
    response = model.chat([
        {"role": "user", "content": "Say hello."},
    ])
    print(response.choices[0].message.content)
```

## Register and call tools

`ToolManager` keeps each tool's unique name, model-facing description, JSON
parameter schema, and Python handler together. Descriptions should tell the
model what the tool does and when to use it. The manager validates arguments
against the schema before calling a handler. `Agent` provides the model/tool
loop: it sends the registered schemas to the model, runs requested tools, and
returns their results to the model for a final response.

```python
from agent_study.models import LLMClient
from agent_study.tools import Agent, ToolManager

tools = ToolManager()
tools.register(
    name="lookup_status",
    description="Look up the current status for a known job ID. Use this when the user asks about a job's status.",
    parameters={
        "type": "object",
        "properties": {"job_id": {"type": "string", "description": "Job identifier"}},
        "required": ["job_id"],
        "additionalProperties": False,
    },
    handler=lambda args: {"job_id": args["job_id"], "status": "in_progress"},
)

with LLMClient() as model:
    agent = Agent(model, tools)
    answer = agent.invoke([{"role": "user", "content": "查一下 job-123 的状态"}])
    print(answer)
```

Replace the example handler with the function that performs the actual search
or API request. Keep credentials and authorization checks inside that function
or its API client; never trust model-generated arguments as proof of access.

### Live web search with SerpApi

Add your SerpApi key to the project `config` file (copied from `config.example`)
or export `SERPAPI_API_KEY` in the environment. Environment configuration takes
precedence over the file. The key is required only when a search is executed.
Choose the default engine with `SERPAPI_ENGINE = "google"`, `"baidu"`, or `"bing"`;
Google is the default. The model may also select an engine per search call.

```python
from agent_study.models import LLMClient
from agent_study.tools import Agent, ToolManager, register_serpapi_search

tools = ToolManager()
register_serpapi_search(tools)

with LLMClient() as model:
    agent = Agent(model, tools)
    answer = agent.invoke([
        {"role": "user", "content": "搜索今天的 AI 行业新闻"},
    ])
    print(answer)
```

The tool prioritizes a direct answer from SerpApi's `answer_box` or
`knowledge_graph`. If neither contains a usable answer, it falls back to the
first three organic results with their titles, URLs, and snippets. It
accepts optional `engine`, `num_results` (1-10), `language`, `country`, and
`location` arguments when the model needs a different engine or localized results.
If SerpApi reports an error or returns no usable answer/results, the tool raises
`SearchError`; `ReactAgent` propagates tool errors directly instead of sending
failure details back to the model.

### ReAct agent

`ReactAgent` uses the text-based `Thought` / `Action` / `Observation` loop and
the `REACT_PROMPT_TEMPLATE`. Tool actions use JSON arguments inside the
`tool_name[{...}]` form; the model ends with `Finish[answer]`.

```python
from agent_study.models import LLMClient
from agent_study.tools import ReactAgent, ToolManager, register_serpapi_search

tools = ToolManager()
register_serpapi_search(tools)

with LLMClient() as model:
    agent = ReactAgent(model, tools)
    print(agent.invoke("搜索英伟达最新的 GPU 产品信息"))
```

### AutoGen AgentChat

Install the optional integration with `python -m pip install -e '.[autogen]'`.
The adapter reads the existing `LLM_PROVIDER`, `LLM_MODEL` and provider
credentials from `config` or the environment. For Ollama, use its OpenAI
compatible endpoint and a model that supports tool calling if using tools.

```python
import asyncio
from agent_study.autogen import create_autogen_agent, create_model_client

async def main():
    client = create_model_client()
    try:
        agent = create_autogen_agent(client)
        result = await agent.run(task="介绍一下 AutoGen")
        print(result.messages[-1].content)
    finally:
        await client.close()

asyncio.run(main())
```

### LangGraph

Install with `python -m pip install -e '.[langgraph]'`. The graph reads the
same model configuration as the other agents and can reuse registered tools.

```python
from agent_study.langgraph import create_graph
from agent_study.tools import ToolManager, register_serpapi_search

tools = ToolManager()
register_serpapi_search(tools)
graph = create_graph(tools)
result = graph.invoke({"messages": [("user", "搜索河南博物院开放时间")]})
print(result["messages"][-1].content)
```

The graph routes model tool calls through `ToolManager`; tool errors propagate
to the caller. Use a model that supports function calling when enabling tools.
