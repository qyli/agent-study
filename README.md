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

## Run

```bash
python -m agent_study.main
```

The SDK reads `OPENAI_API_KEY` from the environment when making API requests. Copy `.env.example` to `.env` for a reminder, then set your key securely; never commit `.env`.
