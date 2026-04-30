# JEE Exam Agent

An agentic LLM harness that autonomously logs into an online exam portal, fetches image-based questions, solves them using a vision-capable LLM via **LiteLLM**, saves answers, and submits the exam.

Designed to generalise across exam portals (JEE Advanced, SAT, etc.) by changing `EXAM_URL`.

---

## Architecture

```
jee_agent/
├── agent.py          # Orchestrator: login → solve loop → submit
├── exam_client.py    # HTTP client (login, question fetch, answer save, submit)
├── solver.py         # LiteLLM vision solver (supports all JEE question types)
├── config.py         # Env-based configuration
├── probe_api.py      # One-time API discovery script
├── requirements.txt
└── .env.example
```

### Agent flow

```
Login → get_session → for each question:
            get_question(idx)
            download images → base64
            LiteLLM(vision model) → parse answer
            save_answer(idx, answer)
        → submit_exam()
```

### Supported question types

| Type | Answer format |
|------|--------------|
| Numerical | float (e.g. `-3.14`) |
| MCQ Single Correct | one letter (e.g. `"B"`) |
| MCQ Multiple Correct | list of letters (e.g. `["A","C"]`) |
| Matching / Matrix Match | dict (e.g. `{"P":["1","3"],"Q":["2"]}`) |

---

## Setup

```bash
cd jee_agent
pip install -r requirements.txt
cp .env.example .env
# Edit .env with your credentials and API key
```

### `.env` keys

| Key | Description |
|-----|-------------|
| `EXAM_URL` | Portal URL (e.g. `https://jee-image.onrender.com`) |
| `EXAM_USERNAME` | Roll number / username |
| `EXAM_PASSWORD` | Exam password |
| `EXAM_PAPER` | Paper selection string |
| `LLM_MODEL` | Any LiteLLM model string (must support vision) |
| `ANTHROPIC_API_KEY` | If using Claude |
| `OPENAI_API_KEY` | If using GPT-4o / GPT-5.2 |
| `GEMINI_API_KEY` | If using Gemini |

---

## Usage

### 1. Probe the API (first time)

```bash
python probe_api.py
```

This discovers the login endpoint and question structure for the portal.

### 2. Dry-run (solve without submitting)

```bash
python agent.py
```

Answers are saved to `answers.json`. Useful for reviewing before committing.

### 3. Solve + Submit

```bash
python agent.py --submit
```

---

## Swapping models

Change `LLM_MODEL` in `.env` — no code changes needed:

```bash
LLM_MODEL=gpt-5.2              # OpenAI
LLM_MODEL=claude-opus-4-7      # Anthropic
LLM_MODEL=gemini/gemini-2.5-flash-preview  # Google
```

LiteLLM handles the API translation transparently.

---

## Generalising to other exams

To run against a different portal (e.g. SAT):

```bash
EXAM_URL=https://sat-exam.example.com python agent.py --submit
```

The agent auto-detects question types and image URLs from the API response.
