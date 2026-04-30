"""
LiteLLM-based vision solver for image-based exam questions.

Answer formats (matching portal's answer_handler.js):
  MCQ-Single  : "A" | "B" | "C" | "D"
  MCQ-Multiple: ["A", "C"]  (list, 1-4 options)
  Matching    : "A" | "B" | "C" | "D"  (treated as MCQ-Single)
  Numerical   : "3.14"  (string representation of the number)
"""

import json
import os
import re
import time
from typing import Any

import litellm
from dotenv import load_dotenv

load_dotenv()

litellm.set_verbose = False

# Build key pool from env: GROQ_API_KEY, GROQ_API_KEY_2, GROQ_API_KEY_3, ...
_KEY_POOL: list[str] = []
for _i in ["", "_2", "_3", "_4", "_5"]:
    _k = os.getenv(f"GROQ_API_KEY{_i}", "")
    if _k:
        _KEY_POOL.append(_k)
_current_key_idx = 0


def _next_groq_key() -> str:
    global _current_key_idx
    _current_key_idx = (_current_key_idx + 1) % len(_KEY_POOL)
    key = _KEY_POOL[_current_key_idx]
    os.environ["GROQ_API_KEY"] = key
    print(f"  [Solver] Rotated to Groq key #{_current_key_idx + 1}")
    return key

SYSTEM_PROMPT = (
    "You are an expert JEE Advanced exam solver with deep knowledge of "
    "Physics, Chemistry, and Mathematics. "
    "You will be shown question and option images from the exam. "
    "Reason step-by-step, then output ONLY a JSON answer block — no extra text."
)

TYPE_INSTRUCTIONS = {
    "MCQ-Single": (
        "QUESTION TYPE: MCQ Single Correct\n"
        "Exactly ONE of A, B, C, D is correct.\n"
        "Respond ONLY with this JSON (no other text):\n"
        '{"answer": "<letter>"}\n'
        'Example: {"answer": "B"}'
    ),
    "MCQ-Multiple": (
        "QUESTION TYPE: MCQ Multiple Correct\n"
        "One OR MORE of A, B, C, D are correct.\n"
        "Respond ONLY with this JSON (no other text):\n"
        '{"answer": ["<letter>", ...]}\n'
        'Example: {"answer": ["A", "C"]}'
    ),
    "Matching": (
        "QUESTION TYPE: Matching / List Match\n"
        "The options show complete match combinations (e.g. P→1,Q→2,R→3,S→4).\n"
        "Choose the SINGLE option (A/B/C/D) that has the correct match.\n"
        "Respond ONLY with this JSON (no other text):\n"
        '{"answer": "<letter>"}\n'
        'Example: {"answer": "C"}'
    ),
    "Numerical": (
        "QUESTION TYPE: Numerical Answer\n"
        "The answer is a number (integer or decimal, can be negative).\n"
        "Respond ONLY with this JSON (no other text):\n"
        '{"answer": "<number_as_string>"}\n'
        'Example: {"answer": "3.14"}'
    ),
}


def _build_messages(question_type: str, images_b64: list[str]) -> list[dict]:
    instruction = TYPE_INSTRUCTIONS.get(question_type, TYPE_INSTRUCTIONS["MCQ-Single"])

    content: list[dict] = [
        {"type": "text", "text": f"Solve this JEE Advanced exam question.\n\n{instruction}\n\nQuestion images follow:"},
    ]
    for b64 in images_b64:
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{b64}"},
        })
    content.append({"type": "text", "text": (
        "Now give your final answer.\n"
        "IMPORTANT: You MUST choose from the options shown in the images above (A, B, C, or D).\n"
        "Do NOT explain further. Output ONLY the JSON block:\n"
        + instruction
    )})

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]


def _parse_answer(raw_text: str, question_type: str) -> Any:
    # Strip markdown code fences
    raw_text = re.sub(r'```(?:json)?', '', raw_text).strip()

    # Try strict JSON first
    data = None
    for pattern in [
        r'\{[^{}]*"answer"\s*:[^{}]*\}',
        r'\{[^{}]*\}',
        r'\{.*?\}',
    ]:
        match = re.search(pattern, raw_text, re.DOTALL)
        if match:
            candidate = match.group()
            # Fix single quotes -> double quotes
            candidate_fixed = re.sub(r"'([^']*)'", r'"\1"', candidate)
            for attempt in [candidate_fixed, candidate]:
                try:
                    data = json.loads(attempt)
                    break
                except json.JSONDecodeError:
                    pass
        if data:
            break

    # Fallback: extract answer from plain text if JSON failed
    if data is None:
        if question_type == "Numerical":
            # For numerical, extract the last number (integer or decimal, possibly negative)
            nums = re.findall(r'-?\d+\.?\d*', raw_text)
            if nums:
                data = {"answer": nums[-1]}
            else:
                raise ValueError(f"No number found in: {raw_text!r}")
        else:
            # For MCQ types, extract option letters A-D
            letters = re.findall(r'\b([A-D])\b', raw_text.upper())
            if letters:
                if question_type == "MCQ-Multiple":
                    data = {"answer": list(dict.fromkeys(letters))}
                else:
                    data = {"answer": letters[0]}
            else:
                raise ValueError(f"No parseable answer in: {raw_text!r}")
    raw = data.get("answer")
    if raw is None:
        raise ValueError(f"'answer' key missing: {data}")

    VALID_OPTIONS = {"A", "B", "C", "D"}

    if question_type == "MCQ-Multiple":
        if isinstance(raw, list):
            letters = [str(x).strip().upper() for x in raw]
        else:
            letters = [x.strip().upper() for x in str(raw).replace(",", " ").split() if x.strip()]
        # Filter to only valid JEE options
        return [l for l in letters if l in VALID_OPTIONS] or None

    if question_type == "Numerical":
        return str(raw).strip()

    # MCQ-Single or Matching — must be single valid letter
    letter = str(raw).strip().upper()
    return letter if letter in VALID_OPTIONS else None


class Solver:
    def __init__(self, model: str, temperature: float = 0.0, max_tokens: int = 1024):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def solve(self, question_type: str, images_b64: list[str], max_retries: int = 6) -> Any:
        """
        Solve one question given its type and list of base64-encoded PNG images.
        Handles rate limits with exponential backoff. Returns parsed answer or None.
        """
        messages = _build_messages(question_type, images_b64)
        for attempt in range(max_retries):
            try:
                response = litellm.completion(
                    model=self.model,
                    messages=messages,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
                raw_text: str = response.choices[0].message.content or ""
                return _parse_answer(raw_text, question_type)
            except litellm.RateLimitError as e:
                if len(_KEY_POOL) > 1:
                    # Rotate to next key immediately before sleeping
                    _next_groq_key()
                    wait = 2.0  # short wait after key rotation
                else:
                    wait = 5 * (2 ** attempt)  # 5s, 10s, 20s, 40s, 80s, 160s
                    m = re.search(r'try again in (\d+(?:\.\d+)?)s', str(e))
                    if m:
                        wait = float(m.group(1)) + 1.0
                print(f"  [Solver] Rate limit, waiting {wait:.1f}s (attempt {attempt+1}/{max_retries})")
                time.sleep(wait)
            except Exception as e:
                print(f"  [Solver] Error (type={question_type}): {e}")
                if attempt < max_retries - 1:
                    time.sleep(3)
                else:
                    return None
        return None
