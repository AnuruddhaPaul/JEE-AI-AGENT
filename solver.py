"""
LiteLLM-based vision solver for image-based exam questions.

Answer formats (matching portal's answer_handler.js):
  MCQ-Single  : "A" | "B" | "C" | "D"
  MCQ-Multiple: ["A", "C"]  (list, 1-4 options)
  Matching    : "A" | "B" | "C" | "D"  (treated as MCQ-Single)
  Numerical   : "3.14"  (string representation of the number)

Prompt strategy: direct instruction (low token usage) with ===ANSWER=== marker.
  - Keeps token count low (~400-700 per response) to avoid TPM exhaustion
  - ===ANSWER=== marker lets parser extract JSON reliably
  - 4-key rotation handles rate limits without long waits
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

# ── Key pool ────────────────────────────────────────────────────────────────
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


# ── System prompt ────────────────────────────────────────────────────────────
SYSTEM_PROMPT = (
    "You are an expert JEE Advanced exam solver with deep knowledge of "
    "Physics, Chemistry, and Mathematics. "
    "You will be shown question and option images from the JEE Advanced exam. "
    "Reason step-by-step, then end your response with ===ANSWER=== followed by "
    "the JSON answer block. No text after the JSON."
)

# ── Per-type instructions ────────────────────────────────────────────────────
TYPE_INSTRUCTIONS = {
    "MCQ-Single": (
        "QUESTION TYPE: MCQ Single Correct\n"
        "Exactly ONE of A, B, C, D is correct.\n"
        "After reasoning, end with:\n"
        "===ANSWER===\n"
        '{"answer": "<letter>"}\n'
        'Example: ===ANSWER===\n{"answer": "B"}'
    ),
    "MCQ-Multiple": (
        "QUESTION TYPE: MCQ Multiple Correct\n"
        "One OR MORE of A, B, C, D are correct.\n"
        "After reasoning, end with:\n"
        "===ANSWER===\n"
        '{"answer": ["<letter>", ...]}\n'
        'Example: ===ANSWER===\n{"answer": ["A", "C"]}'
    ),
    "Matching": (
        "QUESTION TYPE: Matching / List Match\n"
        "The options show complete match combinations (e.g. P->1, Q->2, R->3, S->4).\n"
        "Choose the SINGLE option (A/B/C/D) with the correct match.\n"
        "After reasoning, end with:\n"
        "===ANSWER===\n"
        '{"answer": "<letter>"}\n'
        'Example: ===ANSWER===\n{"answer": "C"}'
    ),
    "Numerical": (
        "QUESTION TYPE: Numerical Answer\n"
        "The answer is a NUMBER (integer or decimal, can be negative). NOT a letter.\n"
        "After reasoning, end with:\n"
        "===ANSWER===\n"
        '{"answer": "<number_as_string>"}\n'
        'Example: ===ANSWER===\n{"answer": "3.14"}\n'
        "CRITICAL: answer must be a number like '42' or '-7.5', NEVER a letter like 'A'."
    ),
}


# ── Message builder ──────────────────────────────────────────────────────────
def _build_messages(question_type: str, images_b64: list[str]) -> list[dict]:
    instruction = TYPE_INSTRUCTIONS.get(question_type, TYPE_INSTRUCTIONS["MCQ-Single"])

    content: list[dict] = [
        {
            "type": "text",
            "text": f"Solve this JEE Advanced exam question.\n\n{instruction}\n\nQuestion images follow:",
        }
    ]

    for b64 in images_b64:
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{b64}"},
        })

    content.append({
        "type": "text",
        "text": (
            "Now reason through the problem and give your final answer.\n"
            "IMPORTANT: You MUST choose from the options shown (A, B, C, or D).\n"
            "End your response with EXACTLY:\n===ANSWER===\n"
            + _answer_template(question_type)
        ),
    })

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]


def _answer_template(question_type: str) -> str:
    return {
        "MCQ-Single":   '{"answer": "B"}',
        "MCQ-Multiple": '{"answer": ["A", "C"]}',
        "Matching":     '{"answer": "C"}',
        "Numerical":    '{"answer": "3.14"}',
    }.get(question_type, '{"answer": "B"}')


# ── Answer parser ────────────────────────────────────────────────────────────
def _parse_answer(raw_text: str, question_type: str) -> Any:
    raw_text = re.sub(r'```(?:json)?', '', raw_text).strip()

    # ── Priority 1: ===ANSWER=== marker ──────────────────────────────────
    marker_match = re.search(r'===ANSWER===\s*(.*)', raw_text, re.DOTALL)
    if marker_match:
        after = marker_match.group(1).strip()
        for pattern in [r'\{[^{}]*"answer"\s*:[^{}]*\}', r'\{[^{}]*\}', r'\{.*?\}']:
            m = re.search(pattern, after, re.DOTALL)
            if m:
                candidate = m.group()
                fixed = re.sub(r"'([^']*)'", r'"\1"', candidate)
                for attempt in [fixed, candidate]:
                    try:
                        data = json.loads(attempt)
                        if "answer" in data:
                            return _validate(data["answer"], question_type)
                    except json.JSONDecodeError:
                        pass

    # ── Priority 2: scan full response for JSON ───────────────────────────
    data = None
    for pattern in [r'\{[^{}]*"answer"\s*:[^{}]*\}', r'\{[^{}]*\}', r'\{.*?\}']:
        for m in re.finditer(pattern, raw_text, re.DOTALL):
            candidate = m.group()
            fixed = re.sub(r"'([^']*)'", r'"\1"', candidate)
            for attempt in [fixed, candidate]:
                try:
                    parsed = json.loads(attempt)
                    if "answer" in parsed:
                        data = parsed
                        break
                except json.JSONDecodeError:
                    pass
            if data:
                break
        if data:
            break

    # ── Priority 3: plain-text fallback ──────────────────────────────────
    if data is None:
        if question_type == "Numerical":
            nums = re.findall(r'-?\d+\.?\d*', raw_text)
            if nums:
                data = {"answer": nums[-1]}
            else:
                raise ValueError(f"No number found in: {raw_text!r}")
        else:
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
    return _validate(raw, question_type)


def _validate(raw: Any, question_type: str) -> Any:
    """Validate and normalise the parsed answer value."""
    VALID_OPTIONS = {"A", "B", "C", "D"}

    if question_type == "MCQ-Multiple":
        if isinstance(raw, list):
            letters = [str(x).strip().upper() for x in raw]
        else:
            letters = [x.strip().upper() for x in str(raw).replace(",", " ").split() if x.strip()]
        return [l for l in letters if l in VALID_OPTIONS] or None

    if question_type == "Numerical":
        val = str(raw).strip()
        if val.upper() in VALID_OPTIONS:
            return None   # reject letter answers for Numerical
        if val.endswith("."):
            val = val + "0"
        return val

    # MCQ-Single or Matching
    letter = str(raw).strip().upper()
    return letter if letter in VALID_OPTIONS else None


# ── Solver class ─────────────────────────────────────────────────────────────
class Solver:
    def __init__(
        self,
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def solve(self, question_type: str, images_b64: list[str], max_retries: int = 6) -> Any:
        """
        Solve one question given its type and base64-encoded PNG images.
        Uses direct instruction prompt with ===ANSWER=== marker.
        Rotates through 4 Groq API keys on rate limits.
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
                    _next_groq_key()
                    # After cycling through all keys once, pause 45s to let TPM refill
                    if (attempt + 1) % len(_KEY_POOL) == 0:
                        wait = 45.0
                        print(f"  [Solver] All keys exhausted, waiting {wait}s for TPM recovery...")
                    else:
                        wait = 2.0
                else:
                    wait = 5 * (2 ** attempt)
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
