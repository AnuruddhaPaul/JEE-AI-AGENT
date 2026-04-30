"""
LiteLLM-based vision solver for image-based exam questions.

Answer formats (matching portal's answer_handler.js):
  MCQ-Single  : "A" | "B" | "C" | "D"
  MCQ-Multiple: ["A", "C"]  (list, 1-4 options)
  Matching    : "A" | "B" | "C" | "D"  (treated as MCQ-Single)
  Numerical   : "3.14"  (string representation of the number)

Prompting strategy (3-phase chain-of-thought):
  PHASE 1 - THINK : Model reasons through the problem step-by-step
  PHASE 2 - VERIFY: Model cross-checks its reasoning and considers alternatives
  PHASE 3 - ANSWER: Model outputs ONLY the JSON block after ===ANSWER===

This separates reasoning from output so the model can think freely while
still producing a parseable final answer. max_tokens=4096 gives enough room
for full reasoning chains without truncation.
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
    "You are an expert JEE Advanced exam solver with deep expertise in "
    "Physics, Chemistry, and Mathematics at IIT-JEE level.\n"
    "You will be shown question images and option images from the JEE Advanced exam.\n\n"
    "Your process for every question:\n"
    "  STEP 1 - THINK: Read the question carefully. Work through the problem "
    "methodically using relevant formulas, concepts, and calculations.\n"
    "  STEP 2 - VERIFY: Cross-check your work. Reconsider each option. "
    "Make sure your reasoning is consistent and the answer makes physical/chemical/mathematical sense.\n"
    "  STEP 3 - ANSWER: After completing your analysis, output ONLY the final JSON "
    "block after the marker ===ANSWER===\n\n"
    "The ===ANSWER=== marker MUST appear in your response followed immediately by the JSON."
)

# ── Per-type instructions ────────────────────────────────────────────────────
TYPE_INSTRUCTIONS = {
    "MCQ-Single": (
        "QUESTION TYPE: MCQ Single Correct Answer\n"
        "Exactly ONE of A, B, C, D is correct.\n"
        "After your full reasoning and verification, end with:\n"
        "===ANSWER===\n"
        '{"answer": "<letter>"}\n\n'
        'Example ending: ===ANSWER===\n{"answer": "B"}'
    ),
    "MCQ-Multiple": (
        "QUESTION TYPE: MCQ Multiple Correct Answers\n"
        "One OR MORE of A, B, C, D are correct. Evaluate EACH option independently.\n"
        "After your full reasoning and verification of ALL options, end with:\n"
        "===ANSWER===\n"
        '{"answer": ["<letter>", ...]}\n\n'
        'Example ending: ===ANSWER===\n{"answer": ["A", "C"]}'
    ),
    "Matching": (
        "QUESTION TYPE: Matching / List Match\n"
        "The options show complete match combinations (e.g. P->1, Q->2, R->3, S->4).\n"
        "Choose the SINGLE option (A/B/C/D) whose matching is fully correct.\n"
        "After your full reasoning and verification, end with:\n"
        "===ANSWER===\n"
        '{"answer": "<letter>"}\n\n'
        'Example ending: ===ANSWER===\n{"answer": "C"}'
    ),
    "Numerical": (
        "QUESTION TYPE: Numerical Answer\n"
        "The answer is a NUMBER (integer or decimal, can be negative). "
        "NOT a letter. NOT an option label.\n"
        "After your full calculation and verification, end with:\n"
        "===ANSWER===\n"
        '{"answer": "<number_as_string>"}\n\n'
        'Example ending: ===ANSWER===\n{"answer": "3.14"}\n'
        "CRITICAL: For Numerical questions, answer must be a number like '42' or '-7.5', "
        "NEVER a letter like 'A' or 'B'."
    ),
}


# ── Message builder ──────────────────────────────────────────────────────────
def _build_messages(question_type: str, images_b64: list[str]) -> list[dict]:
    instruction = TYPE_INSTRUCTIONS.get(question_type, TYPE_INSTRUCTIONS["MCQ-Single"])

    # Opening: give context + type instruction
    content: list[dict] = [
        {
            "type": "text",
            "text": (
                f"Solve this JEE Advanced exam question.\n\n"
                f"{instruction}\n\n"
                f"Question images follow. Think carefully before answering:"
            ),
        }
    ]

    # Attach all question/option images
    for b64 in images_b64:
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{b64}"},
        })

    # Closing reminder — reinforces the 3-phase process and the marker
    content.append({
        "type": "text",
        "text": (
            "\n\nNow solve the question above:\n"
            "1. THINK through the problem step by step with full workings.\n"
            "2. VERIFY: re-examine each option / check your calculation.\n"
            "3. End your response with EXACTLY this format (no extra text after):\n\n"
            "===ANSWER===\n"
            + _answer_template(question_type)
        ),
    })

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]


def _answer_template(question_type: str) -> str:
    templates = {
        "MCQ-Single":   '{"answer": "B"}',
        "MCQ-Multiple": '{"answer": ["A", "C"]}',
        "Matching":     '{"answer": "C"}',
        "Numerical":    '{"answer": "3.14"}',
    }
    return templates.get(question_type, '{"answer": "B"}')


# ── Answer parser ────────────────────────────────────────────────────────────
def _parse_answer(raw_text: str, question_type: str) -> Any:
    # Strip markdown code fences
    raw_text = re.sub(r'```(?:json)?', '', raw_text).strip()

    # ── Priority 1: look for ===ANSWER=== marker ──────────────────────────
    marker_match = re.search(r'===ANSWER===\s*(.*)', raw_text, re.DOTALL)
    if marker_match:
        after_marker = marker_match.group(1).strip()
        # Try to parse JSON from the section after the marker
        for pattern in [r'\{[^{}]*"answer"\s*:[^{}]*\}', r'\{[^{}]*\}', r'\{.*?\}']:
            m = re.search(pattern, after_marker, re.DOTALL)
            if m:
                candidate = m.group()
                candidate_fixed = re.sub(r"'([^']*)'", r'"\1"', candidate)
                for attempt in [candidate_fixed, candidate]:
                    try:
                        data = json.loads(attempt)
                        if "answer" in data:
                            return _validate(data["answer"], question_type)
                    except json.JSONDecodeError:
                        pass

    # ── Priority 2: scan full response for JSON ───────────────────────────
    data = None
    for pattern in [
        r'\{[^{}]*"answer"\s*:[^{}]*\}',
        r'\{[^{}]*\}',
        r'\{.*?\}',
    ]:
        for m in re.finditer(pattern, raw_text, re.DOTALL):
            candidate = m.group()
            candidate_fixed = re.sub(r"'([^']*)'", r'"\1"', candidate)
            for attempt in [candidate_fixed, candidate]:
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
        # Reject letter answers for Numerical questions
        if val.upper() in VALID_OPTIONS:
            return None
        # Clean trailing dot
        if val.endswith("."):
            val = val + "0"
        return val

    # MCQ-Single or Matching — must be single valid letter
    letter = str(raw).strip().upper()
    return letter if letter in VALID_OPTIONS else None


# ── Solver class ─────────────────────────────────────────────────────────────
class Solver:
    def __init__(
        self,
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 4096,   # raised from 1024 — allows full reasoning chain
    ):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def solve(self, question_type: str, images_b64: list[str], max_retries: int = 6) -> Any:
        """
        Solve one question given its type and list of base64-encoded PNG images.
        Uses 3-phase chain-of-thought prompting:
          THINK -> VERIFY -> ===ANSWER=== {json}
        Handles rate limits by rotating API keys. Returns parsed answer or None.

        Token strategy:
          - First 4 attempts: full 4096 tokens (deep reasoning)
          - Last 2 attempts: fallback to 1536 tokens (lighter, faster, less TPM)
        """
        messages = _build_messages(question_type, images_b64)
        for attempt in range(max_retries):
            # Fallback to smaller token budget on last 2 attempts (all keys exhausted once)
            tokens = self.max_tokens if attempt < 4 else 1536
            try:
                response = litellm.completion(
                    model=self.model,
                    messages=messages,
                    temperature=self.temperature,
                    max_tokens=tokens,
                )
                raw_text: str = response.choices[0].message.content or ""
                finish_reason = response.choices[0].finish_reason

                # If response was cut off mid-reasoning, rotate key and retry
                if finish_reason == "length" and "===ANSWER===" not in raw_text:
                    print(f"  [Solver] Truncated before ===ANSWER===, rotating key...")
                    if len(_KEY_POOL) > 1:
                        _next_groq_key()
                    time.sleep(2)
                    continue

                return _parse_answer(raw_text, question_type)

            except litellm.RateLimitError as e:
                if len(_KEY_POOL) > 1:
                    _next_groq_key()
                    # Give each key 8s to partially recover TPM before trying next
                    wait = 8.0
                else:
                    wait = 15 * (2 ** attempt)
                    m = re.search(r'try again in (\d+(?:\.\d+)?)s', str(e))
                    if m:
                        wait = float(m.group(1)) + 1.0
                print(f"  [Solver] Rate limit, waiting {wait:.1f}s (attempt {attempt+1}/{max_retries})")
                time.sleep(wait)

            except Exception as e:
                print(f"  [Solver] Error (type={question_type}): {e}")
                if attempt < max_retries - 1:
                    if len(_KEY_POOL) > 1:
                        _next_groq_key()
                    time.sleep(5)
                else:
                    return None
        return None
