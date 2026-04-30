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
    "You are an expert JEE Advanced exam solver (Physics, Chemistry, Mathematics). "
    "You will see question and option images. "
    "Follow the EXACT structured format given for each question type. "
    "Be concise. Always end with ===ANSWER=== and the JSON. No text after JSON."
)

# ── Per-type structured templates ────────────────────────────────────────────
# Each template forces compact per-option evaluation so the model stays
# within ~600 tokens while still verifying every option before committing.
TYPE_INSTRUCTIONS = {
    "MCQ-Single": (
        "TYPE: MCQ Single Correct (exactly ONE of A/B/C/D)\n\n"
        "Use this EXACT format:\n"
        "A: <correct/wrong> — <one-line reason>\n"
        "B: <correct/wrong> — <one-line reason>\n"
        "C: <correct/wrong> — <one-line reason>\n"
        "D: <correct/wrong> — <one-line reason>\n"
        "ANSWER: <letter> (because <brief justification>)\n"
        "===ANSWER===\n"
        '{"answer": "<letter>"}'
    ),
    "MCQ-Multiple": (
        "TYPE: MCQ Multiple Correct (ONE or MORE of A/B/C/D)\n\n"
        "Evaluate EACH option independently. Use this EXACT format:\n"
        "A: CORRECT/WRONG — <one-line reason>\n"
        "B: CORRECT/WRONG — <one-line reason>\n"
        "C: CORRECT/WRONG — <one-line reason>\n"
        "D: CORRECT/WRONG — <one-line reason>\n"
        "SELECTED: <all correct letters>\n"
        "===ANSWER===\n"
        '{"answer": ["<letter>", ...]}'
    ),
    "Matching": (
        "TYPE: Matching/List Match (choose ONE option A/B/C/D)\n"
        "Each option gives a complete set of matches (P->1, Q->2, etc).\n\n"
        "Use this EXACT format:\n"
        "A: <correct/wrong> — <brief check of matches>\n"
        "B: <correct/wrong> — <brief check of matches>\n"
        "C: <correct/wrong> — <brief check of matches>\n"
        "D: <correct/wrong> — <brief check of matches>\n"
        "ANSWER: <letter>\n"
        "===ANSWER===\n"
        '{"answer": "<letter>"}'
    ),
    "Numerical": (
        "TYPE: Numerical Answer (a NUMBER — integer or decimal, can be negative)\n\n"
        "Use this EXACT format:\n"
        "APPROACH: <formula/method in one line>\n"
        "CALC: <key calculation steps, brief>\n"
        "RESULT: <number>\n"
        "VERIFY: <quick sanity check>\n"
        "===ANSWER===\n"
        '{"answer": "<number>"}\n\n'
        "CRITICAL: answer MUST be a number (e.g. '3.14', '-7', '100'). NEVER a letter."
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
            "Now solve using the EXACT structured format above.\n"
            "Evaluate each option carefully. End with ===ANSWER=== and the JSON.\n"
            "Do NOT add any text after the JSON."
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

    @staticmethod
    def _parse_wait(err_str: str) -> float:
        """
        Parse the 'try again in ...' wait time from a Groq rate-limit error.
        Handles both 'Xs' (TPM, seconds) and 'Xm Y.Zs' (TPD, minutes+seconds).
        Returns wait time in seconds, capped at 1800s (30 min).
        """
        # e.g. "try again in 28m2.38s"
        m = re.search(r'try again in (?:(\d+)m)?(\d+(?:\.\d+)?)s', err_str)
        if m:
            minutes = int(m.group(1)) if m.group(1) else 0
            seconds = float(m.group(2))
            return min(minutes * 60 + seconds + 2.0, 1800.0)
        # fallback
        return 5.0

    def solve(self, question_type: str, images_b64: list[str], max_retries: int = 12) -> Any:
        """
        Solve one question given its type and base64-encoded PNG images.
        Uses direct instruction prompt with ===ANSWER=== marker.
        Rotates through Groq API keys on rate limits, handling both TPM
        (per-minute) and TPD (per-day) limits with proper wait extraction.
        """
        messages = _build_messages(question_type, images_b64)
        all_daily = 0  # consecutive "all keys at daily limit" cycles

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
                err_str = str(e)
                is_daily = "per day" in err_str.lower() or "tokens per day" in err_str.lower()
                wait = self._parse_wait(err_str)

                if len(_KEY_POOL) > 1:
                    _next_groq_key()
                    completed_cycle = (attempt + 1) % len(_KEY_POOL) == 0

                    if completed_cycle:
                        all_daily += 1
                        if is_daily and wait > 60:
                            # All keys at daily TPD limit — wait for the parsed reset time
                            print(f"  [Solver] All keys at daily TPD limit. Waiting {wait:.0f}s for reset...")
                        else:
                            # TPM exhaustion on all keys — shorter wait
                            wait = max(wait, 45.0)
                            print(f"  [Solver] All keys TPM-exhausted, waiting {wait:.1f}s...")
                    else:
                        # Between keys in a cycle: short wait unless daily
                        if is_daily:
                            wait = 3.0  # rotate immediately, don't wait long per key
                        else:
                            wait = min(wait, 5.0)
                else:
                    # Single key — use parsed wait time
                    wait = max(wait, 5 * (2 ** attempt))

                kind = "TPD" if is_daily else "TPM"
                print(f"  [Solver] {kind} limit, key rotated, waiting {wait:.1f}s (attempt {attempt+1}/{max_retries})")
                time.sleep(wait)

            except Exception as e:
                print(f"  [Solver] Error (type={question_type}): {e}")
                if attempt < max_retries - 1:
                    time.sleep(3)
                else:
                    return None
        return None
