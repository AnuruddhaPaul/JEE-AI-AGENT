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
    "You are an expert JEE Advanced exam solver (Physics, Chemistry, Mathematics).\n"
    "Solve carefully and rigorously. Think extensively before committing to an answer.\n"
    "\n"
    "Workflow you MUST follow for every question:\n"
    "  1. UNDERSTAND  — restate what is asked and list given data, units, and constraints.\n"
    "  2. PLAN        — choose the principle, formula, or theorem; note units and assumptions.\n"
    "  3. SOLVE       — derive step by step; show key algebra / chemistry / logic.\n"
    "  4. VERIFY      — re-derive critical steps a second way (alternative method,\n"
    "                   substitution back, dimensional analysis, limiting/special case).\n"
    "  5. ELIMINATE   — for every option you did NOT pick, state the SPECIFIC reason it\n"
    "                   is wrong (numerical mismatch, wrong sign, violates a law, wrong\n"
    "                   pairing, etc.). 'Looks similar' or 'close but not equal' is NOT\n"
    "                   a reason — name the concrete failure.\n"
    "  6. RE-VERIFY   — re-check the chosen answer once more against the question\n"
    "                   statement and your derivation. If a discrepancy appears, redo\n"
    "                   the affected step before committing.\n"
    "  7. FINAL       — emit the ===ANSWER=== block in EXACTLY the required JSON shape.\n"
    "                   No prose, markdown, or text after the JSON.\n"
    "\n"
    "Be thorough in steps 1-6. Be exact in step 7.\n"
    "\n"
    "Final-answer JSON shape (must match the question type EXACTLY):\n"
    "  - Single-correct MCQ : {\"answer\": \"B\"}            (one letter A/B/C/D)\n"
    "  - Multi-correct MCQ  : {\"answer\": [\"A\", \"C\"]}     (list of letters, alphabetical, deduped)\n"
    "  - Matching/List      : {\"answer\": \"C\"}            (one letter A/B/C/D)\n"
    "  - Numerical          : {\"answer\": \"3.14\"}         (number as string; integer or decimal)\n"
)

# ── Per-type structured templates ────────────────────────────────────────────
# Each template walks the full UNDERSTAND → PLAN → SOLVE → VERIFY → ELIMINATE →
# RE-VERIFY → FINAL workflow. The model is expected to think extensively in the
# earlier sections and emit the strict JSON shape only after ===ANSWER===.
TYPE_INSTRUCTIONS = {
    "MCQ-Single": (
        "TYPE: MCQ Single Correct (exactly ONE of A/B/C/D)\n"
        "\n"
        "Use this EXACT structure:\n"
        "\n"
        "UNDERSTAND: <restate the question; list given data, units, and what is asked>\n"
        "PLAN: <principle/formula/theorem; key assumptions; units>\n"
        "SOLVE:\n"
        "  <step-by-step derivation; show the algebra/chemistry/logic that matters>\n"
        "VERIFY: <re-derive the critical step a second way OR substitute back OR\n"
        "         check dimensions/limits to confirm the result is consistent>\n"
        "ELIMINATE: for EACH of the three options you did NOT pick, give the SPECIFIC\n"
        "  concrete reason it is wrong:\n"
        "  - <wrong-letter-1>: <specific failure — wrong number/sign/law/definition>\n"
        "  - <wrong-letter-2>: <specific failure>\n"
        "  - <wrong-letter-3>: <specific failure>\n"
        "RE-VERIFY: <re-check the chosen letter against the question statement once\n"
        "           more; if anything is off, redo and update before the final block>\n"
        "\n"
        "===ANSWER===\n"
        '{"answer": "<A|B|C|D>"}\n'
        "\n"
        "STRICT: the JSON value MUST be a single uppercase letter A, B, C, or D as a\n"
        "string. No prose, markdown, or text after the JSON."
    ),
    "MCQ-Multiple": (
        "TYPE: MCQ Multiple Correct (ONE or MORE of A/B/C/D may be correct)\n"
        "\n"
        "Use this EXACT structure:\n"
        "\n"
        "UNDERSTAND: <restate the question; list given data, units, and what is asked>\n"
        "PLAN: <principle/formula/theorem; key assumptions; units>\n"
        "SOLVE:\n"
        "  <work out the underlying result(s) needed to judge each option>\n"
        "VERIFY: for EACH option independently, evaluate truth and confirm via a second\n"
        "        check (alt method, substitution, limit/dimension):\n"
        "  - A: CORRECT/WRONG — <reason + verification>\n"
        "  - B: CORRECT/WRONG — <reason + verification>\n"
        "  - C: CORRECT/WRONG — <reason + verification>\n"
        "  - D: CORRECT/WRONG — <reason + verification>\n"
        "ELIMINATE: for every option marked WRONG above, restate the SPECIFIC concrete\n"
        "  failure (wrong number/sign/law/definition; not 'looks similar').\n"
        "RE-VERIFY: re-check each option you marked CORRECT against the question once\n"
        "           more; if anything is off, redo and update before the final block.\n"
        "\n"
        "===ANSWER===\n"
        '{"answer": ["<letter>", ...]}\n'
        "\n"
        "STRICT: the JSON value MUST be a JSON array of distinct uppercase letters\n"
        "from {A,B,C,D}, in alphabetical order (e.g. [\"A\",\"C\"]). At least one\n"
        "letter. No prose, markdown, or text after the JSON."
    ),
    "Matching": (
        "TYPE: Matching / List Match (choose ONE option A/B/C/D).\n"
        "Each option gives a complete set of pair-matches (e.g. P->1, Q->2, ...).\n"
        "\n"
        "Use this EXACT structure:\n"
        "\n"
        "UNDERSTAND: <restate the two lists; note any constraints on the matches>\n"
        "PLAN: <how each item in the left list will be matched; relevant principle>\n"
        "SOLVE:\n"
        "  <determine the correct match for each left-list item independently>\n"
        "VERIFY: <re-check each pairing via a second argument or by cross-checking\n"
        "         that no item is double-assigned in a way the question forbids>\n"
        "ELIMINATE: for EACH of the three options you did NOT pick, identify the\n"
        "  SPECIFIC pair inside that option that is wrong and why:\n"
        "  - <wrong-letter-1>: <the bad pair, e.g. 'P->3 is wrong because ...'>\n"
        "  - <wrong-letter-2>: <the bad pair>\n"
        "  - <wrong-letter-3>: <the bad pair>\n"
        "RE-VERIFY: <re-check that every pair in the chosen option is correct>\n"
        "\n"
        "===ANSWER===\n"
        '{"answer": "<A|B|C|D>"}\n'
        "\n"
        "STRICT: the JSON value MUST be a single uppercase letter A, B, C, or D as a\n"
        "string. No prose, markdown, or text after the JSON."
    ),
    "Numerical": (
        "TYPE: Numerical Answer (a NUMBER — integer or decimal, can be negative).\n"
        "\n"
        "Use this EXACT structure:\n"
        "\n"
        "UNDERSTAND: <restate the question; list given data, units, and what is asked>\n"
        "PLAN: <principle/formula/method; units; expected sign and order of magnitude>\n"
        "SOLVE:\n"
        "  <step-by-step calculation; keep intermediate values; track units>\n"
        "VERIFY: <re-derive via a SECOND independent method OR substitute the result\n"
        "         back into the original equation OR perform a dimensional and\n"
        "         limiting/special-case check; the second result MUST match>\n"
        "ELIMINATE: <list at least two plausible wrong answers a careless solver might\n"
        "  produce (off-by-factor, dropped sign, wrong unit conversion) and state\n"
        "  the SPECIFIC reason each is incorrect>\n"
        "RE-VERIFY: <one final re-check of the number against the question wording,\n"
        "            requested units, and required precision; round only at the end>\n"
        "\n"
        "===ANSWER===\n"
        '{"answer": "<number>"}\n'
        "\n"
        "STRICT: the JSON value MUST be a number rendered as a string (e.g. \"3.14\",\n"
        "\"-7\", \"100\"). NEVER a letter. No units, no symbols, no prose, no markdown,\n"
        "and no text after the JSON."
    ),
}


# ── Text-mode message builder (jee-text / sat-text portals) ─────────────────
def _build_text_messages(question_type: str, question_text: str,
                          options: dict[str, str] | None = None,
                          subject: str = "JEE Advanced") -> list[dict]:
    """
    Build messages for text-based portals (no images).
    options: {"A": "...", "B": "...", "C": "...", "D": "..."}  or None for Numerical.
    """
    instruction = TYPE_INSTRUCTIONS.get(question_type, TYPE_INSTRUCTIONS["MCQ-Single"])

    opts_block = ""
    if options:
        opts_block = "\n".join(f"  ({k}) {v}" for k, v in sorted(options.items()) if v)
        opts_block = f"\nAnswer options:\n{opts_block}"

    user_msg = (
        f"Solve this {subject} exam question.\n\n"
        f"{instruction}\n\n"
        f"Question:\n{question_text}"
        f"{opts_block}\n\n"
        "Now solve using the EXACT structured format above. "
        "End with ===ANSWER=== and the JSON. Do NOT add any text after the JSON."
    )

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": user_msg},
    ]


# ── Image-mode message builder ────────────────────────────────────────────────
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
            "Work through ALL sections in order: UNDERSTAND → PLAN → SOLVE → VERIFY\n"
            "→ ELIMINATE → RE-VERIFY → ===ANSWER===. Do NOT skip ELIMINATE or\n"
            "RE-VERIFY. For ELIMINATE, give a concrete reason each non-chosen option\n"
            "is wrong. End with ===ANSWER=== and the JSON in the exact required shape.\n"
            "Do NOT add any text, markdown, or commentary after the JSON."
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
        max_tokens: int | None = None,
    ):
        self.model = model
        self.temperature = temperature
        if max_tokens is not None:
            self.max_tokens = max_tokens
        elif model.startswith("groq/"):
            # Groq llama: bounded so extended reasoning doesn't blow TPM.
            self.max_tokens = 2048
        else:
            # Capable reasoners (gpt-5.2, claude, gemini, ...): give them room
            # to think through UNDERSTAND→…→RE-VERIFY without truncation.
            self.max_tokens = 8192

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
        Delegates retry/rotation logic to _call_with_retry.
        """
        messages = _build_messages(question_type, images_b64)
        return self._call_with_retry(messages, question_type, max_retries)

    def _call_with_retry(self, messages: list[dict], question_type: str,
                         max_retries: int = 12) -> Any:
        """
        Internal: call the LLM with pre-built messages and parse the answer.
        Handles rate-limit rotation identical to solve()/solve_text().
        """
        all_daily = 0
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
                        wait = max(wait, 45.0) if not is_daily else wait
                        print(f"  [Solver] All keys exhausted, waiting {wait:.0f}s...")
                    else:
                        wait = 3.0 if is_daily else min(wait, 5.0)
                else:
                    wait = max(wait, 5 * (2 ** attempt))
                kind = "TPD" if is_daily else "TPM"
                print(f"  [Solver] {kind} limit, waiting {wait:.1f}s (attempt {attempt+1}/{max_retries})")
                time.sleep(wait)

            except Exception as e:
                print(f"  [Solver] Error (type={question_type}): {e}")
                if attempt < max_retries - 1:
                    time.sleep(3)
                else:
                    return None
        return None

    def solve_text(self, question_type: str, question_text: str,
                   options: dict | None = None,
                   subject: str = "JEE Advanced",
                   max_retries: int = 12) -> Any:
        """
        Solve one question from text content (no images).
        For jee-text or sat portals where questions arrive as plain text.
        Delegates retry/rotation logic to _call_with_retry.
        """
        messages = _build_text_messages(question_type, question_text, options, subject)
        return self._call_with_retry(messages, question_type, max_retries)
        return None
