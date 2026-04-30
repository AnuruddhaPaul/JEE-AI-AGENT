"""
test_prompt.py — Test the structured CoT prompt on a few real questions.

Shows full raw model output so we can verify:
  1. The CoT format (per-option evaluation) is being followed
  2. The ===ANSWER=== marker is present
  3. The JSON is valid
  4. Token count stays reasonable

Usage:
  python test_prompt.py
"""

import json
import os
import re
import time
import litellm
from dotenv import load_dotenv
from exam_client import ExamClient
from solver import SYSTEM_PROMPT, TYPE_INSTRUCTIONS, _parse_answer, _build_messages

load_dotenv()
litellm.set_verbose = False

BASE_URL   = "https://jee-image.onrender.com"
USERNAME   = "agent_1"
PASSWORD   = "password"
MODEL      = "groq/meta-llama/llama-4-scout-17b-16e-instruct"

# ── Load all available keys ──────────────────────────────────────────────────
KEY_POOL: list[str] = []
for _i in ["", "_2", "_3", "_4", "_5"]:
    _k = os.getenv(f"GROQ_API_KEY{_i}", "")
    if _k:
        KEY_POOL.append(_k)

print(f"Loaded {len(KEY_POOL)} API key(s)")
_key_idx = 0
os.environ["GROQ_API_KEY"] = KEY_POOL[0] if KEY_POOL else ""


def rotate_key():
    global _key_idx
    _key_idx = (_key_idx + 1) % len(KEY_POOL)
    os.environ["GROQ_API_KEY"] = KEY_POOL[_key_idx]
    print(f"  [Key] Rotated to key #{_key_idx + 1}")


def call_model(messages: list[dict], max_tokens: int = 1024) -> str:
    """Call model with retry/rotation, return raw text."""
    for attempt in range(8):
        try:
            resp = litellm.completion(
                model=MODEL,
                messages=messages,
                temperature=0.0,
                max_tokens=max_tokens,
            )
            raw = resp.choices[0].message.content or ""
            # Print token usage
            usage = getattr(resp, "usage", None)
            if usage:
                print(f"  [Tokens] prompt={usage.prompt_tokens}, completion={usage.completion_tokens}, total={usage.total_tokens}")
            return raw
        except litellm.RateLimitError as e:
            err_str = str(e)
            # Check for daily limit
            if "per day" in err_str.lower() or "daily" in err_str.lower() or "quota" in err_str.lower():
                print(f"  [Key #{_key_idx+1}] DAILY LIMIT — rotating key")
                rotate_key()
                time.sleep(2)
                continue
            # Extract wait time
            m = re.search(r'try again in (\d+(?:\.\d+)?)s', err_str)
            wait = float(m.group(1)) + 1.0 if m else 5.0
            if len(KEY_POOL) > 1:
                rotate_key()
                wait = min(wait, 3.0)
            print(f"  [Rate limit] Waiting {wait:.1f}s (attempt {attempt+1}/8)...")
            time.sleep(wait)
        except Exception as e:
            print(f"  [Error] {e}")
            if attempt < 7:
                time.sleep(3)
    return ""


def test_question(client: ExamClient, q_index: int, label: str):
    """Fetch question at index, run solver, show full output."""
    print(f"\n{'='*70}")
    print(f"  TEST: {label} (question index {q_index})")
    print(f"{'='*70}")

    try:
        qdata = client.get_question(q_index)
    except Exception as e:
        print(f"  [ERROR] Could not fetch question: {e}")
        return

    q = qdata.get("question", qdata)
    qtype  = q.get("question_type", "MCQ-Single")
    qid    = q.get("question_id", "?")
    print(f"  ID: {qid} | Type: {qtype}")

    # Fetch images
    images = client.get_all_question_images_b64(qdata)
    print(f"  Images: {len(images)}")
    if not images:
        print("  [SKIP] No images found")
        return

    # Build messages
    messages = _build_messages(qtype, images)

    # Call model
    print(f"\n--- RAW MODEL OUTPUT ---")
    raw = call_model(messages)
    if not raw:
        print("  [FAIL] Empty response from model")
        return

    print(raw)

    # Parse answer
    print(f"\n--- PARSED ANSWER ---")
    try:
        answer = _parse_answer(raw, qtype)
        print(f"  Answer: {answer!r}")
        if answer is None:
            print("  [WARNING] Answer is None (parsing failed or invalid format)")
        else:
            print(f"  [OK] Successfully parsed answer: {answer}")
    except Exception as e:
        print(f"  [ERROR] Parsing failed: {e}")

    # Check format compliance
    print(f"\n--- FORMAT CHECK ---")
    has_marker = "===ANSWER===" in raw
    has_json   = bool(re.search(r'\{[^{}]*"answer"[^{}]*\}', raw))
    ok_marker = "[OK]" if has_marker else "[MISSING]"
    ok_json   = "[OK]" if has_json   else "[MISSING]"
    print(f"  ===ANSWER=== marker: {ok_marker}")
    print(f"  JSON block present:  {ok_json}")

    if qtype == "MCQ-Multiple":
        per_opt = "[OK]" if ('CORRECT' in raw.upper() or 'WRONG' in raw.upper()) else "[MISSING]"
        print(f"  Per-option eval:     {per_opt}")
    elif qtype == "Numerical":
        print(f"  APPROACH present:    {'[OK]' if 'APPROACH' in raw.upper() else '[MISSING]'}")
        print(f"  CALC present:        {'[OK]' if 'CALC' in raw.upper() else '[MISSING]'}")
        print(f"  VERIFY present:      {'[OK]' if 'VERIFY' in raw.upper() else '[MISSING]'}")

    time.sleep(2)  # small pause between tests


def main():
    # Use paper 1 English for testing
    print(f"[Test] Connecting to {BASE_URL} ...")
    client = ExamClient(BASE_URL, USERNAME, PASSWORD, "2025_P1_English", debug=False)
    if not client.login():
        print("[FAIL] Login failed")
        return

    total = client.total_questions
    print(f"[Test] Paper has {total} questions")

    # Find questions of different types to test
    # We'll scan the first 10 questions to find one of each type
    type_map: dict[str, int] = {}
    print("\n[Test] Scanning questions to find types...")
    for i in range(min(30, total)):
        try:
            qdata = client.get_question(i)
            q = qdata.get("question", qdata)
            qtype = q.get("question_type", "MCQ-Single")
            if qtype not in type_map:
                type_map[qtype] = i
                print(f"  Q{i+1}: type={qtype} <- will use for test")
            if len(type_map) >= 4:
                break
        except Exception as e:
            print(f"  Q{i+1}: error={e}")
        time.sleep(0.3)

    print(f"\n[Test] Will test types: {list(type_map.keys())}")

    # Run test for each type
    for qtype, idx in type_map.items():
        test_question(client, idx, f"{qtype} test")

    print(f"\n{'='*70}")
    print("  ALL TESTS COMPLETE")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
