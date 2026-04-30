"""
Re-solve questions with bad answers (None, letters in Numerical, trailing dot).
Loads each affected question fresh, re-solves, updates checkpoint and portal.
"""

import json
import os
import re
import time
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

from exam_client import ExamClient
from solver import Solver, _build_messages, _parse_answer
from config import EXAM_URL, USERNAME, PASSWORD, MODEL

import litellm

# Questions to fix: (paper, 0-based index, reason)
TARGETS = [
    ("2025_P1_English", 28, "LETTER_IN_NUMERICAL"),   # Q29
    ("2025_P1_English", 29, "LETTER_IN_NUMERICAL"),   # Q30
    ("2025_P1_English", 31, "LETTER_IN_NUMERICAL"),   # Q32
    ("2025_P2_English",  6, "NULL"),                   # Q7
    ("2025_P1_Hindi",   12, "TRAILING_DOT"),           # Q13
    ("2025_P2_Hindi",    6, "NULL"),                   # Q7
]

NUMERICAL_EXTRA = (
    "\n\nCRITICAL REMINDER: This is a NUMERICAL question. "
    "Your answer MUST be a number (integer or decimal), NOT a letter like A/B/C/D. "
    "Output ONLY: {\"answer\": \"<the_number>\"}"
)


def solve_numerical_strict(model: str, images_b64: list, max_retries: int = 6):
    """Like Solver.solve but appends extra numerical reminder and rejects letter answers."""
    messages = _build_messages("Numerical", images_b64)
    # Inject extra reminder into the last user message
    last_content = messages[-1]["content"]
    last_content[-1]["text"] += NUMERICAL_EXTRA

    for attempt in range(max_retries):
        try:
            response = litellm.completion(
                model=model,
                messages=messages,
                temperature=0.0,
                max_tokens=1024,
            )
            raw = response.choices[0].message.content or ""
            ans = _parse_answer(raw, "Numerical")
            # Reject if still a letter
            if isinstance(ans, str) and ans.upper() in {"A", "B", "C", "D"}:
                print(f"    Still got letter '{ans}', retrying with next key...")
                _rotate_key()
                time.sleep(2)
                continue
            return ans
        except litellm.RateLimitError:
            _rotate_key()
            time.sleep(2)
        except Exception as e:
            print(f"    Error: {e}")
            time.sleep(3)
    return None


_key_idx = 0
_key_pool = []
for _i in ["", "_2", "_3", "_4", "_5"]:
    _k = os.getenv(f"GROQ_API_KEY{_i}", "")
    if _k:
        _key_pool.append(_k)


def _rotate_key():
    global _key_idx
    _key_idx = (_key_idx + 1) % len(_key_pool)
    os.environ["GROQ_API_KEY"] = _key_pool[_key_idx]
    print(f"    Rotated to key #{_key_idx + 1}")


def main():
    solver = Solver(MODEL)
    clients = {}  # paper -> ExamClient (logged in)

    # Group targets by paper
    by_paper: dict[str, list] = {}
    for paper, idx, reason in TARGETS:
        by_paper.setdefault(paper, []).append((idx, reason))

    for paper, items in by_paper.items():
        print(f"\n{'='*50}")
        print(f"  Paper: {paper}  ({len(items)} fixes)")
        print(f"{'='*50}")

        # Login
        client = ExamClient(EXAM_URL, USERNAME, PASSWORD, paper)
        if not client.login():
            print(f"  ERROR: Login failed for {paper}")
            continue
        client.get_session()

        # Load checkpoint
        cp_path = Path(f"answers_{paper}.json")
        checkpoint = json.loads(cp_path.read_text(encoding="utf-8"))
        cp_map = {r["index"]: i for i, r in enumerate(checkpoint)}

        for idx, reason in sorted(items):
            qnum = idx + 1
            print(f"\n  Q{qnum:03d} [{reason}]")

            # Fetch question (required before save)
            try:
                qdata = client.get_question(idx)
            except Exception as e:
                print(f"    fetch error: {e}")
                continue

            q = qdata.get("question", qdata)
            question_id = q.get("question_id") or q.get("uid") or str(idx)
            question_type = q.get("question_type", "MCQ-Single")

            # Download images
            try:
                images_b64 = client.get_all_question_images_b64(qdata)
            except Exception as e:
                print(f"    image error: {e}")
                continue

            # Solve with appropriate method
            if question_type == "Numerical":
                answer = solve_numerical_strict(MODEL, images_b64)
            else:
                answer = solver.solve(question_type, images_b64)

            print(f"    type={question_type}  answer={answer!r}")

            if answer is None:
                print(f"    Still None — skipping save")
                continue

            # Save to portal
            ok = client.save_answer(question_id, answer)
            print(f"    Portal save: {'OK' if ok else 'FAILED'}")

            # Update checkpoint
            if idx in cp_map:
                checkpoint[cp_map[idx]]["answer"] = answer
            else:
                checkpoint.append({"index": idx, "question_id": question_id,
                                   "question_type": question_type, "answer": answer})

            cp_path.write_text(json.dumps(checkpoint, indent=2, default=str), encoding="utf-8")
            time.sleep(3)

    print("\n\nDone. Checkpoints updated.")


if __name__ == "__main__":
    main()
