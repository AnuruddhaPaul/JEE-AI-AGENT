"""
SAT Exam Agent — orchestrator for sat-image.onrender.com

The SAT has 4 sequential modules that must be submitted one at a time:
  Module 0: Reading & Writing, Module 1  (27 Qs, indices 0–26)
  Module 1: Reading & Writing, Module 2  (27 Qs, indices 27–53)
  Module 2: Math, Module 1               (22 Qs, indices 54–75)
  Module 3: Math, Module 2               (22 Qs, indices 76–97)

Question types:
  multiple_choice    -> answer "A"|"B"|"C"|"D"  (same as JEE MCQ-Single)
  student_produced   -> answer numeric string    (same as JEE Numerical)

Images: some questions have image_required=True with an image_path field.
        Others are pure text.

Usage:
  python sat_agent.py [--submit] [--test 4]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import litellm

from sat_client import SATClient
from solver import Solver, _parse_answer, SYSTEM_PROMPT

litellm.set_verbose = False

SAT_URL   = "https://sat-image.onrender.com"
USERNAME  = "agent_1"
PASSWORD  = "password"

# SAT-specific system prompt
SAT_SYSTEM_PROMPT = (
    "You are an expert SAT exam solver. "
    "You will see SAT Digital Exam questions (Reading & Writing and Math sections). "
    "Follow the EXACT structured format given. "
    "Be concise and precise. Always end with ===ANSWER=== and the JSON. No text after JSON."
)

# Per-type instructions (reuses JEE structure, adapted for SAT)
SAT_INSTRUCTIONS = {
    "multiple_choice": (
        "TYPE: SAT Multiple Choice (exactly ONE of A/B/C/D)\n\n"
        "Use this EXACT format:\n"
        "A: <correct/wrong> — <one-line reason>\n"
        "B: <correct/wrong> — <one-line reason>\n"
        "C: <correct/wrong> — <one-line reason>\n"
        "D: <correct/wrong> — <one-line reason>\n"
        "ANSWER: <letter> (because <brief justification>)\n"
        "===ANSWER===\n"
        '{"answer": "<letter>"}'
    ),
    "student_produced": (
        "TYPE: SAT Student-Produced Response (enter a NUMBER)\n\n"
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
# Alias
SAT_INSTRUCTIONS["student_produced_response"] = SAT_INSTRUCTIONS["student_produced"]


def _map_question_type(sat_type: str) -> str:
    """Map SAT question type to our internal type for _parse_answer."""
    if sat_type in ("student_produced", "student_produced_response"):
        return "Numerical"
    return "MCQ-Single"  # multiple_choice


def _build_sat_text_messages(question_type: str, prompt: str,
                              choices: dict | None) -> list[dict]:
    """Build text-only messages for SAT questions (no image)."""
    instruction = SAT_INSTRUCTIONS.get(question_type, SAT_INSTRUCTIONS["multiple_choice"])
    opts_block = ""
    if choices:
        opts_block = "\nAnswer choices:\n" + "\n".join(
            f"  ({k}) {v}" for k, v in sorted(choices.items()) if v
        )

    user_msg = (
        f"Solve this SAT exam question.\n\n"
        f"{instruction}\n\n"
        f"Question:\n{prompt}"
        f"{opts_block}\n\n"
        "Now solve using the EXACT structured format above. "
        "End with ===ANSWER=== and the JSON. Do NOT add any text after the JSON."
    )
    return [
        {"role": "system", "content": SAT_SYSTEM_PROMPT},
        {"role": "user",   "content": user_msg},
    ]


def _build_sat_image_messages(question_type: str, prompt: str,
                               choices: dict | None, image_b64: str) -> list[dict]:
    """Build vision messages for SAT questions that require an image."""
    instruction = SAT_INSTRUCTIONS.get(question_type, SAT_INSTRUCTIONS["multiple_choice"])
    opts_block = ""
    if choices:
        opts_block = "\nAnswer choices:\n" + "\n".join(
            f"  ({k}) {v}" for k, v in sorted(choices.items()) if v
        )

    content = [
        {
            "type": "text",
            "text": (
                f"Solve this SAT exam question.\n\n"
                f"{instruction}\n\n"
                f"Question:\n{prompt}"
                f"{opts_block}\n\n"
                "A graph/figure is shown below. Use it to answer the question."
            ),
        },
        {
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{image_b64}"},
        },
        {
            "type": "text",
            "text": (
                "Now solve using the EXACT structured format above. "
                "End with ===ANSWER=== and the JSON. Do NOT add any text after the JSON."
            ),
        },
    ]
    return [
        {"role": "system", "content": SAT_SYSTEM_PROMPT},
        {"role": "user",   "content": content},
    ]


def run_sat_exam(
    practice_test: int = 4,
    submit: bool = False,
    model: str = "groq/meta-llama/llama-4-scout-17b-16e-instruct",
    delay: float = 2.0,
) -> dict:
    print(f"\n{'='*60}")
    print(f"  SAT Practice Test {practice_test}")
    print(f"  Model : {model}")
    print(f"  Submit: {submit}")
    print(f"{'='*60}")

    client = SATClient(SAT_URL, USERNAME, PASSWORD, practice_test)
    solver = Solver(model, temperature=0.0, max_tokens=1024)

    # Login
    print("\n[1] Logging in...")
    if not client.login():
        print("ERROR: Login failed")
        return {}

    checkpoint_path = Path(f"sat_answers_test{practice_test}.json")
    checkpoint: dict[int, dict] = {}
    if checkpoint_path.exists():
        try:
            saved = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            checkpoint = {r["index"]: r for r in saved if r.get("answer") is not None}
            print(f"  Resuming: {len(checkpoint)} already answered")
        except Exception:
            pass

    all_results: list[dict] = list(checkpoint.values())
    total = client.total_questions
    print(f"  Total questions: {total} across 4 modules")

    # Module loop: 4 modules, submit each before proceeding
    module_ranges = client.module_ranges
    for mod_str, mod_info in sorted(module_ranges.items(), key=lambda x: int(x[0])):
        mod_idx   = int(mod_str)
        start_idx = mod_info["start"]
        end_idx   = mod_info["end"]
        count     = mod_info["count"]

        # Refresh session to see which module we're currently on
        client._refresh_session()
        if client.current_module_index > mod_idx:
            print(f"\n  Module {mod_idx+1}: already submitted, skipping")
            continue

        mod_name = client._session_data.get("current_module_name", f"Module {mod_idx+1}")
        mod_num  = client._session_data.get("current_module_num", mod_idx+1)
        print(f"\n[Module {mod_idx+1}] {mod_name} (Module {mod_num}) — {count} questions (Q{start_idx+1}–Q{end_idx})")

        for idx in range(start_idx, end_idx):
            # Checkpoint hit
            if idx in checkpoint:
                saved = checkpoint[idx]
                try:
                    client.get_question(idx)
                except Exception:
                    pass
                client.save_answer(saved["question_id"], saved["answer"])
                sys.stdout.write(f"  Q{idx+1:03d}/{total}  [checkpoint] answer={saved['answer']}\n")
                time.sleep(0.5)
                continue

            sys.stdout.write(f"  Q{idx+1:03d}/{total}  ")
            sys.stdout.flush()

            # Fetch question
            qdata = None
            for attempt in range(3):
                try:
                    qdata = client.get_question(idx)
                    break
                except Exception as e:
                    if attempt == 2:
                        print(f"fetch error: {e}")
                    time.sleep(1)

            if not qdata:
                all_results.append({"index": idx, "answer": None, "question_id": None})
                continue

            q = qdata.get("question", qdata)
            question_id   = q.get("question_id", str(idx))
            question_type = q.get("question_type", "multiple_choice")
            prompt_text   = q.get("prompt", "")
            choices       = q.get("choices")       # dict or None (SPR has no choices)
            image_required = q.get("image_required", False)
            image_path     = q.get("image_path", "")

            # Map to internal type for parsing
            internal_type = _map_question_type(question_type)

            answer = None
            try:
                if image_required and image_path:
                    # Vision path
                    try:
                        img_b64 = client.fetch_image_as_b64(image_path)
                        messages = _build_sat_image_messages(question_type, prompt_text, choices, img_b64)
                    except Exception as e:
                        print(f"  [Image] Failed {image_path}: {e} — falling back to text")
                        messages = _build_sat_text_messages(question_type, prompt_text, choices)
                        image_required = False  # use text path below
                else:
                    messages = _build_sat_text_messages(question_type, prompt_text, choices)

                # Call model via Solver's rate-limit logic
                answer = solver._call_with_retry(messages, internal_type)
            except Exception as e:
                print(f"  solve error: {e}")

            sys.stdout.write(f"type={question_type:<22} answer={str(answer):<15}\n")

            if answer is not None:
                client.save_answer(question_id, answer)

            entry = {
                "index": idx, "question_id": question_id,
                "question_type": question_type, "answer": answer,
                "module": mod_idx,
            }
            all_results.append(entry)
            checkpoint_path.write_text(json.dumps(all_results, indent=2, default=str), encoding="utf-8")
            time.sleep(delay)

        # Submit module after all questions answered
        if submit:
            print(f"\n  Submitting Module {mod_idx+1}...")
            try:
                result = client.submit_module()
                answered_in_mod = result.get("statistics", {}).get("answered", "?")
                print(f"  Module {mod_idx+1} submitted: {answered_in_mod} answered")
                time.sleep(2)
            except Exception as e:
                print(f"  Module submit error: {e}")
        else:
            print(f"\n  (Skipping module {mod_idx+1} submission — pass --submit to submit)")

    # Final submission
    stats: dict = {}
    if submit:
        print("\n[Final] Submitting full exam...")
        try:
            stats = client.submit_exam()
            print(f"  Final result: {stats}")
        except Exception as e:
            print(f"  Submit error: {e}")

    answered = sum(1 for r in all_results if r.get("answer") is not None)
    print(f"\n  Done. Answered {answered}/{total}")

    out = checkpoint_path
    out.write_text(json.dumps(all_results, indent=2, default=str), encoding="utf-8")
    print(f"  Answers saved -> {out.name}")
    return {"results": all_results, "stats": stats}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SAT Exam Agent")
    parser.add_argument("--test", type=int, default=4, help="Practice test number")
    parser.add_argument("--submit", action="store_true", help="Submit modules and final exam")
    parser.add_argument("--list", action="store_true", help="List available practice tests")
    args = parser.parse_args()

    if args.list:
        tests = SATClient.get_available_tests(SAT_URL)
        print(f"Available SAT practice tests: {tests}")
    else:
        run_sat_exam(practice_test=args.test, submit=args.submit)
