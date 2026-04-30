"""
JEE Exam Agent — orchestrator for a single paper.

Usage:
  python agent.py --paper 2025_P1_English [--submit] [--debug]
  python run_all_papers.py                  # run all 4 papers
"""

import argparse
import json
import sys
import time
from pathlib import Path

from exam_client import ExamClient
from solver import Solver
from config import EXAM_URL, USERNAME, PASSWORD, MODEL, DEBUG, RETRY_ATTEMPTS


def run_paper(
    exam_choice: str,
    submit: bool = False,
    debug: bool = DEBUG,
    delay: float = 3.0,  # 3s between questions (~1,153 tokens/q, well under 30k TPM)
) -> dict:
    print(f"\n{'='*60}")
    print(f"  Paper    : {exam_choice}")
    print(f"  Model    : {MODEL}")
    print(f"  Submit   : {submit}")
    print(f"{'='*60}")

    client = ExamClient(EXAM_URL, USERNAME, PASSWORD, exam_choice, debug=debug)
    solver = Solver(MODEL)

    # --- Login ---
    print("\n[1/4] Logging in...")
    if not client.login():
        print(f"ERROR: Login failed for {exam_choice}")
        return {}

    # --- Session ---
    print("\n[2/4] Fetching session...")
    session = client.get_session()
    total = client.total_questions
    print(f"  Total questions: {total}")
    if total == 0:
        print("ERROR: 0 questions. Check login.")
        return {}

    # --- Load checkpoint if exists ---
    checkpoint_path = Path(f"answers_{exam_choice}.json")
    checkpoint: dict[int, dict] = {}
    if checkpoint_path.exists():
        try:
            saved = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            checkpoint = {r["index"]: r for r in saved if r.get("answer") is not None}
            print(f"  Resuming from checkpoint: {len(checkpoint)} already answered")
        except Exception:
            pass

    # --- Solve ---
    print(f"\n[3/4] Solving {total} questions...")
    results: list[dict] = list(checkpoint.values())

    for idx in range(total):
        # Checkpoint hit — still must fetch the question to "serve" it in this session
        if idx in checkpoint:
            saved = checkpoint[idx]
            try:
                client.get_question(idx)  # serve the question in current session
            except Exception:
                pass
            client.save_answer(saved["question_id"], saved["answer"])
            sys.stdout.write(f"  Q{idx+1:03d}/{total}  [checkpoint] answer={saved['answer']}\n")
            time.sleep(1)
            continue

        sys.stdout.write(f"  Q{idx+1:03d}/{total}  ")
        sys.stdout.flush()

        # Fetch question
        qdata = None
        for attempt in range(RETRY_ATTEMPTS):
            try:
                qdata = client.get_question(idx)
                break
            except Exception as e:
                if attempt == RETRY_ATTEMPTS - 1:
                    print(f"fetch error: {e}")
                time.sleep(1)

        if not qdata:
            results.append({"index": idx, "answer": None, "question_id": None})
            continue

        q = qdata.get("question", qdata)
        question_id = q.get("question_id") or q.get("uid") or str(idx)
        question_type = q.get("question_type", "MCQ-Single")

        # Download images
        images_b64: list[str] = []
        for attempt in range(RETRY_ATTEMPTS):
            try:
                images_b64 = client.get_all_question_images_b64(qdata)
                break
            except Exception as e:
                if attempt == RETRY_ATTEMPTS - 1:
                    print(f"image error: {e}")
                time.sleep(1)

        # Solve
        answer = solver.solve(question_type, images_b64)
        sys.stdout.write(f"type={question_type:<12} answer={str(answer):<20}\n")

        # Save to portal
        if answer is not None:
            client.save_answer(question_id, answer)

        entry = {"index": idx, "question_id": question_id, "question_type": question_type, "answer": answer}
        results.append(entry)

        # Write checkpoint immediately after each question
        all_results = list(checkpoint.values()) + [r for r in results if r not in checkpoint.values()]
        checkpoint_path.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")

        time.sleep(delay)  # polite delay between questions

    # --- Save to disk ---
    out = Path(f"answers_{exam_choice}.json")
    out.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    print(f"\n  Answers saved -> {out.name}")

    # --- Submit ---
    stats: dict = {}
    if submit:
        print("\n[4/4] Submitting exam...")
        try:
            stats = client.submit_exam()
            print(f"  Result: {stats}")
        except Exception as e:
            print(f"  Submit error: {e}")
    else:
        print("\n[4/4] Skipping submission (pass --submit to submit).")

    answered = sum(1 for r in results if r.get("answer") is not None)
    print(f"\n  Done. Answered {answered}/{total}")
    return {"exam_choice": exam_choice, "results": results, "stats": stats}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="JEE Exam Agent — single paper")
    parser.add_argument("--paper", default="2025_P1_English",
                        choices=["2025_P1_English","2025_P2_English","2025_P1_Hindi","2025_P2_Hindi"])
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    run_paper(args.paper, submit=args.submit, debug=args.debug)
