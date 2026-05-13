"""
JEE Text Agent — orchestrator for jee-text.onrender.com

Nearly identical to agent.py but questions arrive as text fields instead of images.
The existing exam_client.py / login / session / submit_answer API is identical.
We extract text from question_data and call solver.solve_text() instead of solver.solve().

Usage:
  python jee_text_agent.py --paper 2025_P1_English [--submit]
  python jee_text_agent.py --all [--submit]
"""

import argparse
import json
import sys
import time
from pathlib import Path

from exam_client import ExamClient
from solver import Solver
from config import EXAM_URL, USERNAME, PASSWORD, DEBUG, RETRY_ATTEMPTS

JEE_TEXT_URL = "https://jee-text.onrender.com"

# Use a text-only model — doesn't need VLM vision capability.
# llama-4-scout still works (it's also a text model); could swap for any fast LLM.
TEXT_MODEL = "groq/meta-llama/llama-4-scout-17b-16e-instruct"

PAPERS = [
    "2025_P1_English",
    "2025_P2_English",
    "2025_P1_Hindi",
    "2025_P2_Hindi",
]

# Map jee-text question_type strings → solver internal types
TYPE_MAP = {
    "MCQ-Single":   "MCQ-Single",
    "MCQ-Multiple": "MCQ-Multiple",
    "Matching":     "Matching",
    "Numerical":    "Numerical",
}


def _extract_text_content(question_data: dict) -> tuple[str, dict | None, str]:
    """
    Extract (question_text, options, question_type) from jee-text question_data.
    Returns:
      question_text : full question text (LaTeX OK)
      options       : {"A": "...", "B": "...", "C": "...", "D": "..."} or None for Numerical
      question_type : e.g. "MCQ-Single"
    """
    q = question_data.get("question", question_data)
    qtype = q.get("question_type", "MCQ-Single")
    qtext = q.get("question_text", "")

    # Build options dict (skip if empty)
    raw_opts = {
        "A": q.get("option_a", ""),
        "B": q.get("option_b", ""),
        "C": q.get("option_c", ""),
        "D": q.get("option_d", ""),
    }
    has_options = any(v.strip() for v in raw_opts.values())
    options = raw_opts if has_options else None

    return qtext, options, qtype


def run_paper(exam_choice: str, submit: bool = False, delay: float = 1.5) -> dict:
    print(f"\n{'='*60}")
    print(f"  Paper  : {exam_choice}")
    print(f"  Portal : {JEE_TEXT_URL}")
    print(f"  Model  : {TEXT_MODEL}")
    print(f"{'='*60}")

    client = ExamClient(JEE_TEXT_URL, USERNAME, PASSWORD, exam_choice, debug=DEBUG)
    solver = Solver(TEXT_MODEL)

    print("\n[1/4] Logging in...")
    if not client.login():
        print(f"ERROR: Login failed for {exam_choice}")
        return {}

    print("\n[2/4] Fetching session...")
    client.get_session()
    total = client.total_questions
    print(f"  Total questions: {total}")
    if total == 0:
        print("ERROR: 0 questions.")
        return {}

    checkpoint_path = Path(f"jee_text_answers_{exam_choice}.json")
    checkpoint: dict[int, dict] = {}
    if checkpoint_path.exists():
        try:
            saved = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            checkpoint = {r["index"]: r for r in saved if r.get("answer") is not None}
            print(f"  Resuming from checkpoint: {len(checkpoint)} already answered")
        except Exception:
            pass

    print(f"\n[3/4] Solving {total} questions...")
    results: list[dict] = list(checkpoint.values())

    for idx in range(total):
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
        question_id   = q.get("question_id") or str(idx)
        question_text, options, question_type = _extract_text_content(qdata)

        # Solve (text mode — no images needed)
        answer = solver.solve_text(
            question_type=question_type,
            question_text=question_text,
            options=options,
            subject="JEE Advanced",
        )
        sys.stdout.write(f"type={question_type:<12} answer={str(answer):<20}\n")

        if answer is not None:
            client.save_answer(question_id, answer)

        entry = {
            "index": idx, "question_id": question_id,
            "question_type": question_type, "answer": answer,
        }
        results.append(entry)
        checkpoint_path.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
        time.sleep(delay)

    # Save
    out = Path(f"jee_text_answers_{exam_choice}.json")
    out.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    print(f"\n  Answers saved -> {out.name}")

    stats: dict = {}
    if submit:
        print("\n[4/4] Submitting exam...")
        try:
            stats = client.submit_exam()
            print(f"  Result: {stats}")
        except Exception as e:
            print(f"  Submit error: {e}")
    else:
        print("\n[4/4] Skipping submission.")

    answered = sum(1 for r in results if r.get("answer") is not None)
    print(f"\n  Done. Answered {answered}/{total}")
    return {"exam_choice": exam_choice, "results": results, "stats": stats}


def main():
    parser = argparse.ArgumentParser(description="JEE Text Agent")
    parser.add_argument("--paper", choices=PAPERS, default="2025_P1_English",
                        help="Which paper to solve")
    parser.add_argument("--all", action="store_true", help="Run all 4 papers")
    parser.add_argument("--submit", action="store_true", help="Submit after solving")
    args = parser.parse_args()

    papers = PAPERS if args.all else [args.paper]
    all_results = {}
    for paper in papers:
        all_results[paper] = run_paper(paper, submit=args.submit)

    if len(papers) > 1:
        print("\n" + "="*60)
        print("ALL PAPERS COMPLETE")
        print("="*60)
        for paper, res in all_results.items():
            results_list = res.get("results", [])
            answered = sum(1 for r in results_list if r.get("answer") is not None)
            total = len(results_list)
            print(f"  {paper}: {answered}/{total} answered | stats: {res.get('stats', {})}")


if __name__ == "__main__":
    main()
