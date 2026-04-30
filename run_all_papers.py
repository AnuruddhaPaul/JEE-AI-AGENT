"""
Run the JEE agent across all 4 papers sequentially and optionally submit each.

  python run_all_papers.py [--submit]
"""

import argparse
import json
from pathlib import Path
from agent import run_paper

PAPERS = [
    "2025_P1_English",
    "2025_P2_English",
    "2025_P1_Hindi",
    "2025_P2_Hindi",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--submit", action="store_true", help="Submit each paper after solving")
    args = parser.parse_args()

    all_results = {}
    for paper in PAPERS:
        result = run_paper(paper, submit=args.submit)
        all_results[paper] = result

    # Summary
    print("\n" + "="*60)
    print("ALL PAPERS COMPLETE")
    print("="*60)
    for paper, res in all_results.items():
        results_list = res.get("results", [])
        total = len(results_list)
        answered = sum(1 for r in results_list if r.get("answer") is not None)
        stats = res.get("stats", {})
        print(f"  {paper}: {answered}/{total} answered  |  stats: {stats}")

    # Save combined
    Path("all_answers.json").write_text(
        json.dumps(all_results, indent=2, default=str), encoding="utf-8"
    )
    print("\n  Combined answers saved -> all_answers.json")


if __name__ == "__main__":
    main()
