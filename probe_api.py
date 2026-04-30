"""
Utility script — probe the exam API after login to discover:
  - Exact login endpoint and field names
  - Question structure (keys, image URL format)
  - Answer-save endpoint

Run BEFORE the main agent to map the API.

  python probe_api.py
"""

import json
import os
import sys
import requests
from dotenv import load_dotenv

load_dotenv()

BASE_URL = os.getenv("EXAM_URL", "https://jee-image.onrender.com").rstrip("/")
USERNAME = os.getenv("EXAM_USERNAME", "")
PASSWORD = os.getenv("EXAM_PASSWORD", "")
PAPER    = os.getenv("EXAM_PAPER", "2025 – Paper 1 – English")

sess = requests.Session()
sess.headers["User-Agent"] = "Mozilla/5.0 (compatible; JEE-Probe/1.0)"


def try_login():
    print(f"\n{'='*50}")
    print(f"Target: {BASE_URL}")
    print(f"Username: {USERNAME!r}  Paper: {PAPER!r}")
    print("="*50)

    # Get landing page first (picks up cookies / csrf)
    r = sess.get(BASE_URL, timeout=20)
    print(f"\nGET /  -> {r.status_code}  (cookies: {dict(sess.cookies)})")

    login_attempts = [
        ("/login",      "form",  {"username": USERNAME, "password": PASSWORD, "paper": PAPER}),
        ("/login",      "form",  {"roll_number": USERNAME, "password": PASSWORD, "paper": PAPER}),
        ("/api/login",  "json",  {"username": USERNAME, "password": PASSWORD, "paper": PAPER}),
        ("/api/login",  "form",  {"username": USERNAME, "password": PASSWORD, "paper": PAPER}),
        ("/",           "form",  {"username": USERNAME, "password": PASSWORD, "paper": PAPER}),
    ]

    for path, enc, payload in login_attempts:
        url = BASE_URL + path
        try:
            if enc == "json":
                r = sess.post(url, json=payload, timeout=15, allow_redirects=True)
            else:
                r = sess.post(url, data=payload, timeout=15, allow_redirects=True)
            print(f"POST {path} ({enc}) -> {r.status_code}  url={r.url}")
            if r.status_code in (200, 302):
                # Check if session is valid
                s = sess.get(BASE_URL + "/api/get_session", timeout=10)
                print(f"  get_session -> {s.status_code}")
                if s.status_code == 200:
                    print(f"  ✓ LOGIN SUCCESS via {path}")
                    return True
        except Exception as e:
            print(f"POST {path} -> ERROR: {e}")

    return False


def probe_questions():
    s = sess.get(BASE_URL + "/api/get_session", timeout=10)
    if s.status_code != 200:
        print("Not logged in, can't probe questions.")
        return
    data = s.json()
    print(f"\nSession: {json.dumps(data, indent=2)}")
    total = data.get("total_questions", 0)
    if total == 0:
        return

    # Probe first question
    r = sess.get(f"{BASE_URL}/api/get_question/0", timeout=15)
    print(f"\nGET /api/get_question/0 -> {r.status_code}")
    if r.status_code == 200:
        q = r.json()
        print(json.dumps(q, indent=2)[:2000])
        return q
    return None


def probe_answer_save(question):
    if question is None:
        return
    # Try various answer endpoints
    endpoints = [
        "/api/save_answer",
        "/api/answer",
        "/api/update_answer",
        "/api/set_answer",
    ]
    payload = {"question_index": 0, "answer": "A"}
    for ep in endpoints:
        r = sess.post(BASE_URL + ep, json=payload, timeout=10)
        print(f"POST {ep} -> {r.status_code}")
        if r.status_code not in (404, 405):
            print(f"  ✓ Working endpoint: {ep}  body: {r.text[:200]}")


if __name__ == "__main__":
    logged_in = try_login()
    if not logged_in:
        print("\nCould not log in — check EXAM_USERNAME / EXAM_PASSWORD in .env")
        sys.exit(1)

    question = probe_questions()
    probe_answer_save(question)
