"""
SAT Exam HTTP client — handles login, question fetching, answer saving,
module submission, and final exam submission.

Portal: https://sat-image.onrender.com

API (discovered from JS inspection):
  GET  /api/available_tests                        -> {"tests": [4, ...]}
  POST /login          {model_name, password, practice_test}
                       -> {success, redirect, session_id}
  GET  /api/get_session                            -> session metadata (module-aware)
  GET  /api/get_question/{index}                   -> question dict
  POST /api/submit_answer {question_id, answer}    -> {state, ...}
  POST /api/submit_module  {}                      -> {next_module, statistics, ...}
  POST /api/submit_exam    {}                      -> {statistics}

Session structure:
  - 4 modules: 2 Reading & Writing (27 Qs each) + 2 Math (22 Qs each)
  - 98 questions total
  - module_ranges: {0: {start:0, end:27, count:27}, 1: {start:27, end:54, count:27},
                    2: {start:54, end:76, count:22}, 3: {start:76, end:98, count:22}}
  - Must POST /api/submit_module after finishing each module before accessing next

Question types:
  multiple_choice      : answer = "A" | "B" | "C" | "D"
  student_produced     : answer = numeric string  e.g. "3.14" or "-7"

Images:
  CDN base: https://pub-dd5318ccdd9140259bd853d456c2c515.r2.dev/practice_test_{N}
  image_path field:   e.g. "section1_module1_rw/question11_section1_module1_rw.png"
  Full URL: {CDN_BASE}/{image_path}
"""

import base64
import time
from io import BytesIO
from typing import Any

import requests
from PIL import Image


class SATClient:
    CDN_BASE = "https://pub-dd5318ccdd9140259bd853d456c2c515.r2.dev"

    def __init__(self, base_url: str, username: str, password: str,
                 practice_test: int | str, debug: bool = False):
        self.base_url = base_url.rstrip("/")
        self.username = username
        self.password = password
        self.practice_test = str(practice_test)
        self.debug = debug
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "Mozilla/5.0 (compatible; SAT-Agent/1.0)",
            "Content-Type": "application/json",
        })
        self._session_data: dict = {}

    # ------------------------------------------------------------------ #
    #  Discovery                                                           #
    # ------------------------------------------------------------------ #

    @classmethod
    def get_available_tests(cls, base_url: str) -> list[int]:
        resp = requests.get(f"{base_url.rstrip('/')}/api/available_tests", timeout=15)
        resp.raise_for_status()
        return resp.json().get("tests", [])

    # ------------------------------------------------------------------ #
    #  Login                                                               #
    # ------------------------------------------------------------------ #

    def login(self) -> bool:
        payload = {
            "model_name":    self.username,
            "password":      self.password,
            "practice_test": self.practice_test,
        }
        resp = self.session.post(f"{self.base_url}/login", json=payload, timeout=30)
        if self.debug:
            print(f"[Login] {resp.status_code} | {resp.text[:200]}")
        if resp.status_code != 200:
            print(f"[SATClient] Login failed: {resp.status_code} | {resp.text[:200]}")
            return False
        data = resp.json()
        if not data.get("success"):
            print(f"[SATClient] Login rejected: {data}")
            return False
        print(f"[SATClient] Logged in. Session: {data.get('session_id')}")
        self._refresh_session()
        return True

    # ------------------------------------------------------------------ #
    #  Session                                                             #
    # ------------------------------------------------------------------ #

    def _refresh_session(self) -> dict:
        resp = self.session.get(f"{self.base_url}/api/get_session", timeout=15)
        if resp.status_code == 200:
            self._session_data = resp.json()
            total = sum(m["count"] for m in self._session_data.get("module_ranges", {}).values())
            mod_idx = self._session_data.get("current_module_index", 0)
            mod_name = self._session_data.get("current_module_name", "?")
            print(f"[SATClient] Module {mod_idx+1}: {mod_name} | Total Qs: {total}")
        return self._session_data

    @property
    def current_module_index(self) -> int:
        return self._session_data.get("current_module_index", 0)

    @property
    def module_ranges(self) -> dict:
        return self._session_data.get("module_ranges", {})

    @property
    def total_questions(self) -> int:
        return sum(m["count"] for m in self.module_ranges.values())

    def questions_in_current_module(self) -> tuple[int, int]:
        """Returns (start_index, end_index) for the current module."""
        r = self.module_ranges.get(str(self.current_module_index), {})
        return r.get("start", 0), r.get("end", 0)

    # ------------------------------------------------------------------ #
    #  Questions                                                           #
    # ------------------------------------------------------------------ #

    def get_question(self, index: int) -> dict:
        resp = self.session.get(f"{self.base_url}/api/get_question/{index}", timeout=30)
        resp.raise_for_status()
        return resp.json()

    def fetch_image_as_b64(self, image_path: str, max_width: int = 800) -> str:
        """
        Fetch a SAT question image from R2 CDN and return base64-encoded PNG.
        image_path: e.g. "section1_module1_rw/question11_section1_module1_rw.png"
        """
        # CDN path includes practice_test folder
        cdn_folder = f"practice_test_{self.practice_test}"
        url = f"{self.CDN_BASE}/{cdn_folder}/{image_path}"
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        img = Image.open(BytesIO(resp.content)).convert("RGB")
        if img.width > max_width:
            ratio = max_width / img.width
            img = img.resize((max_width, int(img.height * ratio)), Image.LANCZOS)
        buf = BytesIO()
        img.save(buf, format="PNG", optimize=True)
        return base64.b64encode(buf.getvalue()).decode("utf-8")

    # ------------------------------------------------------------------ #
    #  Answer submission                                                   #
    # ------------------------------------------------------------------ #

    def save_answer(self, question_id: str, answer: Any, max_retries: int = 4) -> bool:
        """
        POST /api/submit_answer with {question_id, answer}.
        answer:
          multiple_choice       : str  "A" | "B" | "C" | "D"
          student_produced      : str  e.g. "3.14"
        """
        payload = {"question_id": question_id, "answer": answer}
        for attempt in range(max_retries):
            try:
                resp = self.session.post(
                    f"{self.base_url}/api/submit_answer", json=payload, timeout=15
                )
                if resp.status_code in (200, 201, 204):
                    if self.debug:
                        print(f"  [Save] {question_id} -> {resp.text[:100]}")
                    return True
                print(f"  [Save] Failed {question_id}: {resp.status_code} | {resp.text[:100]}")
            except Exception as e:
                print(f"  [Save] Error for {question_id} (attempt {attempt+1}): {e}")
                if attempt < max_retries - 1:
                    time.sleep(2 * (attempt + 1))
        return False

    # ------------------------------------------------------------------ #
    #  Module & exam submission                                            #
    # ------------------------------------------------------------------ #

    def submit_module(self) -> dict:
        """
        POST /api/submit_module — must be called after completing each module.
        Returns: {next_module, module_completed, statistics, next_question_index, ...}
        Automatically refreshes session so current_module_index updates.
        """
        resp = self.session.post(f"{self.base_url}/api/submit_module", json={}, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        print(f"[SATClient] Module submitted: {data}")
        # Refresh session so we get the next module's data
        self._refresh_session()
        return data

    def submit_exam(self) -> dict:
        """POST /api/submit_exam — final submission after all 4 modules done."""
        resp = self.session.post(f"{self.base_url}/api/submit_exam", json={}, timeout=30)
        resp.raise_for_status()
        return resp.json()
