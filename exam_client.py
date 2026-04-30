"""
Exam HTTP client — handles login, question fetching, answer saving, and submission.

Discovered API (from JS source inspection):
  POST /login          {model_name, password, exam_choice}  -> {success, redirect, session_id}
  GET  /api/get_session                                      -> session metadata
  GET  /api/get_question/{index}                             -> question dict
  GET  /static/images/{image_folder}/{filename}              -> image bytes
  POST /api/submit_answer {question_id, answer, reasoning}   -> {state, ...}
  POST /api/submit_exam   {}                                 -> {statistics}
"""

import base64
from io import BytesIO
from typing import Any

import requests
from PIL import Image


EXAM_CHOICES = {
    "2025_P1_English": "2025_P1_English",
    "2025_P2_English": "2025_P2_English",
    "2025_P1_Hindi":   "2025_P1_Hindi",
    "2025_P2_Hindi":   "2025_P2_Hindi",
}


class ExamClient:
    def __init__(self, base_url: str, username: str, password: str, exam_choice: str, debug: bool = False):
        self.base_url = base_url.rstrip("/")
        self.username = username
        self.password = password
        self.exam_choice = exam_choice
        self.debug = debug
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "Mozilla/5.0 (compatible; JEE-Agent/1.0)",
            "Content-Type": "application/json",
        })
        self._total_questions: int = 0

    # ------------------------------------------------------------------ #
    #  Login                                                               #
    # ------------------------------------------------------------------ #

    def login(self) -> bool:
        payload = {
            "model_name": self.username,
            "password": self.password,
            "exam_choice": self.exam_choice,
        }
        resp = self.session.post(f"{self.base_url}/login", json=payload, timeout=30)
        if self.debug:
            print(f"[Login] {resp.status_code} | {resp.text[:200]}")

        if resp.status_code != 200:
            print(f"[ExamClient] Login failed: {resp.status_code} | {resp.text[:200]}")
            return False

        data = resp.json()
        if not data.get("success"):
            print(f"[ExamClient] Login rejected: {data}")
            return False

        print(f"[ExamClient] Logged in. Session: {data.get('session_id')}")
        # Fetch session to get total questions
        session = self._get_session_raw()
        if session:
            self._total_questions = len(session.get("question_states", {}))
            # Also try explicit field
            if session.get("total_questions"):
                self._total_questions = session["total_questions"]
            print(f"[ExamClient] Total questions: {self._total_questions}")
        return True

    # ------------------------------------------------------------------ #
    #  Session                                                             #
    # ------------------------------------------------------------------ #

    def _get_session_raw(self) -> dict | None:
        try:
            resp = self.session.get(f"{self.base_url}/api/get_session", timeout=15)
            if resp.status_code == 200:
                return resp.json()
        except Exception as e:
            print(f"[ExamClient] get_session error: {e}")
        return None

    def get_session(self) -> dict:
        data = self._get_session_raw()
        if data is None:
            raise RuntimeError("Failed to fetch exam session — are you logged in?")
        states = data.get("question_states", {})
        self._total_questions = len(states)
        return data

    @property
    def total_questions(self) -> int:
        return self._total_questions

    # ------------------------------------------------------------------ #
    #  Questions                                                           #
    # ------------------------------------------------------------------ #

    def get_question(self, index: int) -> dict:
        resp = self.session.get(f"{self.base_url}/api/get_question/{index}", timeout=30)
        resp.raise_for_status()
        return resp.json()

    # R2 CDN base URL discovered from exam page JS (window.IMAGES_BASE_URL)
    IMAGES_CDN = "https://pub-dd5318ccdd9140259bd853d456c2c515.r2.dev/segregated-images"

    def fetch_image_as_b64(self, image_folder: str, filename: str, max_width: int = 600) -> str:
        """
        Download a question image from the R2 CDN and return base64-encoded PNG.
        Images are resized to max_width to reduce token consumption on free-tier APIs.
        """
        url = f"{self.IMAGES_CDN}/{image_folder}/{filename}"
        resp = requests.get(url, timeout=30)  # public CDN, no auth needed
        resp.raise_for_status()
        img = Image.open(BytesIO(resp.content)).convert("RGB")
        # Resize if too wide (reduces token count significantly)
        if img.width > max_width:
            ratio = max_width / img.width
            img = img.resize((max_width, int(img.height * ratio)), Image.LANCZOS)
        buf = BytesIO()
        img.save(buf, format="PNG", optimize=True)
        return base64.b64encode(buf.getvalue()).decode("utf-8")

    def get_all_question_images_b64(self, question_data: dict) -> list[str]:
        """
        Return base64 images for all crops in a question, ordered by crop.order.
        Skips 'anchor' crops (they're just the numerical answer box).
        """
        q = question_data.get("question", question_data)
        image_folder = q.get("image_folder", "")
        crops = sorted(q.get("crops", []), key=lambda c: c.get("order", 0))

        images: list[str] = []
        for crop in crops:
            if crop.get("type") == "anchor":
                continue  # skip the blank answer box image
            filename = crop.get("filename", "")
            if not filename or not image_folder:
                continue
            try:
                b64 = self.fetch_image_as_b64(image_folder, filename)
                images.append(b64)
            except Exception as e:
                print(f"  [Image] Failed to fetch {image_folder}/{filename}: {e}")
        return images

    # ------------------------------------------------------------------ #
    #  Saving answers                                                      #
    # ------------------------------------------------------------------ #

    def save_answer(self, question_id: str, answer: Any, max_retries: int = 4) -> bool:
        """
        POST /api/submit_answer with {question_id, answer, reasoning}.
        answer types:
          MCQ-Single / Matching : str  e.g. "B"
          MCQ-Multiple          : list[str]  e.g. ["A", "C"]
          Numerical             : str  e.g. "3.14"
        """
        import time as _time
        payload = {"question_id": question_id, "answer": answer, "reasoning": ""}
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
                print(f"  [Save] Error for {question_id} (attempt {attempt+1}/{max_retries}): {e}")
                if attempt < max_retries - 1:
                    _time.sleep(2 * (attempt + 1))
        return False

    # ------------------------------------------------------------------ #
    #  Submission                                                          #
    # ------------------------------------------------------------------ #

    def submit_exam(self) -> dict:
        resp = self.session.post(f"{self.base_url}/api/submit_exam", json={}, timeout=30)
        resp.raise_for_status()
        return resp.json()
