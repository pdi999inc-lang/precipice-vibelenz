"""A fail-closed 503 must reach the user as a sentence, not as the code "fail_closed".

Copyright (c) 2026 Ricky Sessums. All rights reserved.

Found 2026-12-03: the production API key was rejected (401), every read failed closed,
and the phone showed a browser alert reading only "fail_closed". The home page shows
`message || detail || error`; the three fail-closed bodies had `error` and `reason`
but no `message`, so the code word was what the user saw.
"""
import os

from fastapi.testclient import TestClient

from app import main as app_main
from app import ocr as ocr_mod
from app.degradation import DegradationAssessment, DegradationState

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAGIC = b"\x89PNG\r\n\x1a\n"
TEXT = ("THEM: hey how was your day\nYOU: pretty good, long shift though\n"
        "THEM: same here, glad it's friday")


def _post(monkeypatch):
    monkeypatch.setenv("VL_RATE_LIMITS_ENABLED", "false")
    real = app_main.interpret_analysis
    monkeypatch.setattr(app_main, "interpret_analysis",
                        lambda *a, **k: real(*a, **{**k, "use_llm": False}))
    files = [("files", ("s.png", MAGIC + b"\x00" * 64, "image/png"))]
    return TestClient(app_main.app).post("/analyze-screenshots", files=files,
                                         data={"user_side": "right"},
                                         headers={"accept": "text/html"})


def _check(r, must_contain):
    assert r.status_code == 503, r.text[:300]
    j = r.json()
    assert j["error"] == "fail_closed"          # unchanged for logs and API callers
    assert j["reason"]                          # unchanged
    msg = j["message"]
    assert must_contain in msg
    assert "fail_closed" not in msg and "System" not in msg
    assert f"(Ref: {j['request_id'][:8]})" in msg
    assert "try again" in msg
    return msg


def test_ocr_outage_shows_a_sentence(monkeypatch):
    def boom(*a, **k):
        raise ocr_mod.OcrUnavailable("vision OCR failed: HTTPStatusError")
    monkeypatch.setattr(app_main, "extract_text_from_images", boom)
    _check(_post(monkeypatch), "couldn't read your screenshots")


def test_analysis_failure_shows_a_sentence(monkeypatch):
    monkeypatch.setattr(app_main, "extract_text_from_images", lambda *a, **k: TEXT)

    def boom(*a, **k):
        raise RuntimeError("engine down")
    monkeypatch.setattr(app_main, "analyze_text", boom)
    _check(_post(monkeypatch), "couldn't finish this read")


def test_integrity_block_shows_a_sentence(monkeypatch):
    monkeypatch.setattr(app_main, "extract_text_from_images", lambda *a, **k: TEXT)
    monkeypatch.setattr(app_main, "assess_degradation", lambda **k: DegradationAssessment(
        state=DegradationState.FAIL_CLOSED, reasons=["test"], should_block=True,
        confidence_penalty=1.0))
    _check(_post(monkeypatch), "stopped this read")


def test_messages_stay_out_of_scanner_vocabulary():
    for kind in ("ocr", "analysis", "integrity"):
        msg = app_main._fail_closed_message(kind, "abcdef1234567890").lower()
        for word in ("risk", "danger", "flag", "signal", "blocked", "fail"):
            assert word not in msg, (kind, word)
        assert msg.endswith("(ref: abcdef12)")


def test_home_page_reads_message_first():
    html = open(os.path.join(ROOT, "templates", "index.html"), encoding="utf-8").read()
    assert "_msg = _j.message || _j.detail || _j.error || _msg;" in html
