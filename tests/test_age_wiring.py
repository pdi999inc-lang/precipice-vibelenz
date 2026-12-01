"""Wiring tests for the optional age range (app/age_voice.py) through main, interpreter,
reply engine, db and audit.

Copyright (c) 2026 Ricky Sessums. All rights reserved.
"""
import importlib.util
import json
import os

import pytest
from fastapi.testclient import TestClient

import app.main as app_main
from app import age_voice as av
from app import audit, db, interpreter
from app import reply_engine as re_

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SETUP = ("YOU: Hi, nice to match with you\n"
         "THEM: Hello my love, I am an engineer working offshore on an oil rig\n"
         "THEM: I rarely use this app, text me on WhatsApp instead\n"
         "YOU: Can we video chat?\n"
         "THEM: My camera is broken and the network is bad out here")
WARM = ("YOU: that taco place was so good\n"
        "THEM: okay you were right, it was elite\n"
        "YOU: same time next week?\n"
        "THEM: only if I pick the spot this time")


# ---------------------------------------------------------------- reply engine
def test_reply_prompt_without_age_is_unchanged():
    assert re_._build_system_prompt() == re_._base_system_prompt()
    assert re_._build_system_prompt("unspecified") == re_._base_system_prompt()
    assert re_._build_system_prompt("under_18") == re_._base_system_prompt()
    assert "Write in lowercase unless emphasis" in re_._base_system_prompt()


@pytest.mark.parametrize("band", av.BANDS)
def test_reply_prompt_with_age_swaps_only_the_style_lines(band):
    p = re_._build_system_prompt(band)
    assert "TEXTING STYLE (the user's age range is " + band in p
    assert "Write in lowercase unless emphasis" not in p
    assert "No emoji unless the conversation already uses them" not in p
    # Everything else survives: length cap, AI tells, bans, JSON contract.
    for keep in ("under 25 words", "AI tells", "BANNED", "Deception tactics", "exactly 3 objects"):
        assert keep in p, keep


def test_validate_keeps_periods_for_older_bands_and_times_everywhere():
    items = [{"tone": "warm", "text": "Sounds lovely. See you at 7:30."}]
    assert re_._validate_suggestions(items, keep_periods=True)[0]["text"] == "Sounds lovely. See you at 7:30."
    assert re_._validate_suggestions(items)[0]["text"] == "Sounds lovely. See you at 7:30"
    assert re_._validate_suggestions([{"tone": "direct", "text": "note: bring snacks"}])[0]["text"] == "note  bring snacks"


def test_romance_setup_floor_suppresses_normal_replies(monkeypatch):
    monkeypatch.setattr(re_, "_call_llm", lambda *a, **k: (_ for _ in ()).throw(AssertionError("LLM called")))
    out = re_.generate_replies({"lane": "BENIGN", "age_floor": {"fired": "romance_setup_floor"}}, SETUP,
                               user_age_band="65+")
    assert out["replies_suppressed"] and out["reply_mode"] == "safety"
    assert "video call" in out["suggested_replies"][0]["text"]


def test_band_reaches_the_llm_call(monkeypatch):
    seen = {}

    def fake(text, mode, g, p, band="unspecified"):
        seen["band"] = band
        return [{"tone": "warm", "text": "hi"}]
    monkeypatch.setattr(re_, "_call_llm", fake)
    re_.generate_replies({"lane": "BENIGN"}, WARM, user_age_band="55-64")
    assert seen["band"] == "55-64"


# ---------------------------------------------------------------- interpreter
def _capture_enrich(monkeypatch):
    seen = {}

    def fake_enrich(**kw):
        seen.update(kw)
        return {k: kw.get(k, "") for k in ("diagnosis", "reasoning", "practical_next_steps", "accountability")} | {
            "llm_enriched": True, "llm_error": None}
    monkeypatch.setattr(interpreter, "_llm_enrich", fake_enrich)
    return seen


CALM = {"lane": "RELATIONSHIP_NORMAL", "risk_level": "LOW", "risk_score": 10,
        "primary_label": "warm_receptivity", "positive_signals": ["reciprocal_engagement"], "concern_signals": []}


def test_connection_read_gets_the_era_block(monkeypatch):
    seen = _capture_enrich(monkeypatch)
    interpreter.interpret_analysis(dict(CALM), extracted_text=WARM, requested_mode="connection",
                                   relationship_type="match", user_age_band="45-54")
    assert "all that and a bag of chips" in seen["age_block"]


def test_no_era_block_without_band(monkeypatch):
    seen = _capture_enrich(monkeypatch)
    interpreter.interpret_analysis(dict(CALM), extracted_text=WARM, requested_mode="connection",
                                   relationship_type="match")
    assert seen["age_block"] == ""


def test_risk_reads_never_reach_enrichment_with_slang(monkeypatch):
    seen = _capture_enrich(monkeypatch)
    fraud = dict(CALM, lane="FRAUD", risk_level="HIGH", risk_score=85, primary_label="fraud")
    out = interpreter.interpret_analysis(fraud, extracted_text=WARM, requested_mode="connection",
                                         relationship_type="match", user_age_band="45-54")
    assert out["presentation_mode"] == "risk"
    assert seen.get("age_block", "") == ""


def test_enrich_prompt_carries_the_block(monkeypatch):
    captured = {}

    class _Msgs:
        def create(self, **kw):
            captured.update(kw)
            raise RuntimeError("stop")

    class _Client:
        def __init__(self, *a, **k):
            self.messages = _Msgs()

    class _Mod:
        Anthropic = _Client
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr(interpreter, "_anthropic", _Mod)
    interpreter._llm_enrich(result={}, extracted_text=WARM, presentation_mode="connection", diagnosis="",
                            reasoning="", practical_next_steps="", accountability="",
                            age_block="AGE-TUNED VOICE test")
    assert "AGE-TUNED VOICE test" in captured["messages"][0]["content"]
    captured.clear()
    interpreter._llm_enrich(result={}, extracted_text=WARM, presentation_mode="risk", diagnosis="",
                            reasoning="", practical_next_steps="", accountability="",
                            age_block="AGE-TUNED VOICE test")
    assert "AGE-TUNED VOICE" not in captured["messages"][0]["content"]


def test_romance_setup_copy_names_the_cues_it_saw():
    r = av.apply_age_floor(dict(CALM), SETUP, "match", "65+")
    out = interpreter.interpret_analysis(r, extracted_text=SETUP, requested_mode="connection",
                                         relationship_type="match", use_llm=False, user_age_band="65+")
    assert out["presentation_mode"] == "risk" and out["medium_read_kind"] == "romance_setup"
    assert "romance scam" in out["diagnosis"]
    assert "off the app" in out["reasoning"] and "far away" in out["reasoning"]
    assert out["human_label"] == "early romance-scam setup"
    assert av.slang_used("65+", [out[k] for k in ("diagnosis", "reasoning", "practical_next_steps",
                                                   "accountability")]) == []


# ---------------------------------------------------------------- db + audit
@pytest.mark.parametrize("raw,stored", [("45-54", "45-54"), ("unspecified", "unspecified"),
                                        ("under_18", "unspecified"), (None, "unspecified"),
                                        (["x"], "unspecified"), ("65+", "65+")])
def test_db_only_stores_known_bands(raw, stored):
    assert db._age_band_for_db(raw) == stored


def test_init_db_adds_the_column():
    src = open(os.path.join(ROOT, "app", "db.py"), encoding="utf-8").read()
    assert "ADD COLUMN IF NOT EXISTS user_age_band TEXT" in src


def test_audit_record_and_log_carry_the_age_view(caplog, tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "AUDIT_FILE", str(tmp_path / "a.jsonl"))
    view = {"schema": "age_voice.v1", "band": "65+", "card": "romance_setup", "slang_used": []}
    with caplog.at_level("INFO"):
        rec = audit.write_audit_record("r1", 0.0, 0, 10, {"lane": "BENIGN"}, age=view)
    assert rec["age"] == view
    assert '"age"' in caplog.text and "romance_setup" in caplog.text
    rec2 = audit.write_audit_record("r2", 0.0, 0, 10, {"lane": "BENIGN"})
    assert "age" not in rec2


# ---------------------------------------------------------------- endpoint
@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("EMAIL_GATE_ENABLED", "false")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    return TestClient(app_main.app)


@pytest.mark.parametrize("band", ["under_18", "16", "13"])
def test_under_18_is_refused_before_any_processing(client, monkeypatch, band):
    def boom(*a, **k):
        raise AssertionError("processing ran for a minor")
    monkeypatch.setattr(app_main, "analyze_text", boom)
    monkeypatch.setattr(app_main, "extract_text_from_images", boom)
    r = client.post("/analyze-screenshots", data={"pasted_text": WARM * 3, "user_age_band": band},
                    headers={"Accept": "application/json"})
    assert r.status_code == 403
    body = r.json()
    assert body["error"] == "age_blocked" and "18" in body["message"]


def test_65_plus_romance_setup_end_to_end(client):
    r = client.post("/analyze-screenshots",
                    data={"pasted_text": SETUP, "relationship_type": "match", "requested_mode": "connection",
                          "user_age_band": "65+"},
                    headers={"Accept": "application/json"})
    assert r.status_code == 200, r.text[:300]
    p = r.json()
    assert p["user_age_band"] == "65+"
    assert p["risk_level"] in ("MEDIUM", "HIGH") and "romance_setup_floor" in p["flags"]
    assert p["age_voice"]["safety_card"]["id"] == "romance_setup"
    assert p["replies_suppressed"]
    assert p.get("healthy_patterns") is None


def test_same_chat_without_age_is_unchanged(client):
    r = client.post("/analyze-screenshots",
                    data={"pasted_text": SETUP, "relationship_type": "match", "requested_mode": "connection"},
                    headers={"Accept": "application/json"})
    p = r.json()
    assert p["user_age_band"] == "unspecified"
    assert "romance_setup_floor" not in p["flags"] and not p.get("age_floor")
    assert p.get("age_voice") is None


def test_result_page_renders_for_banded_read(client):
    r = client.post("/analyze-screenshots",
                    data={"pasted_text": SETUP, "relationship_type": "match", "requested_mode": "connection",
                          "user_age_band": "65+"},
                    headers={"Accept": "text/html"})
    assert r.status_code == 200
    assert 'id="ageSafetyCard"' in r.text and "AARP" in r.text


# ---------------------------------------------------------------- templates
import jinja2  # noqa: E402

from app.schemas import AnalysisResponse  # noqa: E402

_ENV = jinja2.Environment(loader=jinja2.FileSystemLoader(os.path.join(ROOT, "templates")), autoescape=True)


def _render(**over):
    ctx = AnalysisResponse().model_dump()
    ctx.update(request_id="req-test", risk_level="LOW", suggested_replies=[], replies_suppressed=False,
               analysis_mode="standard")
    ctx.update(over)
    return _ENV.get_template("result.html").render(**ctx)


NOTES = {"band": "55-64", "voice_applied": True, "slang_used": [], "style_heading": "Style, not subtext",
         "style_notes": [{"key": "skull_sob", "text": av._NOTE_COPY["skull_sob"]}], "safety_card": None}
CARD = dict(NOTES, style_notes=[], safety_card={"id": "money_steps_older", "title": "Before you send anything",
                                               "lines": ["Line one.", "Line two."]})


def test_style_card_on_connection_reads_only():
    conn = _render(presentation_mode="connection", lane="BENIGN", risk_level="LOW", confidence=0.8, age_voice=NOTES)
    assert 'id="ageStyleCard"' in conn and "Style, not subtext" in conn
    risk = _render(presentation_mode="risk", lane="FRAUD", risk_level="HIGH", risk_score=80, age_voice=NOTES)
    assert 'id="ageStyleCard"' not in risk


def test_safety_card_on_risk_reads_and_never_on_physical_harm():
    risk = _render(presentation_mode="risk", lane="FRAUD", risk_level="HIGH", risk_score=80, age_voice=CARD)
    assert 'id="ageSafetyCard"' in risk and "Line two." in risk
    harm = _render(presentation_mode="risk", lane="COERCION_RISK", risk_level="HIGH", risk_score=90,
                   primary_label="physical_harm_disclosed", age_voice=CARD)
    assert 'id="ageSafetyCard"' not in harm


def test_cards_absent_without_age_voice():
    for over in (dict(presentation_mode="connection", lane="BENIGN", risk_level="LOW", confidence=0.8),
                 dict(presentation_mode="risk", lane="FRAUD", risk_level="HIGH", risk_score=80)):
        html = _render(**over)
        assert 'id="ageStyleCard"' not in html and 'id="ageSafetyCard"' not in html


def test_front_door_age_chips(client):
    html = client.get("/").text
    assert 'id="ageWrap"' in html and 'name="user_age_band"' in html
    for v in ("under_18", "18-24", "25-34", "35-44", "45-54", "55-64", "65+", "unspecified"):
        assert f'data-age="{v}"' in html, v
    assert "Optional." in html and "kept with the read" in html
    # The age row sits above the upload form.
    assert html.index('id="ageWrap"') < html.index('<form id="mf">')


def test_front_door_sends_age_and_stops_minors():
    src = open(os.path.join(ROOT, "templates", "index.html"), encoding="utf-8").read()
    assert "fd.append('user_age_band'" in src
    assert "_j.error === 'age_blocked'" in src
    assert "value === 'under_18'" in src
    stop = src[src.index('id="ageStop"'):src.index('<div class="vl-samples">')]
    assert "911" in stop and "takeitdown.ncmec.org" in stop and "confidential" not in stop.lower()


def test_privacy_policy_discloses_the_age_range(client):
    html = client.get("/privacy").text
    assert "age range you picked" in html and "under 18" in html


def test_front_door_inline_scripts_parse():
    import shutil
    import subprocess
    if not shutil.which("node"):
        pytest.skip("node not installed")
    src = open(os.path.join(ROOT, "templates", "index.html"), encoding="utf-8").read()
    html = jinja2.Environment(loader=jinja2.FileSystemLoader(os.path.join(ROOT, "templates"))) \
        .from_string(src).render(page_mode="connection")
    js = ("const h=require('fs').readFileSync(0,'utf8');const ms=h.match(/<script>[\\s\\S]*?<\\/script>/g)||[];"
          "let bad=0;ms.forEach(m=>{try{new Function(m.replace(/<\\/?script>/g,''))}catch(e){bad++;console.log(e.message)}});"
          "process.exit(bad?1:0)")
    # encoding="utf-8": Windows Python otherwise pipes stdin as cp1252, which cannot encode the
    # page's emoji (failed on Ricky's PC 2026-12-01 with UnicodeEncodeError on U+26A1).
    r = subprocess.run(["node", "-e", js], input=html, capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stdout
