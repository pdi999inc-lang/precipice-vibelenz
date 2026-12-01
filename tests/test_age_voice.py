"""Tests for app/age_voice.py (age-tuned voice, replies, style notes, raise-only safety).

Copyright (c) 2026 Ricky Sessums. All rights reserved.
"""
import re

import pytest

from app import age_voice as av

CONN = {"presentation_mode": "connection", "lane": "RELATIONSHIP_NORMAL", "risk_level": "LOW",
        "risk_score": 10, "primary_label": "warm_receptivity", "flags": [], "llm_enriched": True}

CLINICAL = ["risk", "pressure", "danger", "flag", "signal", "elevated", "assessment", "concern", "pattern"]


# ---------------------------------------------------------------- band input
@pytest.mark.parametrize("raw,band", [
    ("18-24", "18-24"), ("25-34", "25-34"), ("35-44", "35-44"), ("45-54", "45-54"),
    ("55-64", "55-64"), ("65+", "65+"), ("65plus", "65+"), (" 45\u201354 ", "45-54"),
    ("under_18", "under_18"), ("17", "under_18"), ("13", "under_18"), ("18", "18-24"),
    ("24", "18-24"), ("25", "25-34"), ("64", "55-64"), ("65", "65+"), ("99", "65+"),
    ("", "unspecified"), (None, "unspecified"), ("skip", "unspecified"), ("0", "unspecified"),
    ("121", "unspecified"), ("<script>", "unspecified"), ("18-24' OR 1=1", "unspecified"),
    ("x" * 500, "unspecified"), ("-5", "unspecified"), ("4.5", "unspecified"),
], ids=lambda v: str(v)[:12])
def test_normalize_band(raw, band):
    assert av.normalize_band(raw) == band


def test_only_under_18_is_blocked():
    assert av.is_blocked("under_18")
    for b in av.BANDS + ("unspecified",):
        assert not av.is_blocked(b)


def test_block_response_points_to_help_without_promises():
    blob = " ".join([av.BLOCK_RESPONSE["message"]] + av.BLOCK_RESPONSE["help"]).lower()
    assert "18" in blob and "911" in blob and "take it down" in blob
    assert "confidential" not in blob and "anonymous" not in blob


# ---------------------------------------------------------------- era table
def test_every_band_has_an_era_and_phrases():
    assert set(av.ERA) == set(av.BANDS)
    for band, e in av.ERA.items():
        assert e["era"] and len(e["phrases"]) >= 10, band


@pytest.mark.parametrize("band", av.BANDS)
def test_slang_is_curated(band):
    banned = CLINICAL + ["lane", "draft", "deterministic", "fuck", "shit", "bitch", "sex", "nude",
                         "high", "baked", "stoned", "turnt", "crunk", "phat", "shizzle", "toxic", "savage",
                         "sketchy", "shade", "chill", "kill"]
    for p in av.ERA[band]["phrases"]:
        low = p.lower()
        for w in banned:
            if w == "chill" and "chill pill" in low:
                continue  # "take a chill pill" is the one allowed use
            if w == "high" and low == "highkey":
                continue
            assert not re.search(r"\b" + re.escape(w) + r"\b", low), (band, p, w)
        assert p.isascii(), p


# ---------------------------------------------------------------- voice gate
@pytest.mark.parametrize("band", av.BANDS)
def test_voice_block_on_calm_connection_read(band):
    block = av.enrich_voice_block(band, CONN)
    assert block and band in block
    for p in av.ERA[band]["phrases"]:
        assert p in block
    assert "practical_next_steps plain" in block


@pytest.mark.parametrize("over", [
    {"presentation_mode": "risk"},
    {"lane": "FRAUD"}, {"lane": "COERCION_RISK"}, {"lane": "BLOCKED"},
    {"risk_level": "MEDIUM"}, {"risk_level": "HIGH"}, {"risk_level": "WITHHELD"},
    {"degraded": True}, {"primary_label": "physical_harm_disclosed"},
    {"physical_harm_override": True}, {"age_floor": {"fired": "romance_setup_floor"}},
])
def test_no_slang_on_protective_or_degraded_reads(over):
    r = dict(CONN, **over)
    for band in av.BANDS:
        assert av.enrich_voice_block(band, r) == ""


@pytest.mark.parametrize("band", ["unspecified", "under_18", "", "garbage"])
def test_no_voice_block_without_a_band(band):
    assert av.enrich_voice_block(band, CONN) == ""


def test_voice_block_is_deterministic():
    assert av.enrich_voice_block("45-54", CONN) == av.enrich_voice_block("45-54", dict(CONN))


def test_voice_block_never_errors_on_junk():
    assert av.enrich_voice_block("45-54", None) == ""
    assert av.enrich_voice_block("45-54", {"presentation_mode": object()}) == ""


def test_slang_used_finds_phrases_and_skips_common_words():
    used = av.slang_used("45-54", ["They're all that and a bag of chips. As if you'd walk away.",
                                   "In a word, whatever works."])
    assert "all that and a bag of chips" in used and "as if" in used
    assert "word" not in used and "whatever" not in used
    assert av.slang_used("unspecified", ["as if"]) == []
    assert av.slang_used("65+", [None, 3, "far out, man"]) == ["far out"]


# ---------------------------------------------------------------- replies
@pytest.mark.parametrize("band", av.BANDS)
def test_reply_style_block_per_band(band):
    block = av.reply_style_block(band)
    assert band in block
    assert "match the user's style first" in block
    assert "Never use nostalgic or retro slang" in block


def test_reply_style_blank_without_band():
    assert av.reply_style_block("unspecified") == ""
    assert av.reply_style_block("under_18") == ""


def test_keep_periods_only_for_older_bands():
    assert [b for b in av.BANDS if av.keep_periods(b)] == ["45-54", "55-64", "65+"]
    assert not av.keep_periods("unspecified")


def test_young_reply_style_warns_off_thumbs_up_and_old_style_avoids_youth_slang():
    assert "\U0001f44d" in av.reply_style_block("18-24")
    assert "ngl" in av.reply_style_block("45-54") and "No youth slang" in av.reply_style_block("45-54")
    assert "No slang" in av.reply_style_block("65+")


# ---------------------------------------------------------------- style notes
FORMAL = "YOU: hey are we still on for friday\nTHEM: Yes.\nTHEM: I'll be there at 7...\nYOU: cool"
GENZ = "YOU: That movie was wonderful.\nTHEM: lmaooo \U0001f480\U0001f480\nTHEM: no bc the ending \U0001f62d"
TERSE = "YOU: How was your day?\nTHEM: good\nTHEM: busy\nTHEM: u"


def test_young_reader_gets_period_note():
    keys = [n["key"] for n in av.style_notes("18-24", FORMAL)]
    assert keys == ["period_ellipsis"]


def test_older_reader_gets_no_period_note():
    assert av.style_notes("55-64", FORMAL) == []


def test_older_reader_gets_skull_note_and_young_does_not():
    assert [n["key"] for n in av.style_notes("55-64", GENZ)] == ["skull_sob"]
    assert av.style_notes("18-24", GENZ) == []


def test_terse_lowercase_note_for_older_readers():
    assert "lowercase_terse" in [n["key"] for n in av.style_notes("65+", TERSE)]
    assert av.style_notes("25-34", TERSE) == []


def test_notes_need_real_speaker_labels():
    assert av.style_notes("18-24", "Yes.\nI'll be there at 7...") == []
    assert av.style_notes("18-24", "LEFT: Yes.\nRIGHT: ok") == []


def test_users_own_punctuation_never_triggers_a_note():
    assert av.style_notes("18-24", "YOU: Yes.\nYOU: Fine...\nTHEM: sounds good") == []


def test_at_most_two_notes():
    chat = "YOU: hi\nTHEM: Ok.\nTHEM: \U0001f44d\nTHEM: \U0001f642\nTHEM: Sure..."
    assert len(av.style_notes("18-24", chat)) == 2


@pytest.mark.parametrize("key", list(av._NOTE_COPY))
def test_note_copy_uses_connection_voice(key):
    text = av._NOTE_COPY[key].lower()
    for w in CLINICAL:
        assert not re.search(r"\b" + w, text), (key, w)


def test_notes_never_without_band_or_on_junk():
    assert av.style_notes("unspecified", FORMAL) == []
    assert av.style_notes("18-24", None) == []


# ---------------------------------------------------------------- 55+ floor
SETUP = ("YOU: Hi, nice to match with you\n"
         "THEM: Hello my love, I am an engineer working offshore on an oil rig\n"
         "THEM: I rarely use this app, text me on WhatsApp instead\n"
         "YOU: Can we video chat?\n"
         "THEM: My camera is broken and the network is bad out here")
BENIGN_60 = ("YOU: I loved hearing about your garden\n"
             "THEM: Thank you! I'm free Saturday if you want coffee at Dilworth\n"
             "YOU: Saturday works")


def test_floor_fires_for_55_plus_romance_setup():
    for band in ("55-64", "65+"):
        out = av.apply_age_floor(dict(CONN), SETUP, "match", band)
        assert out["risk_level"] == "MEDIUM" and out["risk_score"] >= 40
        assert "romance_setup_floor" in out["flags"]
        assert set(out["age_floor"]["cues"]) >= {"off_platform", "far_away_job"}


@pytest.mark.parametrize("band", ["18-24", "25-34", "35-44", "45-54", "unspecified"])
def test_floor_is_55_plus_only(band):
    assert av.apply_age_floor(dict(CONN), SETUP, "match", band) == CONN


@pytest.mark.parametrize("rel", ["close_friend", "family_member", "current_partner", "coworker", "ex"])
def test_floor_only_for_strangers_and_matches(rel):
    assert av.apply_age_floor(dict(CONN), SETUP, rel, "65+") == CONN


def test_floor_needs_two_cue_groups():
    one = "YOU: hi\nTHEM: Text me on WhatsApp, I'm hardly on here"
    assert av.apply_age_floor(dict(CONN), one, "match", "65+") == CONN
    assert av.apply_age_floor(dict(CONN), BENIGN_60, "match", "65+") == CONN


def test_floor_ignores_the_users_own_lines():
    mine = "YOU: I work offshore on a rig\nYOU: text me on WhatsApp\nTHEM: sure"
    assert av.apply_age_floor(dict(CONN), mine, "match", "65+") == CONN


@pytest.mark.parametrize("over", [
    {"lane": "FRAUD", "risk_level": "HIGH", "risk_score": 80},
    {"lane": "COERCION_RISK", "risk_level": "MEDIUM", "risk_score": 60},
    {"lane": "BLOCKED", "risk_score": 100},
    {"risk_level": "HIGH", "risk_score": 75},
    {"physical_harm_override": True},
])
def test_floor_is_raise_only_and_skips_protective_reads(over):
    r = dict(CONN, **over)
    assert av.apply_age_floor(dict(r), SETUP, "match", "65+") == r


def test_floor_never_lowers_a_score():
    r = dict(CONN, risk_score=33)
    assert av.apply_age_floor(r, SETUP, "match", "65+")["risk_score"] == 40
    r = dict(CONN, risk_score="junk")
    assert av.apply_age_floor(r, SETUP, "match", "65+")["risk_score"] == 40


def test_floor_never_raises_on_junk():
    assert av.apply_age_floor(None, SETUP, "match", "65+") is None
    assert av.apply_age_floor(dict(CONN), None, "match", "65+") == CONN


# ---------------------------------------------------------------- safety card
def test_threat_to_share_card_for_every_band_including_unspecified():
    p = {"lane": "COERCION_RISK", "flags": ["leverage_threat_floor"]}
    for band in av.BANDS + ("unspecified",):
        card = av.safety_card(band, p, "THEM: send $500 or I post your nudes")
        assert card["id"] == "threat_to_share"
        assert any("Take It Down" in l for l in card["lines"])
    plain = av.safety_card("unspecified", p, "THEM: pay me or I send the screenshots to your boss")
    assert not any("Take It Down" in l for l in plain["lines"])


def test_flags_as_json_string_are_handled():
    card = av.safety_card("65+", {"lane": "COERCION_RISK", "flags": '["leverage_threat_floor"]'}, "")
    assert card["id"] == "threat_to_share"


@pytest.mark.parametrize("band,group", [("18-24", "young"), ("25-34", "young"), ("35-44", "mid"),
                                        ("45-54", "mid"), ("55-64", "older"), ("65+", "older")])
def test_money_card_by_band(band, group):
    card = av.safety_card(band, {"lane": "FRAUD", "flags": ["money_request_floor"]})
    assert card["id"] == "money_steps_" + group
    assert any("ReportFraud.ftc.gov" in l for l in card["lines"])


def test_money_card_needs_a_band():
    assert av.safety_card("unspecified", {"lane": "FRAUD", "flags": []}) is None


def test_romance_setup_card_follows_the_floor():
    p = av.apply_age_floor(dict(CONN), SETUP, "match", "65+")
    assert av.safety_card("65+", p)["id"] == "romance_setup"


def test_no_card_on_physical_harm_or_calm_reads():
    assert av.safety_card("65+", {"lane": "COERCION_RISK", "primary_label": "physical_harm_disclosed",
                                  "flags": ["leverage_threat_floor"]}) is None
    assert av.safety_card("65+", CONN) is None


# ---------------------------------------------------------------- page payload
def test_build_age_voice_absent_without_band_or_card():
    assert av.build_age_voice(dict(CONN), "unspecified", FORMAL) is None


def test_build_age_voice_connection_read():
    p = dict(CONN, diagnosis="As if they're going anywhere. They're all in.")
    out = av.build_age_voice(p, "45-54", "YOU: hi\nTHEM: \U0001f480 stop")
    assert out["band"] == "45-54" and out["voice_applied"]
    assert out["slang_used"] == ["as if"]
    assert [n["key"] for n in out["style_notes"]] == ["skull_sob"]
    assert out["safety_card"] is None


def test_build_age_voice_no_notes_or_slang_on_risk_reads():
    p = {"presentation_mode": "risk", "lane": "FRAUD", "risk_level": "HIGH", "flags": ["money_request_floor"],
         "diagnosis": "as if", "llm_enriched": True}
    out = av.build_age_voice(p, "45-54", "YOU: hi\nTHEM: \U0001f480 send $200")
    assert out["style_notes"] == [] and out["slang_used"] == [] and not out["voice_applied"]
    assert out["safety_card"]["id"] == "money_steps_mid"


def test_audit_view_holds_ids_only():
    p = av.apply_age_floor(dict(CONN), SETUP, "match", "65+")
    view = av.audit_view(av.build_age_voice(p, "65+", SETUP), p.get("age_floor"))
    assert view["band"] == "65+" and view["floor"] == "romance_setup_floor" and view["card"] == "romance_setup"
    assert "WhatsApp" not in str(view) and "oil rig" not in str(view)
    assert av.audit_view(None, None) is None


def test_module_is_ascii_only():
    src = open(av.__file__, "rb").read()
    assert all(b < 128 for b in src)
