"""A dating-app match is a new person: never told "you know each other" (2026-12-01).

Copyright (c) 2026 Ricky Sessums. All rights reserved.

Bug: on the backup engine (AI unavailable), relationship_type "match" in a non-dating
domain was labeled relationship_context and got "You know each other - this is not a
stranger dynamic" plus an "established relationship" accountability line. Meanwhile the
picker's "current_partner" never got the established-relationship read at all.
"""
import pytest

from app.analyzer_combined import analyze_text
from app.interpreter import interpret_analysis

CHAT = ("YOU: I enjoyed our call yesterday. You tell a good story.\n"
        "THEM: Ha! The fishing trip one had me laughing.\n"
        "YOU: There are more where that came from.\n"
        "THEM: Coffee at the bakery on Central Saturday at 10?")


def _read(rel):
    r = analyze_text(CHAT, relationship_type=rel, use_llm=False)
    return r, interpret_analysis(r, extracted_text=CHAT, relationship_type=rel,
                                 requested_mode="connection", use_llm=False)


def test_match_is_not_told_you_know_each_other():
    r, out = _read("match")
    assert r["primary_label"] != "relationship_context"
    assert "know each other" not in out["diagnosis"].lower()
    assert "established relationship" not in out["accountability"].lower()


@pytest.mark.parametrize("rel", ["current_partner", "ex"])
def test_established_relationships_keep_the_baseline_read(rel):
    r, out = _read(rel)
    assert r["primary_label"] == "relationship_context"
    assert "established relationship" in out["accountability"].lower()


def test_stranger_unchanged():
    r, out = _read("stranger")
    assert r["primary_label"] != "relationship_context"
    assert "established relationship" not in out["accountability"].lower()


def test_match_still_gets_scam_screening():
    scam = ("THEM: I love you already, my camera is broken\n"
            "THEM: Please send $400 in gift cards so I can fly to see you\n"
            "YOU: hmm")
    r = analyze_text(scam, relationship_type="match", use_llm=False)
    assert r["lane"] == "FRAUD"
