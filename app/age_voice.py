"""
age_voice.py - age-tuned voice, replies, texting-style notes, and raise-only
age-aware safety context for VibeLenz.

Copyright (c) 2026 Ricky Sessums. All rights reserved.

WHAT IT DOES (owner request 2026-12-01)
  The front door asks for an optional age range. That range:
    1. under_18  -> the read is refused before any processing or storage (Terms are 18+).
    2. Connection reads: the narrative gets one or two slang phrases from the user's
       own teen / early-20s years, played for a wink (enrich_voice_block).
    3. Suggested replies are written the way people that age text today
       (reply_style_block). The user's own YOU: lines still win when they show a style.
    4. Texting-style notes: deterministic, hedged notes when the other person's
       punctuation or emoji habits are easy to misread at the user's age (style_notes).
    5. Safety, raise-only: a romance-setup floor for 55+ on stranger/match chats
       (apply_age_floor) and a steps card on risk reads (safety_card).

EVIDENCE (summarised; sources in the project spec doc)
  - Reader perception differs more than sender style is known: a final period makes a
    short text read less sincere to undergraduates (Binghamton, n=126, students only);
    Gen Z rated emoji messages more sarcastic / passive-aggressive (Herring & Zhukova);
    another pre-registered study found no generational difference in emoji agreement.
    So age only nudges wording and adds hedged notes. It never changes a score except
    through the one raise-only floor below.
  - FTC / FBI: older adults report far larger losses, and are more likely than younger
    adults to lose money to romance scams; financial sextortion mostly targets young males.

DAG PLACEMENT
  main.analyze_screenshots: normalize_band() first; under_18 returns 403 before OCR.
  analyze_text -> apply_age_floor (raise-only) -> interpret_analysis(enrich_voice_block)
  -> generate_replies(reply_style_block, keep_periods) -> build_age_voice(payload).

INVARIANTS
  - "unspecified" (skipped, missing, or unrecognised input) reproduces today's behavior:
    no prompt text added, no floor, no card, no notes.
  - Slang never appears on FRAUD / COERCION_RISK / MEDIUM / HIGH / degraded / physical-harm
    reads. Risk copy stays clinical.
  - Raise-only: nothing here lowers a score or moves a read out of a risk lane.
  - Pure and deterministic: no clock, no randomness, no network, no storage.
    The era table is pinned to REFERENCE_YEAR; re-map it once a year.

DEGRADED BEHAVIOR
  Every public function returns its absent value ("" / [] / None / input unchanged) on
  any internal error. A failure here can never block a read.

AUDIT
  audit_view() -> band, whether voice was applied, slang phrases found, note keys,
  card id, floor id. Ids only, no conversation text.
"""
from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional

SCHEMA_VERSION = "age_voice.v1"
REFERENCE_YEAR = 2026

BANDS = ("18-24", "25-34", "35-44", "45-54", "55-64", "65+")
UNDER_18 = "under_18"
UNSPECIFIED = "unspecified"

RISK_LANES = {"FRAUD", "COERCION_RISK"}
_SKIP_LANES = {"BLOCKED"}

# ----------------------------------------------------------------- band input

_ALIASES = {
    "18-24": "18-24", "18_24": "18-24", "1824": "18-24",
    "25-34": "25-34", "25_34": "25-34", "2534": "25-34",
    "35-44": "35-44", "35_44": "35-44", "3544": "35-44",
    "45-54": "45-54", "45_54": "45-54", "4554": "45-54",
    "55-64": "55-64", "55_64": "55-64", "5564": "55-64",
    "65+": "65+", "65plus": "65+", "65_plus": "65+", "65": "65+",
    "under_18": UNDER_18, "under18": UNDER_18, "u18": UNDER_18, "<18": UNDER_18,
}


def _band_for_age(age: int) -> str:
    if age < 18:
        return UNDER_18
    for lo, hi, band in ((18, 24, "18-24"), (25, 34, "25-34"), (35, 44, "35-44"),
                         (45, 54, "45-54"), (55, 64, "55-64")):
        if lo <= age <= hi:
            return band
    return "65+"


def normalize_band(raw: Any) -> str:
    """Map form input to a band. Unknown, blank, or hostile input -> 'unspecified'
    (today's behavior). A bare whole number 1-120 is read as an exact age."""
    try:
        s = str(raw if raw is not None else "").strip().lower().replace("\u2013", "-").replace(" ", "")
        if not s or len(s) > 12:
            return UNSPECIFIED
        if s in _ALIASES:
            return _ALIASES[s]
        if s.isdigit():
            n = int(s)
            if 1 <= n <= 120:
                return _band_for_age(n)
        return UNSPECIFIED
    except Exception:  # noqa: BLE001
        return UNSPECIFIED


def is_blocked(band: str) -> bool:
    return band == UNDER_18


BLOCK_RESPONSE = {
    "error": "age_blocked",
    "message": "VibeLenz is for adults 18 and older, so it can't read this conversation.",
    "help": [
        "If someone is asking you for photos, threatening to share pictures of you, or asking you "
        "for money, tell a parent or another adult you trust.",
        "NCMEC's free Take It Down service (takeitdown.ncmec.org) can help remove images taken "
        "when you were under 18. You can also report at report.cybertip.org or 1-800-843-5678.",
        "If you are in danger right now, call 911.",
    ],
}

# ----------------------------------------------------------------- era slang
# Slang from each band's teen / early-20s years (birth years counted back from
# REFERENCE_YEAR). Curated: no profanity, sexual or drug terms, song lyrics, movie
# lines, dialect caricature, body words, or anything that reads as suspicion. No
# scanner words (risk, pressure, signal, flag, danger) and nothing that trips the
# enrichment filter (draft, lane).
ERA: Dict[str, Dict[str, Any]] = {
    "18-24": {"era": "right now", "phrases": [
        "no cap", "lowkey", "highkey", "it's giving", "ate", "the ick",
        "understood the assignment", "main character energy", "rizz", "delulu",
        "bet", "locked in", "side quest", "aura"]},
    "25-34": {"era": "the 2010s", "phrases": [
        "on fleek", "bae", "YOLO", "I can't even", "squad goals", "adulting",
        "it me", "yas", "totes", "FOMO", "spill the tea", "#goals", "lit"]},
    "35-44": {"era": "the late '90s and 2000s", "phrases": [
        "that's hot", "epic fail", "my bad", "BFF", "OMG", "stoked", "off the chain",
        "raise the roof", "whatevs", "talk to the hand", "pwned", "booyah"]},
    "45-54": {"era": "the '90s", "phrases": [
        "as if", "talk to the hand", "da bomb", "all that and a bag of chips",
        "booyah", "word", "psych", "not!", "whatever", "peace out",
        "what's the 411", "fly", "props"]},
    "55-64": {"era": "the '80s", "phrases": [
        "rad", "totally tubular", "gnarly", "bodacious", "like, totally",
        "grody to the max", "gag me with a spoon", "take a chill pill", "bogus",
        "no duh", "to the max", "righteous", "dude"]},
    "65+": {"era": "the '60s and '70s", "phrases": [
        "groovy", "far out", "right on", "can you dig it", "outta sight",
        "the skinny", "funky", "copacetic", "keep on truckin'", "what a drag",
        "bummer", "hip", "nifty", "good vibes"]},
}

# Too common to count as deliberate slang when auditing what the model used.
_AMBIGUOUS = {"word", "whatever", "fly", "props", "ate", "bet", "hip", "funky",
              "lit", "dude", "rad", "aura", "bummer", "omg", "lowkey", "highkey"}


def voice_eligible(result: Dict[str, Any], band: str) -> bool:
    """Slang only on calm connection reads."""
    try:
        if band not in BANDS or not isinstance(result, dict):
            return False
        if str(result.get("presentation_mode") or "") != "connection":
            return False
        if str(result.get("lane") or "") in RISK_LANES | _SKIP_LANES:
            return False
        if str(result.get("risk_level") or "LOW").upper() in {"HIGH", "MEDIUM", "WITHHELD"}:
            return False
        if result.get("degraded") or result.get("age_floor") or result.get("physical_harm_override"):
            return False
        if str(result.get("primary_label") or "") == "physical_harm_disclosed":
            return False
        return True
    except Exception:  # noqa: BLE001
        return False


def enrich_voice_block(band: str, result: Dict[str, Any]) -> str:
    """Extra instructions for the connection-mode narrative call. '' when ineligible."""
    try:
        if not voice_eligible(result, band):
            return ""
        era = ERA[band]
        phrases = ", ".join(f'"{p}"' for p in era["phrases"])
        when = ("their slang from right now" if band == "18-24"
                else f"slang from their teens and early 20s ({era['era']})")
        return (
            "AGE-TUNED VOICE (applies to this read only; it overrides the 'never force slang' line):\n"
            f"- The user is {band}. Season the read with one or two phrases of {when}, "
            "played for a wink, like an old friend teasing them. Choose only from: "
            f"{phrases}.\n"
            "- Use them in diagnosis or accountability. Keep practical_next_steps plain and clear. "
            "Never put slang inside a quote from the chat or in watch_items / alt_reads.\n"
            "- The phrase has to fit what it means. If none fits naturally, use none: accuracy beats the bit.\n"
            "- Joke about the situation, never at the user or the other person. Skip the slang "
            "entirely if the read is about hurt, disrespect, or someone pulling away.\n"
            "- Don't mention the user's age, generation, or decade, and don't explain the slang.\n"
            "- Punctuation and emoji habits vary a lot by age. Don't treat a period, an ellipsis, "
            "or an emoji as interest or disinterest on its own."
        )
    except Exception:  # noqa: BLE001
        return ""


def slang_used(band: str, texts: Iterable[Any]) -> List[str]:
    """Era phrases that appear in the narrative (audit only)."""
    try:
        if band not in BANDS:
            return []
        blob = " ".join(t for t in texts if isinstance(t, str))
        found = []
        for p in ERA[band]["phrases"]:
            if p.lower() in _AMBIGUOUS:
                continue
            pat = re.escape(p).replace(r"\ ", r"\s+")
            if re.search(r"(?<![\w#])" + pat + r"(?!\w)", blob, re.I):
                found.append(p)
        return found
    except Exception:  # noqa: BLE001
        return []


# ----------------------------------------------------------------- replies
# How people in each band text today (not their teen slang). Sources: AARP texting
# etiquette guidance, Weber State / UCLA generational texting studies, Perspectus
# Global emoji survey. Each is a fallback: the user's own YOU: lines win.
_REPLY_STYLE = {
    "18-24": (
        "- Text like someone 18-24 texts today: lowercase, no trailing periods, short.\n"
        "- Abbreviations are fine when natural (lol, fr, ngl, tbh, rn). Light current slang only if it fits.\n"
        "- If you use an emoji for something funny, use \U0001f62d or \U0001f480, not \U0001f602. "
        "Never send a lone \U0001f44d or \U0001f642; to this age group they read cold.\n"
    ),
    "25-34": (
        "- Text like someone 25-34 texts today: mostly lowercase or casual sentence case, light punctuation.\n"
        "- 'haha' and 'lol' are fine. One emoji at most (\U0001f602 or \U0001f643 are typical).\n"
        "- No heavy Gen Z slang (no cap, rizz, ate) and no 2010s slang revival.\n"
    ),
    "35-44": (
        "- Text like someone 35-44 texts today: casual sentence case, contractions, normal punctuation.\n"
        "- 'haha' or 'lol' is fine. At most one emoji (\U0001f602 or \U0001f60a).\n"
        "- No current youth slang or abbreviations like ngl, fr, rn.\n"
    ),
    "45-54": (
        "- Text like someone 45-54 texts today: normal capitalization and punctuation, full words.\n"
        "- 'Haha' or 'LOL' is fine. \U0001f60a \U0001f602 \U0001f44d are fine if the chat is friendly.\n"
        "- No youth slang or abbreviations (ngl, fr, rn, lowkey). Don't use '...' between thoughts.\n"
    ),
    "55-64": (
        "- Text like someone 55-64 texts today: full sentences, capital letters, periods are fine.\n"
        "- Warm and plain. No slang or abbreviations beyond 'LOL'. At most one simple emoji (\U0001f642 or \U0001f60a).\n"
        "- Don't use '...' between thoughts; younger readers can take it as ominous.\n"
    ),
    "65+": (
        "- Text like someone 65 or older texts today: full sentences, proper capitalization and punctuation, polite.\n"
        "- Plain words. No slang, no abbreviations. Emoji optional and simple (\U0001f642 or \U0001f60a).\n"
        "- Don't use '...' between thoughts; younger readers can take it as ominous.\n"
    ),
}


def reply_style_block(band: str) -> str:
    """Style rules for the reply engine. '' -> the engine keeps its current rules."""
    try:
        if band not in BANDS:
            return ""
        return (
            "TEXTING STYLE (the user's age range is " + band + "):\n"
            + _REPLY_STYLE[band]
            + "- If the user's own YOU: messages show a clear style (caps, punctuation, emoji, "
            "abbreviations), match the user's style first. This age profile is only the fallback.\n"
            "- Never use nostalgic or retro slang in replies. Replies must sound current for this age.\n"
            "- The three suggestions take different approaches, but all three sound like the same person: the user.\n"
        )
    except Exception:  # noqa: BLE001
        return ""


def keep_periods(band: str) -> bool:
    """Older bands end sentences with periods; don't strip them from suggestions."""
    return band in {"45-54", "55-64", "65+"}


# ----------------------------------------------------------------- style notes
_LABEL = re.compile(r"^\s*(YOU|THEM|LEFT|RIGHT|ME)\s*:\s*(.*)$", re.I)
_THUMBS = "\U0001f44d"
_SLIGHT_SMILE = "\U0001f642"
_SKULL = "\U0001f480"
_SOB = "\U0001f62d"

_NOTE_COPY = {
    "period_ellipsis": "A period at the end of a short text, or a '\u2026' between thoughts, can read "
                       "cold or ominous. For a lot of people it's just how they learned to type, so go "
                       "by what they actually say, not the punctuation.",
    "thumbs_up": "A \U0001f44d can feel like a brush-off, but plenty of people mean it as a plain, friendly yes.",
    "slight_smile": "\U0001f642 can read as a dig to some people. To others it's just a smile. "
                    "Don't build a theory on it.",
    "skull_sob": "\U0001f480 and \U0001f62d usually mean something was funny, not that anyone is upset.",
    "lowercase_terse": "Short, lowercase replies with no punctuation are normal texting for a lot of "
                       "people, not a sign they're bored. Look at whether they answer your questions "
                       "and add something of their own.",
}
STYLE_HEADING = "Style, not subtext"


def _them_lines(text: str) -> List[str]:
    """Other party's lines. Unlike safety floors (which fail closed to every line), notes
    need real attribution: no YOU/THEM labels -> no notes."""
    lines = (text or "").splitlines()
    if not any(re.match(r"^\s*THEM\s*:", l, re.I) for l in lines):
        return []
    out = []
    for l in lines:
        m = _LABEL.match(l)
        if m and m.group(1).upper() == "THEM" and m.group(2).strip():
            out.append(m.group(2).strip())
    return out


def style_notes(band: str, text: str) -> List[Dict[str, str]]:
    """Up to two hedged notes about the other person's typing habits, for the user's band."""
    try:
        if band not in BANDS:
            return []
        them = _them_lines(text)
        if not them:
            return []
        young = band in {"18-24", "25-34"}
        older = band in {"45-54", "55-64", "65+"}
        mid_or_older = band not in {"18-24", "25-34"}
        joined = "\n".join(them)
        period_short = any(re.search(r"[A-Za-z0-9]\.$", l) and not l.endswith("..") and len(l.split()) <= 6
                           for l in them)
        ellipsis = any(("..." in l) or ("\u2026" in l) for l in them)
        letters = [l for l in them if re.search(r"[A-Za-z]", l)]
        lowercase_terse = (
            len(letters) >= 3
            and all(not re.search(r"[A-Z]", l) for l in letters)
            and all(not re.search(r"[.!?]$", l) for l in letters)
            and sum(len(l.split()) for l in letters) / len(letters) <= 5
        )
        keys: List[str] = []
        if young and (period_short or ellipsis):
            keys.append("period_ellipsis")
        if young and _THUMBS in joined:
            keys.append("thumbs_up")
        if young and _SLIGHT_SMILE in joined:
            keys.append("slight_smile")
        if mid_or_older and (_SKULL in joined or _SOB in joined):
            keys.append("skull_sob")
        if older and lowercase_terse:
            keys.append("lowercase_terse")
        return [{"key": k, "text": _NOTE_COPY[k]} for k in keys[:2]]
    except Exception:  # noqa: BLE001
        return []


# ----------------------------------------------------------------- 55+ floor
# Early romance-scam setup, before any money ask. Other party's lines only. Two or
# more distinct cue groups on a stranger / dating-match chat raise the read to a
# protective MEDIUM. Unvalidated heuristic: eval cases in evals/cases.jsonl.
_OFF_PLATFORM = re.compile(
    r"\b(?:what'?s\s?app|telegram|google\s+chat|hangouts|wechat|kik|viber)\b|"
    r"\b(?:get|move|go)\s+off\s+(?:(?:this|the)\s+(?:app|site)|here)\b|"
    r"\b(?:delete|deleting|leaving|closing)\s+(?:this|the|my)\s+(?:app|site|account|profile)\b|"
    r"\b(?:rarely|hardly|barely|not\s+often)\s+(?:on|use)\s+(?:here|this\s+app|this\s+site)\b", re.I)
_NO_VIDEO = re.compile(
    r"\b(?:camera|webcam|front\s+cam(?:era)?)\s+(?:is\s+)?(?:broken|cracked|not\s+working|doesn'?t\s+work)\b|"
    r"\bcan'?t\s+(?:video|facetime|face\s*time|do\s+(?:a\s+)?video|video\s*call|video\s*chat|meet\s+(?:yet|until))\b|"
    r"\bno\s+video\s+calls?\b|"
    r"\b(?:not|isn'?t)\s+allowed\s+to\s+(?:video|call|use\s+(?:my\s+)?(?:phone|camera))\b|"
    r"\b(?:bad|poor|weak|no)\s+(?:connection|network|internet|wifi|signal)\s+(?:here|out\s+here|on\s+the\s+(?:rig|ship|base))\b",
    re.I)
_FAR_JOB = re.compile(
    r"\b(?:oil\s+rig|offshore|on\s+a\s+(?:rig|ship|vessel)|deployed|deployment|peace\s*keeping|"
    r"stationed\s+(?:overseas|abroad)|un\s+(?:doctor|mission|peacekeeper)|"
    r"(?:working|work|contract|job|project)\s+(?:overseas|abroad|out\s+of\s+the\s+country)|"
    r"(?:army|military|navy)\s+(?:general|surgeon|doctor|mission|base\s+overseas))\b", re.I)
_FAST_LOVE = re.compile(
    r"\b(?:my\s+(?:love|queen|king|darling|future\s+wife|future\s+husband)|soul\s*mate|"
    r"god\s+(?:sent|brought|led)\s+(?:you|me)|destin(?:y|ed)\s+(?:brought|for)|"
    r"never\s+felt\s+this\s+way|falling\s+(?:in\s+love\s+with|for)\s+you|i\s+love\s+you)\b", re.I)
_CUES = (("off_platform", _OFF_PLATFORM), ("no_video", _NO_VIDEO),
         ("far_away_job", _FAR_JOB), ("fast_love", _FAST_LOVE))
_FLOOR_BANDS = {"55-64", "65+"}
_FLOOR_REL = {"stranger", "match"}
FLOOR_ID = "romance_setup_floor"
FLOOR_SCORE = 40


def romance_setup_cues(text: str) -> List[str]:
    them = "\n".join(_them_lines(text)) if _them_lines(text) else (text or "")
    return [name for name, pat in _CUES if pat.search(them)]


def apply_age_floor(result: Dict[str, Any], text: str, relationship_type: str, band: str) -> Dict[str, Any]:
    """Raise-only. 55+ on a stranger / match chat, 2+ romance-setup cue groups, read not
    already protective -> score >= 40, risk_level MEDIUM, flag romance_setup_floor."""
    if not isinstance(result, dict):
        return result
    try:
        if band not in _FLOOR_BANDS:
            return result
        if str(relationship_type or "").strip().lower() not in _FLOOR_REL:
            return result
        lane = str(result.get("lane") or "")
        if lane in RISK_LANES | _SKIP_LANES or result.get("physical_harm_override"):
            return result
        if str(result.get("risk_level") or "LOW").upper() in {"MEDIUM", "HIGH", "WITHHELD"}:
            return result
        cues = romance_setup_cues(text)
        if len(cues) < 2:
            return result
        out = dict(result)
        before = {"risk_score": out.get("risk_score"), "risk_level": out.get("risk_level")}
        try:
            score = int(out.get("risk_score", 0) or 0)
        except (TypeError, ValueError):
            score = 0
        out["risk_score"] = max(score, FLOOR_SCORE)
        out["risk_level"] = "MEDIUM"
        flags = [f for f in (out.get("flags") or []) if f not in ("No signals detected", "No concerning patterns detected")]
        out["flags"] = list(dict.fromkeys(flags + [FLOOR_ID]))
        out["age_floor"] = {"fired": FLOOR_ID, "cues": cues, "band": band, "before": before}
        return out
    except Exception as e:  # noqa: BLE001
        out = dict(result)
        out["age_floor_error"] = type(e).__name__
        return out


# ----------------------------------------------------------------- safety card
_FRAUD_FLOORS = {"investment_pitch_floor", "money_request_floor", "money_mule_floor"}
_SEXUAL_IMAGE = re.compile(
    r"\b(?:nudes?|naked|explicit|intimate|sexy|private\s+(?:pics?|photos?|pictures?|videos?)|"
    r"pics?\s+of\s+you|what\s+you\s+sent\s+me|your\s+body)\b", re.I)

_MONEY_LINES = {
    "young": [
        "Don't send money, gift cards, or crypto to someone you haven't met in person.",
        "Payment apps like Zelle, Venmo, and Cash App work like cash. Once it's sent, it's usually gone.",
        "A job or gig that asks you to pay first, or to move money for someone, is a scam.",
        "Report it at ReportFraud.ftc.gov.",
    ],
    "mid": [
        "Don't send money, gift cards, crypto, or a wire to someone you haven't met in person.",
        "If you already sent money, call your bank or the payment app today. Speed matters.",
        "Report it at ReportFraud.ftc.gov.",
    ],
    "older": [
        "Don't send money, gift cards, crypto, or a wire to someone you haven't met in person, whatever the story.",
        "For people 60 and older, investment and romance scams cause some of the largest reported losses, "
        "and many start on social media.",
        "If you already sent money, call your bank today. Speed matters.",
        "Free help: AARP Fraud Watch Network Helpline, 877-908-3360. Report it at ReportFraud.ftc.gov.",
    ],
}


def _flags(payload: Dict[str, Any]) -> List[str]:
    f = payload.get("flags") or []
    if isinstance(f, str):
        try:
            import json
            f = json.loads(f)
        except Exception:  # noqa: BLE001
            f = [f]
    return [str(x) for x in f if x]


def safety_card(band: str, payload: Dict[str, Any], text: str = "") -> Optional[Dict[str, Any]]:
    """One steps card for a protective read. Priority: sextortion > romance setup > money.
    The sextortion card shows for every band, including unspecified: safety help never
    depends on an optional field. The other two need a band."""
    try:
        if not isinstance(payload, dict):
            return None
        if str(payload.get("primary_label") or "") == "physical_harm_disclosed":
            return None
        lane = str(payload.get("lane") or "")
        if lane in _SKIP_LANES:
            return None
        flags = set(_flags(payload))
        if "leverage_threat_floor" in flags:
            lines = [
                "Don't send money. Paying doesn't guarantee anything gets deleted.",
                "Stop replying, but don't delete the chat. Save screenshots, usernames, and payment details.",
                "Report it to the FBI at tips.fbi.gov or 1-800-CALL-FBI.",
            ]
            if _SEXUAL_IMAGE.search(text or ""):
                lines.append("If any image was taken when you were under 18, NCMEC's free Take It Down "
                             "service (takeitdown.ncmec.org) can help get it removed.")
            return {"id": "threat_to_share", "title": "If someone is threatening to share something", "lines": lines}
        if band not in BANDS:
            return None
        if payload.get("age_floor"):
            return {"id": "romance_setup", "title": "Before this goes any further", "lines": [
                "Ask for a live video call. Someone real can make that happen within a few days.",
                "Don't move to another messaging app until you've seen them on video.",
                "Never send money, gift cards, or crypto to someone you haven't met in person, no matter the reason.",
                "Free help: AARP Fraud Watch Network Helpline, 877-908-3360.",
            ]}
        if lane == "FRAUD" or (flags & _FRAUD_FLOORS):
            group = "young" if band in {"18-24", "25-34"} else ("mid" if band in {"35-44", "45-54"} else "older")
            return {"id": "money_steps_" + group, "title": "Before you send anything", "lines": list(_MONEY_LINES[group])}
        return None
    except Exception:  # noqa: BLE001
        return None


# ----------------------------------------------------------------- page payload
def build_age_voice(payload: Dict[str, Any], band: str, text: str = "") -> Optional[Dict[str, Any]]:
    """What the results page and the audit line need. None when there is nothing to add."""
    try:
        if not isinstance(payload, dict):
            return None
        card = safety_card(band, payload, text)
        is_conn = (str(payload.get("presentation_mode") or "") == "connection"
                   and str(payload.get("lane") or "") not in RISK_LANES
                   and not payload.get("age_floor"))
        notes = style_notes(band, text) if is_conn else []
        applied = voice_eligible(payload, band) and bool(payload.get("llm_enriched"))
        used = slang_used(band, [payload.get(k) for k in
                                 ("diagnosis", "reasoning", "practical_next_steps", "accountability")]) if applied else []
        if band not in BANDS and not card:
            return None
        return {
            "band": band if band in BANDS else UNSPECIFIED,
            "voice_applied": applied,
            "slang_used": used,
            "style_heading": STYLE_HEADING,
            "style_notes": notes,
            "safety_card": card,
        }
    except Exception:  # noqa: BLE001
        return None


def audit_view(age_voice: Optional[Dict[str, Any]], floor: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    try:
        if not age_voice and not floor:
            return None
        av = age_voice or {}
        return {
            "schema": SCHEMA_VERSION,
            "band": av.get("band", UNSPECIFIED),
            "voice_applied": bool(av.get("voice_applied")),
            "slang_used": list(av.get("slang_used") or []),
            "notes": [n.get("key") for n in (av.get("style_notes") or [])],
            "card": (av.get("safety_card") or {}).get("id"),
            "floor": (floor or {}).get("fired"),
            "floor_cues": list((floor or {}).get("cues") or []),
        }
    except Exception:  # noqa: BLE001
        return None
