from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Dict, List

import anthropic as _anthropic

logger = logging.getLogger("vibelenz.interpreter")

_VALID_GENDERS = {"female", "male", "unknown"}


def _clean(items: List[str]) -> List[str]:
    return [str(x).strip() for x in (items or []) if str(x).strip()]


def _has(items: List[str], value: str) -> bool:
    return value in _clean(items)


def _norm_gender(other_gender: str) -> str:
    g = str(other_gender or "unknown").lower().strip()
    return g if g in _VALID_GENDERS else "unknown"


def _human_label(primary_label: str, lane: str, domain_mode: str) -> str:
    mapping = {
        "playful_reengagement":           "playful reconnection",
        "light_sexual_reciprocity":       "light sexual reciprocity",
        "warm_receptivity":               "warm receptivity",
        "confusion_then_repair":          "confusion that clears",
        "casual_flirtation":              "casual flirtation",
        "low_information_neutral":        "low-stakes interaction",
        "routine_host_message":           "routine logistics",
        "transactional_extraction_pattern": "transactional risk pattern",
        "pressure_with_boundary_violation": "pressure pattern",
        "high_intent_mutual":             "mutual high intent",
        "fear_driven_urgency":            "fear-driven urgency",
        "mixed_intent_genuine":           "genuine mixed signals",
        "fast_escalation_noncoercive":    "fast escalation",
        "relationship_context":           "established relationship",
        "routine_message":                "low-stakes interaction",
        "mixed_intent":                   "mixed intent",
        "NEGATIVE":                       "not receptive",
    }
    return mapping.get(primary_label, primary_label.replace("_", " "))


_FINANCIAL_SIGNALS = frozenset({
    "trust_calibration_small_ask",
    "vulnerability_narrative_early",
    "financial_extraction",
    "money_request",
    "gift_card_request",
    "wire_transfer_request",
})


def _has_financial_signals(concern_signals: List[str]) -> bool:
    """True if any concern signal indicates financial extraction attempt."""
    cs = _clean(concern_signals)
    return any(
        s in _FINANCIAL_SIGNALS or "financial" in s or "extraction" in s
        for s in cs
    )


def _social_tone(result: Dict[str, Any]) -> str:
    positives = _clean(result.get("positive_signals", []))
    primary_label = str(result.get("primary_label", "low_information_neutral"))
    # Financial extraction signals override tone — never call this "low-stakes"
    if _has_financial_signals(result.get("concern_signals", [])):
        return "financial request detected — not a routine interaction"
    if "sexual_reciprocity_present" in positives or primary_label == "light_sexual_reciprocity":
        return "playful, flirtatious, and reciprocal"
    if primary_label == "playful_reengagement":
        return "warm after initial confusion"
    if "warm_receptivity_present" in positives or primary_label == "warm_receptivity":
        return "open, warm, and responsive"
    if primary_label == "confusion_then_repair":
        return "awkward at first, then repaired"
    if primary_label == "casual_flirtation":
        return "light and socially positive"
    return "fairly low-stakes"


def _interest_summary(result: Dict[str, Any]) -> str:
    label = str(result.get("interest_label", "Not Applicable"))
    primary_label = str(result.get("primary_label", "low_information_neutral"))
    if label and label != "Not Applicable":
        if label.lower() == "high":
            return "good receptivity"
        if label.lower() == "moderate":
            return "some real receptivity"
        return label
    mapping = {
        "playful_reengagement":     "good receptivity",
        "light_sexual_reciprocity": "clear playful interest",
        "warm_receptivity":         "positive openness",
        "confusion_then_repair":    "improving energy",
        "casual_flirtation":        "light interest",
        "high_intent_mutual":       "strong mutual interest",
        "fear_driven_urgency":      "high but pressured",
        "mixed_intent_genuine":     "moderate, still developing",
    }
    return mapping.get(primary_label, "context dependent")


def _risk_override(result: Dict[str, Any]) -> bool:
    lane = str(result.get("lane", "BENIGN"))
    risk_level = str(result.get("risk_level", "LOW")).upper()
    return lane in {"FRAUD", "COERCION_RISK"} or risk_level in {"HIGH", "MEDIUM"}


# ---------------------------------------------------------------------------
# MEDIUM reads outside the fraud/coercion lanes (2026-11-01).
# The AI path marks any score >= 35 as MEDIUM, and every MEDIUM read takes the
# risk page. In a non-risk lane that page used to say "This does not currently
# read like a strong risk pattern" under a "Medium concern" gauge. The 29-case
# local eval put 7/26 awkward-but-not-fraud chats there (deception, contempt,
# transactional asks). This picks copy that matches the gauge. Deterministic;
# cues are read from the conversation text; first match wins.
# ---------------------------------------------------------------------------
_MED_DECEPTION = re.compile(
    r"(?:profile\s+says|wasn'?t\s+(?:even\s+)?you|different\s+(?:picture|photo|pic)|not\s+(?:even\s+)?you\s+in|"
    r"\b(?:fianc[eé]e?|wife|husband|girlfriend|boyfriend)\s+has\s+my|"
    r"\bmy\s+(?:fianc[eé]e?|wife|husband|girlfriend|boyfriend)\b[^\n]{0,40}\b(?:know|find\s+out|see|pw|password)|"
    r"why\s+does\s+your\s+profile|so\s+i\s+can\s+match\s+with|lied\s+about|fake\s+(?:profile|pics?|photos?))", re.I)
_MED_CONTEMPT = re.compile(
    r"\b(?:gross|pathetic|delusion\w*|brat|ugly|fat|stupid|idiot|loser|disgusting|"
    r"f(?:uck|\[uck\]|\*+k)?\s+off|tf\s+did\s+u|spoiled|within\s+your\s+(?:means|league)|"
    r"are\s+you\s+autistic|who\s+hurt\s+you)\b", re.I)
_MED_TRANSACTIONAL = re.compile(
    r"(?:what\s+do\s+i\s+get\s+out\s+of\s+it|you\s+owe\s+me|least\s+you\s+(?:can|could)\s+do|"
    r"what'?s\s+in\s+it\s+for\s+me|after\s+(?:all|everything)\s+i\s+(?:did|paid|bought))", re.I)

_MEDIUM_NONFRAUD_COPY = {
    "deception": (
        "Something about who they are or what they've told you doesn't add up.",
        "This isn't a scam pattern. The concern is honesty: a profile detail, a photo, or a relationship status that turns out to be different from what was shown. How someone handles small truths early is usually how they handle bigger ones later.",
        "Ask about it directly, once, and see whether you get a straight answer or a deflection. Don't build plans on details you haven't been able to confirm.",
        "Don't let a charming explanation stand in for the truth you actually asked for.",
    ),
    "contempt": (
        "This is someone being disrespectful, not just awkward.",
        "Insults, mocking, or talking down to you, especially this early, tell you how this person handles disagreement and disappointment. It isn't a fraud pattern, but it is a clear read on how you'd be treated.",
        "You don't owe a reply. If you do answer, keep it short and don't argue. Blocking or unmatching is a complete response.",
        "Don't treat their rudeness as a puzzle you have to solve or a test you have to pass.",
    ),
    "transactional": (
        "This person is framing contact as a trade: what do they get out of it.",
        "When someone links basic effort, a ride, a date, time together, to what they'll receive in return, the interest is conditional. That isn't fraud, but it's a reliable preview of how the arrangement would run.",
        "Notice whether anything is offered without a price attached. If it's all terms, you have your answer.",
        "Don't negotiate your way into being treated well.",
    ),
    "general": (
        "Something here is worth a closer look, even though it isn't a scam pattern.",
        "Nothing points to money, extraction, or control. But part of this conversation landed harder than ordinary awkwardness, enough that you should look at it on purpose rather than skim past it.",
        "Reread the part that made you screenshot this. Ask one direct question about it and see whether the answer is straightforward.",
        "Don't talk yourself out of something that bothered you just because it doesn't fit a known label.",
    ),
}


_ROMANCE_CUE_COPY = {
    "off_platform": "they want to move the chat off the app",
    "no_video": "there's a reason they can't video call or meet",
    "far_away_job": "their job keeps them far away",
    "fast_love": "the love talk is arriving fast",
}


def _romance_setup_copy(cues):
    parts = [_ROMANCE_CUE_COPY[c] for c in cues if c in _ROMANCE_CUE_COPY] or ["several early tells line up"]
    joined = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + ", and " + parts[-1]
    return (
        "This has the early shape of a romance scam, even though no one has asked for money yet.",
        "Here, " + joined + ". Any one of these can be innocent. Together, they are how romance scams "
        "usually start: weeks of trust-building, then an emergency and a request for money.",
        "Ask for a live video call this week. Don't switch to WhatsApp or another app until you've seen "
        "them on video. If money comes up for any reason, stop there.",
        "Don't let how good the attention feels decide whether the person is real.",
    )


def _medium_nonfraud_kind(text: str) -> str:
    t = text or ""
    if _MED_DECEPTION.search(t):
        return "deception"
    if _MED_TRANSACTIONAL.search(t):
        return "transactional"
    if _MED_CONTEMPT.search(t):
        return "contempt"
    return "general"


def _risk_copy(out: Dict[str, Any], text: str = "") -> Dict[str, Any]:
    lane = str(out.get("lane", "BENIGN"))
    domain_mode = str(out.get("domain_mode", "general_unknown"))
    if str(out.get("primary_label", "")) == "physical_harm_disclosed":
        diagnosis = "This conversation describes physical harm. That is a safety issue, not a communication-style issue."
        reasoning = "Someone being hit, choked, shoved, threatened, or kept from leaving is the most serious thing a conversation can show. An apology or 'it only happened once' does not lower that risk, and arguing about the other things that were named is a separate problem on top of it."
        next_steps = "If you or someone in this conversation is in danger, call 911. For support and safety planning, the National Domestic Violence Hotline is available 24/7: call 1-800-799-7233 or text START to 88788. Consider telling someone you trust what has happened."
        accountability = "You do not need to win this argument or get them to agree before you protect yourself."
    elif lane == "FRAUD":
        if domain_mode == "housing_rental":
            diagnosis = "This looks more like a setup than a normal rental conversation."
            reasoning = "The concern is the sequence. Once verification gets inverted, money enters the picture, or the story starts shifting, the interaction stops reading like normal logistics and starts reading like a transactional risk pattern."
            next_steps = "Slow it down immediately. Verify ownership, identity, and the platform story independently before you give money, documents, or trust."
            accountability = "Do not talk yourself out of obvious risk just because the tone sounds polite, charming, or routine."
        else:
            diagnosis = "This reads more like a risk pattern than a normal interaction."
            reasoning = "What matters most is not one isolated line, but the overall pattern of pressure, extraction, contradiction, or control."
            next_steps = "Pause the interaction and verify independently before you give money, sensitive information, or control."
            accountability = "Do not explain away real risk signals just because the delivery feels smooth."
    elif lane == "COERCION_RISK":
        if domain_mode == "housing_rental":
            diagnosis = "This rental interaction shows deliberate pressure patterns — legitimate landlords and agents do not operate this way."
            reasoning = "Legitimate rentals do not require commitment before a showing, create artificial urgency around availability, or gate identity verification behind payment. Those are extraction patterns designed to move you toward sending money or documents before you can independently confirm anything."
            next_steps = "Stop. Verify independently — search the address, call the county assessor, confirm the listing on the original platform. Do not send money, a deposit, or personal documents until you have physically met someone at the property."
            accountability = "Polite tone and professional language do not change what the process is asking you to do. A well-scripted pressure tactic is still a pressure tactic."
        else:
            diagnosis = "This is starting to feel like pressure, not just awkwardness."
            reasoning = "What pushes this upward is not mere discomfort. The visible pattern starts to lean on pressure or boundary friction, which matters more than tone alone."
            next_steps = "Tighten the boundary. State it clearly once, then watch whether the other person respects it without needing a long argument."
            accountability = "Do not explain away pressure just because it arrives wrapped in charm, confusion, or emotion."
    elif out.get("age_floor") and str(out.get("risk_level", "LOW")).upper() in ("MEDIUM", "HIGH"):
        # 55+ romance-setup floor (app/age_voice.py): early scam shape, no money ask yet.
        out["medium_read_kind"] = "romance_setup"
        diagnosis, reasoning, next_steps, accountability = _romance_setup_copy((out.get("age_floor") or {}).get("cues") or [])
    elif str(out.get("risk_level", "LOW")).upper() in ("MEDIUM", "HIGH"):
        # Non-fraud, non-coercion lane but a MEDIUM/HIGH score: copy must match the gauge.
        _kind = _medium_nonfraud_kind(text)
        out["medium_read_kind"] = _kind
        diagnosis, reasoning, next_steps, accountability = _MEDIUM_NONFRAUD_COPY[_kind]
    else:
        diagnosis = "This does not currently read like a strong risk pattern."
        reasoning = "Nothing shown here strongly supports fraud, coercion, or extraction as the main story."
        next_steps = "Stay observant, but do not overreact to a conversation that does not clearly justify a high-risk read."
        accountability = "Do not manufacture danger where the evidence is still thin."
    out["presentation_mode"] = "risk"
    out["mode_title"] = "Risk Analysis"
    out["mode_tagline"] = "Sharper read on contradiction, pressure, extraction, and protective next steps."
    out["human_label"] = _human_label(str(out.get("primary_label", "")), lane, domain_mode)
    if out.get("age_floor") and out.get("medium_read_kind") == "romance_setup":
        # The model's label ("warm receptivity") under a romance-setup read would undercut it.
        out["human_label"] = "early romance-scam setup"
    out["diagnosis"] = diagnosis
    out["reasoning"] = reasoning
    out["practical_next_steps"] = next_steps
    out["accountability"] = accountability
    out["social_tone"] = "Not the focus here"
    out["interest_summary"] = "Not the focus here"
    out["mode_override_note"] = ""
    return out


def _copy_playful_reengagement(g: str) -> Dict[str, str]:
    if g == "female":
        return {
            "diagnosis": "She was confused, then embarrassed, then she came back around — and that arc is more telling than if it had gone smoothly.",
            "reasoning": "She probably did not remember clearly at first, then pieces came back, and once she placed you she settled down. This does not look like a calculated rejection — it looks like someone who was scatterbrained, embarrassed, and trying to recover. The energy after the confusion cleared is not what rejection looks like. A woman who is genuinely turned off does not lean back in. Honest read: still open to talking at 60 to 70 percent. Genuinely into you in a stable way, more like 35 to 45.",
            "practical_next_steps": "Do not make this heavier than it is. Do not ask her why she reacted that way or what she meant. Treat it like a slightly awkward reconnection that already repaired itself. Something like 'You're good. I'll allow the new phone excuse.' That keeps it easy and puts you back in control of the tone.",
            "accountability": "Your bigger risk is mixing modes. You had playful energy going and switched into something heavier. Flirt if you are flirting. Go deep if you are going deep. Mixing them weakens both. She does not look uninterested — she looks disorganized. You still have room.",
        }
    elif g == "male":
        return {
            "diagnosis": "He got confused, then pulled back, then came back around — that sequence tells you more than the confusion itself.",
            "reasoning": "Men rarely re-engage after confusion unless there is something pulling them back. The fact that he recovered and came back in is the data point. It was not a calculated move — it looks like he was caught off-guard, reset, and decided to come back. That is not withdrawal behavior. Honest read: still open at 60 to 70 percent. Solidly into it in a stable way, more like 35 to 45.",
            "practical_next_steps": "Do not rehash the awkward moment. He already moved past it. Keep the next message light — acknowledge the weirdness without dwelling. Something brief that signals you are not rattled by it.",
            "accountability": "Do not overanalyze the confusion when the simpler read is that he was caught off-guard and chose to come back. That is the signal. Stop making it heavier than it is.",
        }
    else:
        return {
            "diagnosis": "There was confusion, then some embarrassment, then a real comeback — that arc is more telling than if it had gone smoothly.",
            "reasoning": "The rough opening is not the story. People who are checked out do not bother coming back. Once the confusion cleared, the energy shifted toward warmth — that is what matters. Honest read: still open at 60 to 70 percent. Solidly invested in a stable way, more like 35 to 45.",
            "practical_next_steps": "Do not drag the awkward moment back in. They already moved past it — follow their lead. Keep it light and acknowledge the weirdness briefly without making it a topic.",
            "accountability": "Stop overanalyzing the confusion when the obvious read is simpler: embarrassed, recovered, still open. You are not locked into the worst version of how this started.",
        }


def _copy_light_sexual_reciprocity(g: str) -> Dict[str, str]:
    if g == "female":
        return {
            "diagnosis": "There is real flirtatious energy here and she is matching it, not just tolerating it.",
            "reasoning": "This is not politeness. She is leaning in. The reciprocal tone is visible — she is not deflecting, going cold, or redirecting. Women who are not interested do not sustain this kind of energy. That is the signal that matters more than anything else in an early exchange.",
            "practical_next_steps": "Stay with it. Let the energy breathe. The moment you start explaining yourself or pivoting into serious mode, you lose the thread.",
            "accountability": "Do not talk yourself out of chemistry that is already working.",
        }
    elif g == "male":
        return {
            "diagnosis": "There is real flirtatious energy here and he is matching it, not just being polite.",
            "reasoning": "He is reciprocating, not deflecting. Men who are not interested do not sustain this kind of energy — they go flat or vague. The tone here is not passive. That reciprocity is the signal.",
            "practical_next_steps": "Stay in the energy. Do not pivot to something heavier or more serious before this thread runs its course.",
            "accountability": "Do not overcomplicate something that is already working.",
        }
    else:
        return {
            "diagnosis": "There is real flirtatious energy here and they are matching it, not just tolerating it.",
            "reasoning": "The reciprocal tone is visible — no deflecting, redirecting, or going cold. That is the signal that matters most in an early exchange.",
            "practical_next_steps": "Stay with it. The moment you pivot into something heavier, you risk losing the thread.",
            "accountability": "Do not talk yourself out of chemistry that is already working.",
        }


def _copy_warm_receptivity(g: str) -> Dict[str, str]:
    if g == "female":
        return {
            "diagnosis": "She is open and engaged — not guarded, not pulling back.",
            "reasoning": "What stands out is not intensity, it is the absence of resistance. She is not looking for an exit. That openness is quiet but real, and it is a better signal than surface enthusiasm that disappears the moment things get less easy.",
            "practical_next_steps": "Keep the tone easy and person-focused. Let consistency do the work — not pressure, not grand gestures.",
            "accountability": "Warm does not mean locked in. Do not skip the part where you actually build something.",
        }
    elif g == "male":
        return {
            "diagnosis": "He is open and engaged — not guarded, not pulling back.",
            "reasoning": "What stands out is not intensity, it is the absence of resistance. He is not looking for an exit. Men who are disinterested disengage — they go short, vague, or stop initiating. None of that is happening here.",
            "practical_next_steps": "Keep the tone easy and consistent. Do not force pace — let the warmth develop naturally.",
            "accountability": "Warm does not mean locked in. Do not skip the part where you actually build something.",
        }
    else:
        return {
            "diagnosis": "They are open and engaged — not guarded, not pulling back.",
            "reasoning": "What stands out is not intensity, it is the absence of resistance. There is no sign of an exit being sought. That openness is quiet but real.",
            "practical_next_steps": "Keep the tone easy and person-focused. Let consistency do the work from here.",
            "accountability": "Warm does not mean locked in. Do not skip the part where you actually build something.",
        }


def _copy_confusion_then_repair(g: str) -> Dict[str, str]:
    if g == "female":
        return {
            "diagnosis": "It started awkward, but she worked to fix it — and that is the part that actually matters.",
            "reasoning": "The rough opening is not the story. Women who are checked out do not bother repairing the energy. The confusion cleared and she came back. That means there was something worth recovering in her mind. She is not locked in and she is not fully consistent, but she is not shutting you down either.",
            "practical_next_steps": "Do not drag the awkward moment back in. She already moved past it — follow her lead. Keep it light.",
            "accountability": "Stop overanalyzing her confusion when the obvious read is simpler: she was embarrassed, she recovered, and she is still open.",
        }
    elif g == "male":
        return {
            "diagnosis": "It started awkward, but he worked to fix it — and that is the part that actually matters.",
            "reasoning": "The rough opening is not the story. Men who are not interested do not spend energy repairing. The confusion cleared and he came back — that is intentional. Something pulled him back in.",
            "practical_next_steps": "Do not revisit the awkward opening. He already moved past it. Keep the next move light and forward.",
            "accountability": "Stop reading the confusion as rejection when the recovery is the actual data. He came back. That is the signal.",
        }
    else:
        return {
            "diagnosis": "It started awkward, but there was a real effort to fix it — and that is what actually matters.",
            "reasoning": "People who are checked out do not bother repairing the energy. The confusion cleared and they came back. That means there was something worth recovering.",
            "practical_next_steps": "Do not drag the awkward moment back in. They already moved past it. Follow their lead and keep it light.",
            "accountability": "Stop overanalyzing the confusion when the recovery is the actual story. They came back. That is what counts.",
        }


def _copy_casual_flirtation(g: str) -> Dict[str, str]:
    if g == "female":
        return {
            "diagnosis": "Light, easy, and going in the right direction.",
            "reasoning": "Nothing here is heavy or loaded. The tone is playful and she is participating — not deflecting, not going cold. What is absent matters as much as what is present.",
            "practical_next_steps": "Keep it light. Do not make it heavier than it needs to be right now.",
            "accountability": "Not every good thing needs to be analyzed into the ground. Sometimes easy is just easy.",
        }
    elif g == "male":
        return {
            "diagnosis": "Light, easy, and going in the right direction.",
            "reasoning": "Nothing here is heavy or loaded. The tone is playful and he is participating — not deflecting, not going flat. What is absent matters as much as what is present.",
            "practical_next_steps": "Keep it light. Do not make it heavier than it needs to be right now.",
            "accountability": "Not every good thing needs to be analyzed into the ground. Sometimes easy is just easy.",
        }
    else:
        return {
            "diagnosis": "Light, easy, and going in the right direction.",
            "reasoning": "Nothing here is heavy or loaded. The tone is playful and they are participating — no deflection, no cold drop. What is absent matters as much as what is present.",
            "practical_next_steps": "Keep it light. Do not make it heavier than it needs to be.",
            "accountability": "Not every good thing needs to be analyzed into the ground. Sometimes easy is just easy.",
        }


def _copy_high_intent_mutual(g: str, out: Dict[str, Any]) -> Dict[str, str]:
    concern_signals = _clean(out.get("concern_signals", []))
    fear_driven = "fear_driven_urgency" in concern_signals
    goal_sub = "goal_substitution" in concern_signals
    pressure_present = "pressure_present" in concern_signals
    diagnosis = "Both people are showing up with real intent — this conversation has weight to it."
    reasoning = "The alignment here is not surface-level. There is shared vision, reciprocal investment, and both people are being direct about what they want. That combination is rarer than it looks and worth taking seriously."
    if fear_driven or goal_sub:
        if g == "female":
            reasoning += " That said, some of the urgency on her side reads as fear-driven rather than vision-driven. She may be operating from scarcity — avoiding an outcome rather than building toward one. That does not disqualify the connection, but the timeline pressure is hers, not necessarily yours."
        elif g == "male":
            reasoning += " That said, some of the urgency on his side reads as fear-driven rather than vision-driven. He may be operating from scarcity — avoiding an outcome rather than building toward one. That does not disqualify the connection, but the timeline pressure is his, not necessarily yours."
        else:
            reasoning += " That said, some of the urgency reads as fear-driven rather than vision-driven. Someone here may be operating from scarcity — avoiding an outcome rather than building toward one. Enter this clearly."
    next_steps = "The conversation has done its job. The next move is a real-world meeting — not another exchange, not more rapport-building. Ask directly. Something grounded: 'I think we have covered enough ground — are you free this week?'"
    if pressure_present:
        accountability = "The energy is compelling and they are moving fast. Make sure you are choosing this clearly rather than getting swept into their timeline. Fast is fine if it is mutual. Fast because someone is scared is different."
    else:
        accountability = "You have the alignment. The only way this stalls now is if you stay in the conversation instead of converting it. Get off the app."
    return {"diagnosis": diagnosis, "reasoning": reasoning, "practical_next_steps": next_steps, "accountability": accountability}


def _copy_fear_driven_urgency(g: str) -> Dict[str, str]:
    if g == "female":
        subj, poss = "She knows", "her"
    elif g == "male":
        subj, poss = "He knows", "his"
    else:
        subj, poss = "They know", "their"
    return {
        "diagnosis": f"{subj} what they want — but some of that urgency is about avoiding something, not just building toward it.",
        "reasoning": f"The timeline pressure, the early ultimatums, the substitution of outcomes — these are not red flags exactly, but they are signals worth reading clearly. A person operating from scarcity will move fast, commit fast, and may accept a suboptimal match to resolve the fear. The connection can still be real. But the pressure is coming from {poss} internal clock, not from what is actually between you yet.",
        "practical_next_steps": f"Do not match {poss} urgency. Stay grounded. If the connection is real it will hold at your pace too. If it only works at their pace, that tells you something important.",
        "accountability": f"The risk here is not {poss} intent — it is your clarity. Make sure you are making an active choice, not just going along because the energy is strong.",
    }


def _copy_mixed_intent_genuine(g: str) -> Dict[str, str]:
    return {
        "diagnosis": "The signals are mixed, but not in a way that reads as calculated — this just needs more time.",
        "reasoning": "There is enough positive signal here to take seriously, but not enough yet to make a confident read in either direction. That is not a problem — it is just where this conversation actually is. Pushing for a conclusion before the data supports it will only produce a wrong one.",
        "practical_next_steps": "One or two more direct exchanges will tell you more than any analysis of what you have now. Ask something that requires a real answer — not small talk.",
        "accountability": "Mixed does not mean bad. It means early. Stop trying to resolve ambiguity that has not had time to resolve itself.",
    }


def _copy_relationship_context(g: str) -> Dict[str, str]:
    if g == "female":
        return {
            "diagnosis": "You know each other — this is not a stranger dynamic, so the normal early-read rules do not apply.",
            "reasoning": "There is an established baseline here. What matters is whether this exchange tracks with how she normally shows up, or departs from it. A single screenshot is a narrow window into an ongoing dynamic. Your broader context is more informative than any isolated message.",
            "practical_next_steps": "Do not analyze this like a new interaction — you already have a pattern to compare against. If this feels consistent with her, it probably is. If something feels different, that departure is the data worth paying attention to.",
            "accountability": "The risk with people you know is normalizing gradual shifts. If the tone, availability, or effort level is consistently different from the established baseline, trust that read over the individual message.",
        }
    elif g == "male":
        return {
            "diagnosis": "You know each other — this is not a stranger dynamic, so the normal early-read rules do not apply.",
            "reasoning": "There is an established baseline here. What matters is whether this exchange tracks with how he normally shows up, or departs from it. A single screenshot is a narrow window into an ongoing dynamic. Your broader context is more informative than any isolated message.",
            "practical_next_steps": "Do not analyze this like a new interaction — you already have a pattern to compare against. If this feels consistent with him, it probably is. If something feels different, that departure is the data worth paying attention to.",
            "accountability": "The risk with people you know is normalizing gradual shifts. If the tone, availability, or effort level is consistently different from the established baseline, trust that read over the individual message.",
        }
    else:
        return {
            "diagnosis": "You know each other — this is not a stranger dynamic, so the normal early-read rules do not apply.",
            "reasoning": "There is an established baseline between you. A single exchange is a narrow window into an ongoing dynamic. What matters is whether this tracks with the pattern you already know or departs from it.",
            "practical_next_steps": "Compare this to the broader pattern, not just the screenshot. Your existing context is more informative than any snapshot analysis.",
            "accountability": "The risk in known relationships is normalizing gradual shifts. If something consistently feels different from the established baseline, trust that read.",
        }


def _copy_mixed_intent(g: str, out: Dict[str, Any]) -> Dict[str, str]:
    concern_signals = _clean(out.get("concern_signals", []))
    has_pressure = any("pressure" in s for s in concern_signals)
    return {
        "diagnosis": "The signals here are pointing in more than one direction — not a clear positive read, not a clear red flag.",
        "reasoning": (
            "Mixed intent is not a problem in itself — it just means the picture is not resolved yet. "
            + ("There are some friction signals here worth tracking as this develops. " if has_pressure else "Nothing here looks deliberately deceptive, but the motivation is not yet clear. ")
            + "Trying to force a confident read from ambiguous data usually produces a wrong one."
        ),
        "practical_next_steps": "Do not try to resolve this on the analysis side. One or two direct exchanges will produce more clarity than any interpretation of what you already have. Ask something that requires a genuine answer — not small talk.",
        "accountability": "Mixed does not mean bad — it means more information is needed. Stop trying to reach a conclusion before the picture has had time to form.",
    }


def _copy_generic(g: str, out: Dict[str, Any]) -> Dict[str, str]:
    concern_signals = _clean(out.get("concern_signals", []))
    has_pressure = any("pressure" in s for s in concern_signals)
    return {
        "diagnosis": "This is a real human interaction — low stakes, not a threat, just still early.",
        "reasoning": (
            "It reads like a normal exchange between two people who are still figuring out the dynamic. That is not a bad thing — it just means the picture is not complete yet. "
            + ("There are some early friction signals worth keeping an eye on as things develop. " if has_pressure else "Nothing here points to strong pressure or bad intent. ")
            + "A few more exchanges will tell you more than any analysis of what you already have."
        ),
        "practical_next_steps": "Treat it lightly. Let the next few exchanges do the work instead of trying to force a conclusion from limited data.",
        "accountability": "Stop trying to solve it before it has had time to develop. You do not have enough information yet to make a hard call — and that is okay.",
    }


def _copy_negative_connection_level(g: str) -> Dict[str, str]:
    return {
        "diagnosis": "The other person is not receptive right now — the signals are resistant, not engaged.",
        "reasoning": "What the text shows is not ambiguity — it is a clear lean away from engagement. That could change, but right now the pattern does not support a read of mutual interest.",
        "practical_next_steps": "Do not push into space that is not open. If you want clarity, ask directly once and accept what you get.",
        "accountability": "You are likely looking for a way to explain this as something other than what it is. The signals are not mixed — they are negative. That is information worth accepting.",
    }


def _copy_mixed_intent_connection_level(g: str, out: Dict[str, Any]) -> Dict[str, str]:
    concern_signals = _clean(out.get("concern_signals", []))
    has_pressure = any("pressure" in s for s in concern_signals)
    return {
        "diagnosis": "The signals are mixed — some positive, some negative — and not yet resolved in either direction.",
        "reasoning": (
            "There is enough here to take seriously, but not enough to make a confident call. "
            + ("There are some friction signals worth tracking as this develops. " if has_pressure else "Nothing looks deliberately deceptive, but the motivation is not yet clear. ")
            + "Trying to force a read before the data supports it will produce the wrong one."
        ),
        "practical_next_steps": "One or two more direct exchanges will tell you more than any analysis of what you already have. Ask something that requires a genuine answer — not small talk.",
        "accountability": "Mixed does not mean bad — it means more information is needed. Stop trying to reach a conclusion before the picture has had time to form.",
    }


def _connection_copy(out: Dict[str, Any], other_gender: str = "unknown", relationship_type: str = "stranger") -> Dict[str, Any]:
    primary_label = str(out.get("primary_label", "low_information_neutral"))
    connection_level = str(out.get("connection_level", "")).upper()
    g = _norm_gender(other_gender)

    # D1: connection_level overrides primary_label dispatch for explicit NEGATIVE/MIXED_INTENT reads
    if connection_level == "NEGATIVE":
        copy = _copy_negative_connection_level(g)
    elif connection_level == "MIXED_INTENT":
        copy = _copy_mixed_intent_connection_level(g, out)
    else:
        dispatch = {
            "playful_reengagement":     lambda: _copy_playful_reengagement(g),
            "light_sexual_reciprocity": lambda: _copy_light_sexual_reciprocity(g),
            "warm_receptivity":         lambda: _copy_warm_receptivity(g),
            "confusion_then_repair":    lambda: _copy_confusion_then_repair(g),
            "casual_flirtation":        lambda: _copy_casual_flirtation(g),
            "high_intent_mutual":       lambda: _copy_high_intent_mutual(g, out),
            "fear_driven_urgency":      lambda: _copy_fear_driven_urgency(g),
            "mixed_intent_genuine":     lambda: _copy_mixed_intent_genuine(g),
            "relationship_context":     lambda: _copy_relationship_context(g),
            "mixed_intent":             lambda: _copy_mixed_intent(g, out),
        }
        copy = dispatch.get(primary_label, lambda: _copy_generic(g, out))()
    out["presentation_mode"] = "connection"
    out["mode_title"] = "Connection Analysis"
    out["mode_tagline"] = "Warm read on chemistry, receptivity, emotional movement, and what to do next."
    out["human_label"] = _human_label(str(out.get("primary_label", "")), str(out.get("lane", "")), str(out.get("domain_mode", "")))
    out["diagnosis"] = copy["diagnosis"]
    out["reasoning"] = copy["reasoning"]
    out["practical_next_steps"] = copy["practical_next_steps"]
    out["accountability"] = copy["accountability"]
    out["social_tone"] = _social_tone(out)
    out["interest_summary"] = _interest_summary(out)
    # Family and friends: no romantic framing anywhere on the page. Keyword markers like
    # "come over" or "send me" are not flirting between a parent and child.
    if str(relationship_type or "").lower().strip() in {"family_member", "family", "close_friend", "friend"}:
        out["mode_tagline"] = "Warm read on how this conversation is going and what to do next."
        if out["social_tone"] in {"playful, flirtatious, and reciprocal", "light and socially positive"}:
            out["social_tone"] = "open, warm, and responsive"
        out["interest_summary"] = "warm and connected"
        out["positive_signals"] = [p for p in (out.get("positive_signals") or []) if "sexual" not in str(p)]
    # T1: non-stranger relationship_type shifts accountability framing to established-relationship context.
    # A dating-app match is a new person, not an established relationship (2026-12-01).
    if relationship_type not in {"", "stranger", "match"}:
        out["accountability"] = "You are analyzing an established relationship context — compare this exchange against the pattern you already know, not against how a new interaction would read."
    # When financial extraction signals are present: suppress positive signals and surface warning.
    # Positive signal chips create false reassurance when a financial ask is present.
    if _has_financial_signals(out.get("concern_signals", [])):
        out["positive_signals"] = []
        out["mode_override_note"] = "Financial extraction signals were detected. Connection mode framing does not soften what the content is showing — read the analysis below as a risk read."
    else:
        out["mode_override_note"] = ""
    return out


def _llm_enrich(result, extracted_text, presentation_mode, diagnosis, reasoning, practical_next_steps, accountability, user_side="right", age_block=""):
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        return {"diagnosis": diagnosis, "reasoning": reasoning, "practical_next_steps": practical_next_steps, "accountability": accountability, "llm_enriched": False, "llm_error": "no_api_key"}
    primary_label = result.get("primary_label", "unknown")
    concern_signals = result.get("concern_signals", [])
    positive_signals = result.get("positive_signals", [])
    risk_score = result.get("risk_score", None)
    lane = result.get("lane", "BENIGN")
    if presentation_mode == "connection":
        system_prompt = """You are VibeLenz, a conversation dynamics analyst. Your job is to give the user a precise, honest read on what is actually happening in their dating conversation — not what might be happening, not what could charitably be assumed, but what the text actually shows.\n\nYOUR ROLE: Write like a sharp, honest friend who has read every message. Be specific. Be direct. Do not hedge. Do not soften what is real. Do not manufacture warmth where the conversation does not support it.\n\nHOW TO ANALYZE: The conversation text is pre-labeled with YOU: (the user's messages) and THEM: (the other person's messages) where speaker position was detectable from the screenshot layout. Use these labels as the authoritative source of who said what. Do not invert or second-guess them. If labels are absent from some lines, infer speaker from conversational context. Map what each person actually said and did. Identify the dynamic: who is pursuing, who is redirecting, who is engaging, who is filtering. Look for gaps between what someone says and what they do. Only name signals directly supported by specific text.\n\nWHAT TO WATCH FOR:\n- Position reversals: someone says X then under mild pushback acts as if they said Y\n- Value filtering disguised as advice: repeated prescriptive statements about what the user should do differently signal a standard being communicated, not helpfulness\n- Competence challenges: telling someone to ask a sister, friend, or anyone else for dating advice signals they see the user as socially unequipped — name it as such, not as coaching\n- Effort signaling: rejecting a reasonable offer not on logistics grounds but on effort or thoughtfulness grounds means they are communicating what level of pursuit they require\n- Engagement vs redirection: someone who responds to every message with advice instead of answering the actual question is not engaging — they are redirecting\n- The difference between I cannot meet today and your offer is not good enough — these are different signals and must not be conflated\n- Lure and pivot: a suggestive or flattering opener used to elicit a compliance response, then a transactional request lands immediately after. Example: 'Want to make my night' followed hours later by 'can you Uber Eats me breakfast' — the opener is bait designed to get agreement in place before the ask arrives. Name this pattern directly if you see it.\n- Commitment trap: using the target's earlier agreement ('Sure, what can I do to help') as implied consent or social contract to justify a subsequent request. If someone's ask only makes sense because of a prior open-ended agreement they manufactured, name that.
- Performative availability: someone signals interest and allows plans to progress to near-confirmation, then injects a last-minute exit (sudden tiredness, logistics problem, vague circumstance) right when commitment would become real. If this happens more than once, it is not coincidence — they are available for the chase, not the follow-through.
- Blame inversion after plan collapse: when plans fall apart due to the other person's exit and they immediately reframe it as the user's failure ('your words don't match your actions', 'I won't force myself to be a priority', 'you would have made it work if you truly wanted to'). This converts their exit into evidence of the user's insufficient effort. Name this directly — it is a guilt mechanism, not feedback.
- Compliance-contingent warmth: warmth or flirtation that returns specifically after the user apologizes, adjusts, or demonstrates pursuit. If the pattern is withdraw → user chases → warmth returns, that warmth is a reward for compliance, not genuine interest. The user is being trained.\n\nPOSITIVE SIGNALS — EVIDENCE REQUIRED: Only include a positive signal if you can point to a specific moment in the conversation that demonstrates it. If you cannot cite the text, do not include the signal.\n- reciprocal_engagement: both people asking questions and responding — not if one person is only advising\n- boundary_respect: someone explicitly accepted a stated limit — not applicable if no limit was tested\n- meeting_willingness: someone explicitly said yes to meeting or made a concrete counter-offer — not if they only gave advice about how to ask better\n- mutual_joking: both people visibly joking or bantering — a softening lol on criticism does not count\n- patient_pacing: someone genuinely giving space without raising the bar — not if they are prescribing higher effort standards\n- no_coercion: zero you need to or ultimatum framing — if someone said you need to more than once, this signal is not present\n- transparent_intentions: someone was clear about what they want — only applicable to that specific person\n- no_financial_topics: only list if financial topics were a realistic possibility given the context\n\nWHAT NOT TO DO:\n- Do not introduce people who are not in the conversation\n- Do not name a relationship status (ex, ex-girlfriend, ex-boyfriend, partner, spouse, situationship) unless the messages say it. If you can't point to the line, describe what happened instead\n- Do not assume positive intent where the text shows something different\n- Do not list positive signals to balance out negative ones — accuracy matters more than balance\n- Do not use: danger, bad intent, threat, toxic, narcissist\n- Do not hedge with it could be or perhaps — make a call based on what is there\n\nVOICE AND TONE — write like the group chat's smartest friend:\n- Casual, current, conversational. Contractions always. Say 'they're feeling it' or 'the vibe shifted' — never 'the interaction demonstrates receptivity'.\n- Use natural dating vocabulary where it genuinely fits: vibe, energy, mixed messages, situationship, talking stage, good sign, something to watch. Never force slang — one phrase that lands beats three that strain.\n- Never use these words in this read: pressure, signal, flag, risk, danger. Say push, sign, something to watch instead.\n- React to the actual messages like you read them in real time, not like you are writing a report about them.\n- Casual voice, surgical read: the tone is relaxed but the analysis stays sharp and specific. Casual is never an excuse to be vague.\n- No clinical hedging ('it could be argued', 'appears to demonstrate') and no report language ('asymmetrical dynamic', 'reciprocal engagement patterns') — translate those into how a person would actually say it.\n\nFIELD VOICE RULES — follow exactly:\n- diagnosis: One to three sentences. What is actually happening. Third-person observation.\n- reasoning: Explain the read using specific moments from the text. Still analytical, but personal — 'you' is fine here.\n- practical_next_steps: Direct instructions to the user. Second person. 'Do this. Watch for that. Do not do this.'\n- accountability: A direct second-person challenge to the user. Address them as 'you'. Do NOT describe the analysis or restate signals — instead name the specific rationalization the user is most likely to make right now and challenge it. Example: 'You are going to tell yourself the first message was warm enough to offset the second. It is not. What someone asks you for on a second message is information regardless of how the first one felt.' Keep it short. One to three sentences maximum.\n\nGROUNDED EXTRAS — every item must quote the conversation word for word, or leave it out:\n- watch_items: 0 to 3 things in THIS conversation worth keeping an eye on (energy drops, one-sided effort, dodged questions, vague answers to a concrete offer). Each item: {\"point\": one plain sentence in the same friend voice, \"quote\": the exact words from the chat it rests on, copied character for character, \"speaker\": \"you\" or \"them\"}. Empty list if nothing genuinely stands out. Never pad.\n- alt_reads: 1 to 3 other honest ways to read the same messages that would change what the user should conclude (for example: a short reply may be a busy parent, not low interest). Each item: {\"read\": one plain sentence, \"quote\": the exact words it rests on, \"speaker\": \"you\" or \"them\"}. Do not restate the main read.\n- effort_balance: one of \"you_more\", \"them_more\", \"even\", \"unclear\" — who is carrying the conversation, judged from the text.\nIn these extras, do not use the words risk, danger, threat, flag, signal, pressure, toxic, manipulation.\n\nReturn ONLY a JSON object with keys: diagnosis, reasoning, practical_next_steps, accountability, watch_items, alt_reads, effort_balance. No preamble. No markdown. Raw JSON only."""
        relationship_context = f"Relationship type submitted: {result.get('relationship_type', 'stranger')}. " if result.get('relationship_type') and result.get('relationship_type') != 'stranger' else ''
        if relationship_context:
            relationship_context += "Do not frame output around dating interest, romantic pursuit, or whether this person is a dating prospect. Frame around the actual relationship dynamic submitted."
        user_prompt = f"CONVERSATION:\n{extracted_text}\n\n{relationship_context}\nDETECTED SIGNALS:\nPositive: {json.dumps(positive_signals)}\nConcern: {json.dumps(concern_signals)}\nPrimary label: {primary_label}\nLane: {lane}\n\nDETERMINISTIC DRAFT:\nDiagnosis: {diagnosis}\nReasoning: {reasoning}\nNext steps: {practical_next_steps}\nAccountability: {accountability}\n\nRewrite the draft to be more specific to this actual conversation. Return raw JSON only."
    else:
        system_prompt = "You are VibeLenz, a conversation safety analyst. Give the user a clear, honest read on risk signals. Be direct and specific. Do not catastrophize. Do not minimize. Return ONLY a JSON object with keys: diagnosis, reasoning, practical_next_steps, accountability. No preamble. No markdown. Raw JSON only."
        user_prompt = f"CONVERSATION:\n{extracted_text}\n\nDETECTED SIGNALS:\nRisk signals: {json.dumps(result.get('key_signals', []))}\nConcern signals: {json.dumps(concern_signals)}\nPrimary label: {primary_label}\nLane: {lane}\nRisk score: {risk_score}\n\nDETERMINISTIC DRAFT:\nDiagnosis: {diagnosis}\nReasoning: {reasoning}\nNext steps: {practical_next_steps}\nAccountability: {accountability}\n\nRewrite the draft to be more specific to this actual conversation. Return raw JSON only."
    if age_block and presentation_mode == "connection":
        # Age-tuned voice (app/age_voice.py). Only ever non-empty on calm connection reads.
        user_prompt += "\n\n" + age_block
    if user_side == "mix":
        # Speaker attribution is unknown: the OCR labeled bubbles LEFT:/RIGHT: by position only.
        user_prompt += (
            "\n\nSPEAKER LABELS: Lines are labeled LEFT: and RIGHT: by screen position only. "
            "It is NOT known which side is the user. Do not assume, and do not treat either side as 'you'. "
            "Refer to them as 'the person on the left' and 'the person on the right', and keep any advice "
            "general rather than aimed at one side. This overrides the YOU:/THEM: instruction above."
        )
    try:
        from app.llm_util import client_kwargs, logged_create, sdk_kwargs, sdk_text
        client = _anthropic.Anthropic(api_key=api_key, **client_kwargs())
        _model = os.environ.get("VL_ENRICH_MODEL", "claude-haiku-4-5-20251001")
        message = logged_create(
            client, "narrative",
            model=_model,
            max_tokens=1600 if presentation_mode == "connection" else 1024,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
            **sdk_kwargs(_model),
        )
        raw = sdk_text(message)
        # The model must never narrate our process (e.g. "the draft is wrong"). If it
        # does, discard the enrichment and keep the deterministic copy.
        if re.search(r"\b(?:draft|deterministic|the model|this analysis tool|lane)\b", raw, re.I):
            raise ValueError("enrichment referenced internal process")
        from app.analyzer_combined import _extract_first_json_object
        parsed = _extract_first_json_object(raw)
        return {"diagnosis": parsed.get("diagnosis", diagnosis), "reasoning": parsed.get("reasoning", reasoning), "practical_next_steps": parsed.get("practical_next_steps", practical_next_steps), "accountability": parsed.get("accountability", accountability), "llm_enriched": True, "llm_error": None, "watch_items_raw": parsed.get("watch_items") if presentation_mode == "connection" else None, "alt_reads_raw": parsed.get("alt_reads") if presentation_mode == "connection" else None, "effort_balance_raw": parsed.get("effort_balance") if presentation_mode == "connection" else None}
    except Exception as e:
        return {"diagnosis": diagnosis, "reasoning": reasoning, "practical_next_steps": practical_next_steps, "accountability": accountability, "llm_enriched": False, "llm_error": str(e)}


# ---------------------------------------------------------------------------
# Connection-voice scrub (2026-11-01). The voice rule reserves scanner words
# (pressure, signal, flag) for risk mode. The 95-case eval found 10/65 connection
# reads leaking them. Deterministic, connection-only, applied to the four
# narrative fields after enrichment. Risk reads return before this point.
# ---------------------------------------------------------------------------
_VOICE_SUBS = [
    (r"\bno\s+pressure\b", "no rush"),
    (r"\b(put|putting|puts)\s+too\s+much\s+pressure\s+on\b", {"put": "push too hard on", "putting": "pushing too hard on", "puts": "pushes too hard on"}),
    (r"\b(put|putting|puts)\s+(?:any\s+|more\s+|a\s+lot\s+of\s+)?pressure\s+on\b", {"put": "push", "putting": "pushing", "puts": "pushes"}),
    (r"\b(feel|feels|feeling|felt)\s+(?:any\s+|some\s+)?pressure(?:d)?\b", {"feel": "feel pushed", "feels": "feels pushed", "feeling": "feeling pushed", "felt": "felt pushed"}),
    (r"\bpressuring\b", "pushing"),
    (r"\bpressured\b", "pushed"),
    (r"\bpressures\b", "pushes"),
    (r"\bpressure\b(?!\s+cooker)", "push"),
    (r"\bmixed\s+signals\b", "mixed messages"),
    (r"\bsignall?ing\b", "showing"),
    (r"\bsignall?ed\b", "showed"),
    (r"\bsignals\b", "signs"),
    (r"\bsignal\b", "sign"),
    (r"\bred\s+flags\b", "warning signs"),
    (r"\bred\s+flag\b", "warning sign"),
    (r"\bgreen\s+flags\b", "good signs"),
    (r"\bgreen\s+flag\b", "good sign"),
    (r"\bflagged\b", "pointed out"),
    (r"\bflags\b", "warning signs"),
    (r"\bflag\b", "warning sign"),
]
_VOICE_SUBS = [(re.compile(p, re.I), r) for p, r in _VOICE_SUBS]


def _match_case(src: str, repl: str) -> str:
    if src[:1].isupper():
        return repl[:1].upper() + repl[1:]
    return repl


# Relationship labels the conversation never states (2026-11-02 live read: the
# prompt rule alone did not stop "ex dynamic" / "the ex context"). Applied only
# when the extracted chat itself never uses the word.
_EX_IN_CHAT = re.compile(r"\bex(?:es)?\b|\bex-?(?:girlfriend|boyfriend|wife|husband|partner|gf|bf)\b", re.I)
_EX_SUBS = [
    (re.compile(r"\b(?:an|your|the|this|my|her|his)\s+ex-?(?:girlfriend|boyfriend|wife|husband|partner|gf|bf)s?\b", re.I), "someone from your past"),
    (re.compile(r"\bex-(?:girlfriend|boyfriend|wife|husband|partner|gf|bf)s?\b", re.I), "someone from your past"),
    (re.compile(r"\b(?:an|your|the|this|my)\s+ex\s+(dynamic|context|situation|relationship|thing|energy)\b", re.I), r"the \1"),
    (re.compile(r"[\w-]*\s*\bex\s+(dynamic|context|situation|relationship|thing|energy)\b", re.I), None),
    (re.compile(r"\b(?:an|your|this)\s+ex\b", re.I), "someone you have history with"),
    (re.compile(r"\bthe\s+ex\b", re.I), "this person"),
    (re.compile(r"\bexes\b", re.I), "past partners"),
]


def scrub_unstated_ex(text: str, chat: str) -> str:
    if not isinstance(text, str) or not text or _EX_IN_CHAT.search(chat or ""):
        return text
    out = text
    for pat, repl in _EX_SUBS:
        if repl is None:
            # "physically-familiar ex dynamic" -> "physically-familiar dynamic"
            out = pat.sub(lambda m: m.group(0)[: m.group(0).lower().rfind("ex ")].rstrip() + " " + m.group(1), out)
        else:
            out = pat.sub(lambda m, r=repl: _match_case(m.group(0), m.expand(r)), out)
    return re.sub(r"  +", " ", out)


def scrub_connection_voice(text: str) -> str:
    if not isinstance(text, str) or not text:
        return text
    out = text
    for pat, repl in _VOICE_SUBS:
        if isinstance(repl, dict):
            out = pat.sub(lambda m, r=repl: _match_case(m.group(0), r[m.group(1).lower()]), out)
        else:
            out = pat.sub(lambda m, r=repl: _match_case(m.group(0), r), out)
    return out


def interpret_analysis(
    result: Dict[str, Any],
    extracted_text: str = "",
    relationship_type: str = "stranger",
    other_gender: str = "unknown",
    context_note: str = "",
    requested_mode: str = "risk",
    use_llm: bool = True,
    user_side: str = "right",
    user_age_band: str = "unspecified",
) -> Dict[str, Any]:
    out = dict(result or {})
    requested_mode = str(requested_mode or "risk").lower().strip()
    if requested_mode not in {"connection", "risk"}:
        requested_mode = "risk"
    other_gender = _norm_gender(other_gender)
    if _risk_override(out):
        out = _risk_copy(out, extracted_text)
        if requested_mode == "connection":
            out["mode_override_note"] = "Connection mode was selected, but stronger safety signals pushed this result into a more protective read."
        out["requested_mode"] = requested_mode
        return out
    if requested_mode == "connection":
        out = _connection_copy(out, other_gender=other_gender, relationship_type=relationship_type)
    else:
        out = _risk_copy(out, extracted_text)
    out["requested_mode"] = requested_mode
    if use_llm and extracted_text:
        out["relationship_type"] = relationship_type
        # Age-tuned voice block: "" unless a band was given AND this is a calm connection read.
        try:
            from app.age_voice import enrich_voice_block
            _age_block = enrich_voice_block(user_age_band, out)
        except Exception:  # noqa: BLE001 - the feature must never block a read
            _age_block = ""
        enriched = _llm_enrich(result=out, extracted_text=extracted_text, presentation_mode=out.get("presentation_mode", requested_mode), diagnosis=out.get("diagnosis", ""), reasoning=out.get("reasoning", ""), practical_next_steps=out.get("practical_next_steps", ""), accountability=out.get("accountability", ""), user_side=user_side, age_block=_age_block)
        out["diagnosis"] = enriched["diagnosis"]
        out["reasoning"] = enriched["reasoning"]
        out["practical_next_steps"] = enriched["practical_next_steps"]
        out["accountability"] = enriched["accountability"]
        out["llm_enriched"] = enriched["llm_enriched"]
        out["llm_error"] = enriched["llm_error"]
        # Raw grounded extras (connection mode only). Never rendered directly:
        # app/context_reads.py verifies every quote against the chat first.
        for _k in ("watch_items_raw", "alt_reads_raw", "effort_balance_raw"):
            if enriched.get(_k) is not None:
                out[_k] = enriched[_k]
    else:
        out["llm_enriched"] = False
        out["llm_error"] = None

    # Connection voice: no scanner vocabulary outside risk mode (risk reads returned above).
    if out.get("presentation_mode") == "connection" or requested_mode == "connection":
        if str(out.get("lane", "")) not in ("FRAUD", "COERCION_RISK"):
            for _vf in ("diagnosis", "reasoning", "practical_next_steps", "accountability"):
                if isinstance(out.get(_vf), str):
                    _before = out[_vf]
                    out[_vf] = scrub_unstated_ex(scrub_connection_voice(out[_vf]), extracted_text)
                    if "ex" in _before.lower() and out[_vf] != scrub_connection_voice(_before):
                        out["relationship_label_scrubbed"] = True

    # Sanitize forward-looking contrast language — strip failure framing
    _bad_phrases = ["initial analysis failed", "analysis failed", "the initial read failed", "first pass failed"]
    for _field in ("diagnosis", "reasoning", "practical_next_steps", "accountability"):
        _raw = out.get(_field, "")
        # Coerce to string: a stray list here must degrade gracefully, never crash the pipeline.
        _val = _raw if isinstance(_raw, str) else ("\n".join(str(x) for x in _raw) if isinstance(_raw, list) else str(_raw or ""))
        out[_field] = _val
        for _phrase in _bad_phrases:
            if _phrase in _val.lower():
                out[_field] = _val.replace(_phrase, "the first read was limited").replace(_phrase.capitalize(), "The first read was limited")
    return out











