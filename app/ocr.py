"""
ocr.py - VibeLenz image text extraction.

VISION ONLY. Claude vision (Haiku) reads bubble position, colour and layout natively and
returns YOU/THEM attributed text. There is no second extraction path, by design.

WHY THERE IS NO FALLBACK (pytesseract removed 2026-11-29)
---------------------------------------------------------
It was removed rather than repaired, for three reasons, in increasing order of weight:

1. It had never actually run in production. The tesseract BINARY was never installed -
   nixpacks.toml declared it under aptPkgs, but the service builds with RAILPACK, which
   does not read that file. The pip wrapper imported fine, so TESSERACT_AVAILABLE was
   true in every deployment and its "unavailable" branch was dead code.

2. It was demoted from primary in Sept 2026 on measurement, not taste. On iOS dark-mode
   chat screenshots it produced partial words, garbled word order and symbol-soup at
   45-60% confidence against 95% for vision. Classical OCR is not built for chat bubbles
   at variable x-positions on dark backgrounds.

3. Its own [V3] word-confidence gate could not contain that. The gate raised inside a try
   whose handler retried flat OCR and returned the garbage anyway, and its condition was
   `mean_conf < 40 AND word_count < 8`, so verbose garbage never tripped it at all.
   Downstream, symbol-soup had already been observed clearing MIN_OCR_CHARS=50.

Restoring it would ship a path that produces unreadable text, cannot detect that it is
unreadable, and hands it to the analyser. For a safety product that is strictly worse
than returning no answer: a wrong read is acted on, a missing one is not.

If outage resilience is wanted later, the answer is a second VISION provider or a retry
queue - not a classical-OCR path whose output cannot be trusted or checked.

FAIL-CLOSED. If vision cannot run or raises, extract_text_from_images raises
OcrUnavailable and main.py returns 503. An image that legitimately contains no text is
NOT an error: that returns "" so the MIN_OCR_CHARS guard can give the user the
actionable "clearer image" response instead of blaming the system.
"""

import base64
import logging
import os
from typing import List, Optional

logger = logging.getLogger("vibelenz.ocr")

try:
    import httpx
    HTTPX_AVAILABLE = True
except ImportError:
    HTTPX_AVAILABLE = False
    logger.warning("httpx not available — vision OCR path disabled")

class OcrUnavailable(RuntimeError):
    """Text extraction could not be performed. Never analyse a partial read."""


# Vision API settings
# Model is env-configurable so it can be switched (or rolled back) in Railway without a deploy.
VISION_MODEL = os.environ.get("VL_VISION_MODEL", "claude-haiku-4-5-20251001")
VISION_TIMEOUT_S = 20.0
VISION_MAX_TOKENS = 1024

# Vision extraction prompt — instructs Claude to read bubble layout and attribute speakers.
# Constraints are tight to prevent the model from interpreting or editorializing.
_VISION_SYSTEM_PROMPT = (
    "You are a text extraction tool. Your only job is to read the messages visible in "
    "this chat screenshot and return them as plain labeled text. Do not interpret, "
    "analyze, summarize, or comment on the content."
)

_VISION_USER_PROMPT = (
    "Extract every visible message from this chat screenshot.\n\n"
    "Rules:\n"
    "- Label each message YOU or THEM based on bubble position: "
    "right-aligned or green bubbles = YOU, left-aligned or gray/dark bubbles = THEM.\n"
    "- Output one message per line in the format: YOU: <text> or THEM: <text>\n"
    "- Preserve the exact message text — do not paraphrase, correct, or summarize.\n"
    "- Skip timestamps, phone numbers, contact names, and UI elements.\n"
    "- If a message spans multiple lines, keep it on one output line.\n"
    "- Do not add any explanation, preamble, or commentary.\n\n"
    "Return only the labeled messages, nothing else."
)

# ---------------------------------------------------------------------------
# Which side of the screen is the person submitting? (front-door picker)
#   right (default, and the legacy behaviour): right-aligned/green bubbles = YOU
#   left:  left-aligned bubbles = YOU, right-aligned = THEM (bubble colour ignored)
#   mix:   the submitter is unsure or the chat mixes roles. Bubbles are labeled by
#          position only (LEFT:/RIGHT:); nothing downstream may assume who is "you".
# ---------------------------------------------------------------------------
VALID_USER_SIDES = ("right", "left", "mix")

_VISION_PROMPT_HEAD = "Extract every visible message from this chat screenshot.\n\nRules:\n"
_VISION_PROMPT_TAIL = (
    "- Preserve the exact message text \u2014 do not paraphrase, correct, or summarize.\n"
    "- Skip timestamps, phone numbers, contact names, and UI elements.\n"
    "- If a message spans multiple lines, keep it on one output line.\n"
    "- Do not add any explanation, preamble, or commentary.\n\n"
    "Return only the labeled messages, nothing else."
)
_VISION_RULE_LEFT = (
    "- Label each message YOU or THEM based on bubble position only: "
    "left-aligned bubbles = YOU, right-aligned bubbles = THEM. Ignore bubble color.\n"
    "- Output one message per line in the format: YOU: <text> or THEM: <text>\n"
)
_VISION_RULE_MIX = (
    "- Label each message LEFT or RIGHT based on bubble position only: "
    "left-aligned bubbles = LEFT, right-aligned bubbles = RIGHT. "
    "Do not guess who is who. Ignore bubble color.\n"
    "- Output one message per line in the format: LEFT: <text> or RIGHT: <text>\n"
)


def normalize_user_side(value) -> str:
    """
    Missing or blank -> "right" (unchanged legacy behaviour, so an old cached page keeps
    working). A recognised value is used as-is. Anything else is ambiguous -> "mix"
    (attribution unknown), never a silent guess.
    """
    if value is None:
        return "right"
    v = str(value).strip().lower()
    if v == "":
        return "right"
    return v if v in VALID_USER_SIDES else "mix"


def _vision_user_prompt(user_side: str) -> str:
    if user_side == "left":
        return _VISION_PROMPT_HEAD + _VISION_RULE_LEFT + _VISION_PROMPT_TAIL
    if user_side == "mix":
        return _VISION_PROMPT_HEAD + _VISION_RULE_MIX + _VISION_PROMPT_TAIL
    return _VISION_USER_PROMPT  # right / default: byte-identical to the legacy prompt


def extract_text_from_images(image_bytes_list: List[bytes], user_side: str = "right") -> str:
    """
    Accept list of raw image bytes. Return combined extracted text string.
    user_side: see normalize_user_side. Raises on unrecoverable error (caller must handle).
    """
    user_side = normalize_user_side(user_side)
    if not image_bytes_list:
        return ""

    extracted_parts: List[str] = []

    for idx, image_bytes in enumerate(image_bytes_list):
        try:
            text = _extract_single(image_bytes, idx, user_side)
            if text:
                extracted_parts.append(text.strip())
        except Exception as e:
            logger.error(f"OCR failed on image {idx}: {e}")
            raise RuntimeError(f"OCR failure on image {idx}: {e}") from e

    combined = "\n\n".join(extracted_parts)
    logger.info(f"OCR complete: {len(combined)} chars extracted from {len(image_bytes_list)} image(s)")
    return combined


def _extract_single(image_bytes: bytes, idx: int, user_side: str = "right") -> str:
    """
    Extract text from a single image.

    Tries vision API first (Claude Haiku). Falls back to Tesseract if:
    - ANTHROPIC_API_KEY is not set
    - httpx is unavailable
    - Vision API call fails for any reason
    """
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")

    if not api_key:
        raise OcrUnavailable("ANTHROPIC_API_KEY is not set")
    if not HTTPX_AVAILABLE:
        raise OcrUnavailable("httpx is not installed")

    try:
        text = _extract_via_vision(image_bytes, idx, api_key, user_side)
    except Exception as vision_err:
        # Fail closed. There is no second extraction path - see the module docstring for
        # why the pytesseract fallback was deleted rather than repaired.
        logger.error("Image %d: vision OCR failed (%s: %s)"
                     % (idx, type(vision_err).__name__, vision_err))
        raise OcrUnavailable(
            "vision OCR failed: %s" % type(vision_err).__name__) from vision_err

    if not (text and text.strip()):
        # NOT an error. A blank, cropped-empty or unreadable image legitimately yields
        # nothing, and that is the user's situation, not a system fault. Returning ""
        # lets the MIN_OCR_CHARS guard in main.py answer with the actionable "clearer
        # image" message rather than a 503 that blames us for their screenshot.
        logger.warning("Image %d: vision OCR returned no text" % idx)
        return ""

    logger.info("Image %d: vision OCR succeeded - %d chars" % (idx, len(text)))
    return text


def _extract_via_vision(image_bytes: bytes, idx: int, api_key: str, user_side: str = "right") -> str:
    """
    [V1] Extract conversation text using Claude vision (Haiku).

    Sends the raw image as base64 to the Anthropic messages API.
    The model reads bubble position and color to attribute YOU/THEM without
    any preprocessing — handles dark mode, redaction bars, and emoji natively.

    Returns speaker-attributed text in YOU:/THEM: format.
    Raises on API error or non-200 response so caller can fall back to Tesseract.
    """
    # Detect image media type from magic bytes
    if image_bytes[:8] == b'\x89PNG\r\n\x1a\n':
        media_type = "image/png"
    elif image_bytes[:2] == b'\xff\xd8':
        media_type = "image/jpeg"
    else:
        media_type = "image/jpeg"  # default — Anthropic accepts both

    b64_image = base64.standard_b64encode(image_bytes).decode("utf-8")

    payload = {
        "model": VISION_MODEL,
        "max_tokens": VISION_MAX_TOKENS,
        "system": _VISION_SYSTEM_PROMPT,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": media_type,
                            "data": b64_image,
                        },
                    },
                    {
                        "type": "text",
                        "text": _vision_user_prompt(user_side),
                    },
                ],
            }
        ],
    }
    from app.llm_util import payload_extras, json_text
    payload.update(payload_extras(VISION_MODEL))

    import time as _time
    from app.llm_util import record_raw_call
    _t0 = _time.monotonic()
    _status = "ok"
    data = None
    try:
        response = httpx.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json=payload,
            timeout=VISION_TIMEOUT_S,
        )
        response.raise_for_status()
        data = response.json()
    except Exception:
        _status = "error"
        raise
    finally:
        record_raw_call("ocr", VISION_MODEL, data, int((_time.monotonic() - _t0) * 1000), _status)
    raw = json_text(data)
    logger.debug(f"Image {idx}: vision raw output: {raw[:200]}")
    return raw
