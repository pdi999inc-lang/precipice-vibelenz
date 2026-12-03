from __future__ import annotations

import asyncio
import logging
import os
import sys
import time
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

# ---------------------------------------------------------------------------
# Application logging. Nothing configured a handler before 2026-11-23, so every
# logger.info() in app/ was discarded in production: Python emits WARNING and
# above through its last-resort handler and drops the rest. That silently took
# the "[AUDIT]" line in app/audit.py with it, along with TookMs, request ids and
# every lane decision. Only Postgres was recording anything.
#
# A handler is attached to the "vibelenz" parent rather than via basicConfig, so
# this never interacts with the handlers uvicorn installs on its own loggers.
#
# propagate is deliberately LEFT ON. Setting it False broke pytest's caplog in
# tests/test_injection_guard.py and tests/test_literacy.py, which capture at the
# root. It is not needed either: logging.callHandlers only falls back to the
# last-resort handler when NO handler was found in the chain, and ours is found,
# so nothing double-emits while the root has no handler of its own.
#
# Set VL_LOG_LEVEL=WARNING to go back to the old volume without a code change.
_vl_logs = logging.getLogger("vibelenz")
if not _vl_logs.handlers:
    _vl_handler = logging.StreamHandler(sys.stdout)
    _vl_handler.setFormatter(logging.Formatter("%(levelname)s %(name)s %(message)s"))
    _vl_logs.addHandler(_vl_handler)
_vl_logs.setLevel(getattr(logging, os.environ.get("VL_LOG_LEVEL", "INFO").strip().upper(), logging.INFO))

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from starlette.concurrency import run_in_threadpool

from app.analyzer_combined import analyze_text, analyze_turns
from app.interpreter import interpret_analysis
from app.ocr import extract_text_from_images, normalize_user_side
from app.degradation import assess_degradation, apply_degradation, DegradationState
from app.audit import write_audit_record, get_session_stats
from app.db import init_db, log_feedback
from app.email_reminders import email_gate_middleware, router as email_router
from app.rate_limit import rate_limit_middleware
from app.literacy import router as literacy_router, build_prompt as build_literacy_prompt
from app.glossary import build_glossary
from app.subtle_patterns import build_subtle_patterns
from app.healthy_patterns import build_healthy_patterns
from app.trajectory import build_trajectory
# Age range (optional front-door field; see app/age_voice.py). Pure stdlib module; if it
# ever fails to import, every read runs exactly as it did before the feature existed.
try:
    from app import age_voice as _age_voice
except Exception:  # noqa: BLE001
    _age_voice = None

logger = logging.getLogger("vibelenz.main")

# VIE-T in-conversation trajectory, SHADOW MODE (audit-only; see app/vie_t.py).
# Import is guarded: an advisory layer must never be able to stop the app booting.
# Kill switch: set VIE_T_SHADOW_ENABLED=false in Railway to disable without a redeploy.
try:
    from app.vie_t_adapter import run_shadow as _vie_t_shadow
except Exception as _vie_t_import_err:  # noqa: BLE001
    _vie_t_shadow = None
    logger.warning(f"VIE-T shadow disabled at import: {_vie_t_import_err}")
_VIE_T_SHADOW_ENABLED = os.environ.get("VIE_T_SHADOW_ENABLED", "true").strip().lower() not in ("0", "false", "no", "off")

# Baseline browser security headers (app/security_headers.py). Guarded import: a
# hardening layer must never be able to stop the app booting.
# Kill switch: VL_SECURITY_HEADERS_ENABLED=false (read per response).
try:
    from app.security_headers import security_headers_middleware as _security_headers_mw
except Exception as _sec_import_err:  # noqa: BLE001
    _security_headers_mw = None
    logger.warning(f"Security headers disabled at import: {_sec_import_err}")

# Interactive API docs and the OpenAPI schema are not served publicly (2026-11-11):
# they listed every route to anyone who asked.
app = FastAPI(title="VibeLenz", docs_url=None, redoc_url=None, openapi_url=None)
app.middleware("http")(email_gate_middleware)
# Registered after the email gate so it runs first: a rate-limited request
# never reaches the gate and never counts as a use.
app.middleware("http")(rate_limit_middleware)
# Registered last so it is outermost: headers also land on 429s and gate responses.
if _security_headers_mw is not None:
    app.middleware("http")(_security_headers_mw)
app.include_router(email_router)
app.include_router(literacy_router)


@app.on_event("startup")
async def startup_event():
    """Initialize DB schema on every startup. Idempotent — safe to run repeatedly."""
    init_db()

BASE_DIR = Path(__file__).resolve().parent.parent
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"

templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

MAX_FILES = 10
MAX_FILE_BYTES = 10 * 1024 * 1024  # 10 MB hard cap per file
ALLOWED_TYPES = {"image/png", "image/jpeg", "image/jpg"}
# Magic byte prefixes for PNG and JPEG — validated after read, before OCR.
IMAGE_MAGIC = (b"\x89PNG", b"\xff\xd8\xff")
# PATCH-003: Hard minimum OCR char threshold.
# Below this = image unreadable. Analysis must not run on noise or placeholder text.
MIN_OCR_CHARS = 50
# Paste-text input path: hard cap on pasted conversation length.
# Mirrors analyzer truncation (8000) with headroom; oversized input fails closed at 422.
MAX_PASTE_CHARS = 15000
# Follow-up Q&A: per-analysis question cap and input bound.
# The cap is enforced server-side from submitted history; it is also the
# natural premium metering point later.
MAX_FOLLOWUP_QUESTIONS = 5
MAX_FOLLOWUP_CHARS = 500

# Server-side follow-up counter. The client-sent history alone can be emptied to
# reset the count, so the server keeps its own tally per analysis. In-memory: it
# resets on redeploy and is per-process (single worker today); good enough to stop
# casual abuse, not a substitute for rate limiting.
_FOLLOWUP_COUNTS: dict = {}
_FOLLOWUP_LOCK = threading.Lock()
_FOLLOWUP_MAX_TRACKED = 20000


def _followup_used(request_id: str) -> int:
    with _FOLLOWUP_LOCK:
        return _FOLLOWUP_COUNTS.get(request_id, 0)


def _followup_take(request_id: str) -> bool:
    """Atomically reserve one follow-up for this analysis. False if none left."""
    with _FOLLOWUP_LOCK:
        used = _FOLLOWUP_COUNTS.get(request_id, 0)
        if used >= MAX_FOLLOWUP_QUESTIONS:
            return False
        if len(_FOLLOWUP_COUNTS) >= _FOLLOWUP_MAX_TRACKED:
            _FOLLOWUP_COUNTS.clear()
        _FOLLOWUP_COUNTS[request_id] = used + 1
        return True


def _simple_page(title: str, body: str) -> HTMLResponse:
    return HTMLResponse(
        f"<html><head><title>{title}</title></head><body><h1>{title}</h1><p>{body}</p></body></html>"
    )


def _risk_label_from_score(score: int) -> str:
    if score >= 70:
        return "High"
    if score >= 40:
        return "Medium"
    return "Low"


def _build_response_payload(
    request_id: str,
    ts: str,
    extracted_text: str,
    analysis: dict,
    narrative: dict,
    turn_analysis: dict,
) -> dict:
    payload = dict(analysis)
    payload.update(narrative)
    payload["request_id"] = request_id
    payload["timestamp"] = ts
    payload["extracted_text"] = extracted_text
    # PATCH-003: Use .get() with safe defaults.
    # KeyError here would break all responses — defensive defaults protect every path.
    payload["summary"] = narrative.get("diagnosis", "Analysis complete.")
    payload["recommended_action"] = narrative.get("practical_next_steps", "Stay observant.")
    payload["risk_label"] = payload.get("risk_label") or _risk_label_from_score(
        int(payload.get("final_risk_score", payload.get("risk_score", 0)))
    )
    payload["turn_analysis"] = turn_analysis
    # PATCH-003: Guarantee all template-required keys exist.
    # Interpreter always sets these, but degraded or partial paths may not.
    payload.setdefault("mode_title", "Analysis")
    payload.setdefault("mode_tagline", "")
    payload.setdefault("presentation_mode", "risk")
    payload.setdefault("accountability", "")
    payload.setdefault("alternative_explanations", [])
    payload.setdefault("key_dampeners", [])
    payload.setdefault("social_tone", "")
    payload.setdefault("interest_summary", "")
    payload.setdefault("human_label", "")
    payload.setdefault("mode_override_note", "")
    payload.setdefault("degraded", False)
    payload.setdefault("degradation_state", "NOMINAL")
    payload.setdefault("degradation_reasons", [])
    # C5: Non-blocking schema validation — detects field drift without blocking responses.
    # Any mismatch is logged as a warning; the payload is still returned to the caller.
    try:
        from app.schemas import AnalysisResponse
        AnalysisResponse(**payload)
    except Exception as _schema_err:
        logger.warning(f"[schema_drift] AnalysisResponse validation failed: {_schema_err}")
    return payload


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    index_file = TEMPLATES_DIR / "index.html"
    if index_file.exists():
        # The home page is always the connection front door. Risk mode has its own
        # route at /scam-check. Sub-brand host routing was removed 2026-11-22: the
        # PurPort brand is discontinued, and host-dependent behaviour on the home
        # page was attack surface and positioning noise for a brand that no longer
        # exists. Verified before removal that no domain on this service contains
        # "purport" (web-production-3600cf.up.railway.app, app.appvibelenz.com).
        return templates.TemplateResponse(
            request, "index.html", {"request": request, "page_mode": "connection"})
    return _simple_page("VibeLenz", "Home page template not found.")


@app.get("/scam-check", response_class=HTMLResponse)
async def scam_check(request: Request):
    """Dedicated risk-mode page. Same template, same engines — page_mode fixes the mode."""
    index_file = TEMPLATES_DIR / "index.html"
    if index_file.exists():
        return templates.TemplateResponse(request, "index.html", {"request": request, "page_mode": "risk"})
    return _simple_page("Scam Check", "Template not found.")


@app.get("/pitch", response_class=HTMLResponse)
async def pitch(request: Request):
    # Retired 2026-11-19: the old pitch copy contradicted the privacy policy and the code.
    # templates/pitch.html is kept only as a two-line stub because a share-image test reads it.
    return RedirectResponse(url="/", status_code=302)


@app.get("/about", response_class=HTMLResponse)
async def about(request: Request):
    about_file = TEMPLATES_DIR / "about.html"
    if about_file.exists():
        return templates.TemplateResponse(request, "about.html", {"request": request})
    return _simple_page("About", "About page template not found.")


# Privacy policy (templates/privacy.html). The contact address is env-overridable so it can
# move to a branded mailbox without a code change.
PRIVACY_CONTACT_EMAIL = os.environ.get("PRIVACY_CONTACT_EMAIL", "VibeLenz999@gmail.com")
PRIVACY_EFFECTIVE_DATE = "December 1, 2026"
# Terms of Service (templates/terms.html). Effective date is the PUBLISH date, never
# backdated: bump it here if the deploy slips, and whenever the wording materially changes.
TERMS_EFFECTIVE_DATE = "November 20, 2026"


@app.get("/privacy", response_class=HTMLResponse)
async def privacy(request: Request):
    privacy_file = TEMPLATES_DIR / "privacy.html"
    if privacy_file.exists():
        return templates.TemplateResponse(
            request,
            "privacy.html",
            {"request": request, "contact_email": PRIVACY_CONTACT_EMAIL,
             "effective_date": PRIVACY_EFFECTIVE_DATE},
        )
    return _simple_page("Privacy", "Privacy policy template not found.")


@app.get("/terms", response_class=HTMLResponse)
async def terms(request: Request):
    terms_file = TEMPLATES_DIR / "terms.html"
    if terms_file.exists():
        return templates.TemplateResponse(
            request,
            "terms.html",
            {"request": request, "contact_email": PRIVACY_CONTACT_EMAIL,
             "effective_date": TERMS_EFFECTIVE_DATE},
        )
    return _simple_page("Terms", "Terms of service template not found.")


@app.get("/static/og-image.svg")
async def og_image():
    target = STATIC_DIR / "og-image.svg"
    if target.exists():
        return FileResponse(str(target), media_type="image/svg+xml")
    raise HTTPException(status_code=404, detail="og-image.svg not found")


@app.get("/health")
async def health():
    return {"status": "ok"}


def _fail_closed_message(kind: str, request_id: str) -> str:
    """Plain-language text for a fail-closed 503. The home page shows `message`
    to the user; `error` and `reason` stay as they were for logs and API callers.
    The short ref lets a user quote the read so its audit line can be found."""
    lead = {
        "ocr": ("We couldn't read your screenshots just now. That's a problem on our end, "
                "not with your images, and nothing was analyzed."),
        "analysis": ("We couldn't finish this read just now. That's a problem on our end, "
                     "not with your screenshots, and nothing was analyzed."),
        "integrity": ("We stopped this read before showing you a result we couldn't stand "
                      "behind. Nothing was analyzed."),
    }[kind]
    return f"{lead} Please try again in a few minutes. (Ref: {str(request_id)[:8]})"


@app.get("/health/llm")
async def health_llm():
    """Is the AI path serving reads? 503 unless ok, so an uptime monitor can alert.
    Counts only; no content. See app/llm_health.py."""
    from app import llm_health
    st = await run_in_threadpool(llm_health.status)
    return JSONResponse(st, status_code=200 if st["status"] == "ok" else 503)


STATS_SECRET = os.environ.get("STATS_SECRET", "")


@app.get("/diag/client-ip")
async def diag_client_ip(request: Request):
    # Default-deny, same secret as /audit/stats. Shows only the caller's own
    # forwarding headers and which address the rate limiter keys them on.
    if not STATS_SECRET or request.headers.get("x-stats-secret") != STATS_SECRET:
        raise HTTPException(status_code=403, detail="Forbidden")
    from app.rate_limit import diag_info
    return JSONResponse(diag_info(request))


@app.get("/audit/stats")
async def audit_stats(request: Request):
    # Default-deny: requires STATS_SECRET env var AND matching x-stats-secret header.
    if not STATS_SECRET or request.headers.get("x-stats-secret") != STATS_SECRET:
        raise HTTPException(status_code=403, detail="Forbidden")
    # Query Postgres directly — consolidate into single round trip.
    # Fallback to session stats if DB is unavailable.
    db_url = os.environ.get("DATABASE_URL", "")
    if db_url:
        conn = None
        try:
            import psycopg2
            conn = psycopg2.connect(db_url)
            cur = conn.cursor()
            cur.execute("""
                SELECT
                    COUNT(*)                                                      AS total,
                    COUNT(*) FILTER (WHERE created_at > NOW() - INTERVAL '24h')  AS last_24h,
                    COUNT(*) FILTER (WHERE degraded = FALSE)                      AS clean,
                    AVG(risk_score)::int                                           AS avg_risk,
                    MAX(risk_score)                                                AS max_risk
                FROM analyses;
            """)
            row = cur.fetchone()
            total, last_24h, clean, avg_risk, max_risk = (
                int(row[0] or 0), int(row[1] or 0), int(row[2] or 0),
                int(row[3] or 0), int(row[4] or 0),
            )
            cur.close()
            return {
                "status": "ok",
                "source": "postgres",
                "clean_reads": clean,
                "total_analyses": total,
                "last_24h": last_24h,
                "avg_risk_score": avg_risk,
                "max_risk_score": max_risk,
            }
        except Exception as _db_err:
            logger.warning(f"DB stats query failed, falling back to session stats: {_db_err}")
        finally:
            if conn:
                conn.close()
    return get_session_stats()


@app.post("/analyze-screenshots")
async def analyze_screenshots(
    request: Request,
    files: List[UploadFile] = File(default=[]),
    pasted_text: str = Form(""),
    relationship_type: str = Form("stranger"),
    context_note: str = Form(""),
    requested_mode: str = Form("risk"),
    analysis_mode: str = Form("standard"),
    conversation_id: str = Form(""),
    continue_last: str = Form("false"),
    other_gender: str = Form("unknown"),
    user_side: str = Form("right"),
    user_age_band: str = Form(""),
):
    request_id = str(uuid.uuid4())
    ts = datetime.now(timezone.utc).isoformat()
    timestamp_start = time.time()

    # Which side of the screenshot is the submitter? missing/blank -> "right" (legacy);
    # unrecognised -> "mix" (attribution unknown). Never a silent guess.
    _raw_side = (user_side or "").strip().lower()
    user_side = normalize_user_side(user_side)
    if _raw_side and _raw_side != user_side:
        logger.warning(f"[{request_id}] unrecognised user_side={_raw_side[:20]!r}; treating as mix")

    # Age range (optional; see app/age_voice.py). Missing or unrecognised input is
    # "unspecified", which is today's behavior. Under 18 stops here: no OCR, no AI call,
    # nothing stored. The Terms and Privacy Policy say VibeLenz is for adults 18 and older.
    try:
        _age_band = _age_voice.normalize_band(user_age_band) if _age_voice else "unspecified"
    except Exception:  # noqa: BLE001
        _age_band = "unspecified"
    if _age_band == "under_18":
        write_audit_record(
            request_id=request_id,
            timestamp_start=timestamp_start,
            image_count=len(files or []),
            ocr_char_count=0,
            result={},
            degraded=False,
            error="age_blocked_under_18",
            age={"band": "under_18", "blocked": True},
        )
        return JSONResponse(status_code=403, content=dict(_age_voice.BLOCK_RESPONSE, request_id=request_id))

    # Extract UTM params from query string — passed through to DB log for attribution.
    # The frontend must preserve these on the form POST (via hidden fields or JS).
    utm_source   = request.query_params.get("utm_source", "")
    utm_medium   = request.query_params.get("utm_medium", "")
    utm_campaign = request.query_params.get("utm_campaign", "")

    # --- Paste-text input path (alternative to screenshots) ---
    # Fail-closed rules: exactly one input type; length bounds enforced before
    # any analysis. Pasted text follows the identical pipeline after this point
    # (injection guard lives in analyze_text; context_note guard unchanged).
    files = files or []
    pasted_text = (pasted_text or "").strip()
    use_paste = bool(pasted_text)
    try:
        from app.llm_util import set_llm_context
        set_llm_context(request_id, path="paste" if use_paste else "screenshot", n_images=len(files))
    except Exception:  # noqa: BLE001 - instrumentation must never break an analysis
        pass
    if use_paste and files:
        raise HTTPException(
            status_code=422,
            detail="Provide screenshots or pasted text, not both.",
        )
    if not use_paste and not files:
        raise HTTPException(
            status_code=422,
            detail="Provide at least one screenshot or paste the conversation text.",
        )
    if use_paste and len(pasted_text) > MAX_PASTE_CHARS:
        raise HTTPException(
            status_code=422,
            detail=f"Pasted text exceeds {MAX_PASTE_CHARS} characters. Shorten and retry.",
        )
    if use_paste and len(pasted_text) < MIN_OCR_CHARS:
        # Same honesty rule as the OCR guard: too little text is not a clean read.
        write_audit_record(
            request_id=request_id,
            timestamp_start=timestamp_start,
            image_count=0,
            ocr_char_count=len(pasted_text),
            result={},
            degraded=True,
            error=f"Pasted text insufficient: {len(pasted_text)} chars < {MIN_OCR_CHARS} minimum",
        )
        return JSONResponse(
            status_code=422,
            content={
                "request_id": request_id,
                "timestamp": ts,
                "error": "insufficient_text",
                "message": (
                    "That's not enough conversation to analyze. "
                    "Paste at least a few messages of the exchange."
                ),
                "min_required": MIN_OCR_CHARS,
                "degraded": True,
                "degradation_state": DegradationState.FAIL_CLOSED.value,
            },
        )

    # --- Phase 1 continuity: resolve conversation + fetch prior context ---
    # Fails closed: any DB issue leaves prior_context empty and continuity off.
    _continue = str(continue_last).lower() in ("true", "1", "yes", "on")
    prior_context = ""
    continuity_active = False
    continuity_degraded = False
    conv_meta = {"conversation_id": conversation_id or "", "batch_count": 0, "is_new": True}
    try:
        from app.db import get_or_create_conversation, get_accumulated_context
        conv_meta = get_or_create_conversation(
            conversation_id=conversation_id,
            relationship_type=relationship_type,
        )
        if _continue and conversation_id:
            prior_context = get_accumulated_context(conversation_id, char_cap=6000)
            continuity_active = bool(prior_context)
    except Exception as _conv_err:
        logger.warning(f"[{request_id}] continuity setup failed: {_conv_err}")
        continuity_degraded = True
        conv_meta = {"conversation_id": conversation_id or str(uuid.uuid4()), "batch_count": 0, "is_new": True}

    logger.info(f"[{request_id}] Received {len(files)} file(s), mode={requested_mode} at {ts} "
                f"utm_source={utm_source or 'none'}")

    if len(files) > MAX_FILES:
        raise HTTPException(
            status_code=422,
            detail=f"Maximum {MAX_FILES} files allowed. Received {len(files)}.",
        )

    allowed_exts = {".png", ".jpg", ".jpeg"}

    for f in files:
        filename = (f.filename or "").lower()
        ext = os.path.splitext(filename)[1]
        content_type = (f.content_type or "").lower()

        allowed_by_type = content_type in ALLOWED_TYPES
        allowed_octet_stream_image = (
            content_type == "application/octet-stream" and ext in allowed_exts
        )

        if not (allowed_by_type or allowed_octet_stream_image):
            raise HTTPException(
                status_code=422,
                detail=f"Unsupported file type: {content_type}. Allowed: png, jpg, jpeg.",
            )

    # --- Input text acquisition: paste path skips OCR entirely ---
    ocr_char_count = 0
    # Initialised here, not inside the OCR block: the paste path and the OCR-failure
    # path both reach the completion log, and a NameError there would break a read
    # that had otherwise succeeded.
    _ocr_ms = 0
    # Per-stage timings. Added 2026-11-23 after the first real breakdown of a
    # 5-screenshot read showed OCR at 5.5s and total wall at 36s: nearly half the
    # time was outside both OCR and the AI calls, and nothing measured it.
    # monotonic, not time.time(), because these are durations.
    _stage = {}
    _sm = {"last": time.monotonic()}

    def _mark(key: str) -> None:
        now = time.monotonic()
        _stage[key] = int((now - _sm["last"]) * 1000)
        _sm["last"] = now

    def _log_stages(path: str) -> None:
        # Emitted on BOTH response paths. The JSON branch returns before the
        # template block, so a final line placed only there measured nothing for
        # API clients - including the probe used to measure this very thing.
        logger.info(
            f"[{request_id}] StagesFinal="
            f"{','.join(f'{k}:{v}' for k, v in _stage.items())} "
            f"Path={path} TotalMs={int((time.time() - timestamp_start) * 1000)}")

    if use_paste:
        text_chunks = [pasted_text]
        extracted_text = pasted_text
        ocr_char_count = len(extracted_text)

    if not use_paste:
      try:
        image_bytes_list = [await f.read() for f in files]

        # Safety invariant: enforce file size cap and magic byte integrity.
        # Fail closed — reject before OCR if either check fails.
        for idx, img_bytes in enumerate(image_bytes_list):
            if len(img_bytes) > MAX_FILE_BYTES:
                raise HTTPException(
                    status_code=422,
                    detail=f"File {idx + 1} exceeds 10 MB limit. Reduce file size and retry.",
                )
            if not img_bytes.startswith(IMAGE_MAGIC):
                raise HTTPException(
                    status_code=422,
                    detail=f"File {idx + 1} failed format validation. Only PNG and JPEG are accepted.",
                )
        # Per-image vision OCR. The calls are independent of each other, so they run
        # concurrently rather than one after another. Measured before this change: a
        # 1-image read ~30s, a 3-image read ~52s - roughly one extra vision call of
        # latency per screenshot, serially. Concurrency is bounded by
        # VL_OCR_CONCURRENCY (default 4, clamped 1-8).
        #
        # Order is preserved by index, NOT by completion: screenshot_merge.merge_chunks
        # removes repeated boundary bubbles between ADJACENT screenshots, so shuffling
        # the chunks would corrupt the transcript.
        #
        # Fail-closed is unchanged. extract_text_from_images still raises on an
        # unrecoverable image; asyncio.gather propagates the first such error (it is not
        # called with return_exceptions), and the surrounding handler turns it into the
        # same response it produced before. A partial transcript is never analysed.
        _ocr_started = time.time()
        _ocr_sem = asyncio.Semaphore(_ocr_concurrency())

        async def _ocr_chunk(_idx: int, _img: bytes):
            async with _ocr_sem:
                # Blocking network call (vision OCR): keep it off the event loop.
                return _idx, await run_in_threadpool(
                    extract_text_from_images, [_img], user_side=user_side)

        if image_bytes_list:
            _ocr_pairs = await asyncio.gather(
                *[_ocr_chunk(_i, _b) for _i, _b in enumerate(image_bytes_list)])
            text_chunks = [c for _, c in sorted(_ocr_pairs, key=lambda pair: pair[0])]
        else:
            text_chunks = []
        # Overlapping screenshots repeat their boundary bubbles; drop the repeats so the
        # analysis never blames the user for "asking twice" (app/screenshot_merge.py).
        if len(text_chunks) > 1:
            from app.screenshot_merge import merge_chunks
            text_chunks, _merge_info = merge_chunks(text_chunks)
            if _merge_info.get("overlaps_removed"):
                logger.info(f"[{request_id}] screenshot overlap removed={_merge_info['overlaps_removed']} pairs={_merge_info['pairs']}")
        extracted_text = "\n\n".join(t for t in text_chunks if t.strip())
        ocr_char_count = len(extracted_text)
        # Reported in the completion log so the OCR share of total latency is
        # measurable from logs alone. Before concurrency this was the dominant term
        # on any multi-screenshot read.
        _ocr_ms = int((time.time() - _ocr_started) * 1000)
      except Exception as e:
        err_str = str(e)
        # The 422 quality-gate branch that stood here has been removed. It keyed on the
        # string "OCR quality too low", which only the deleted pytesseract [V3] gate ever
        # raised, so after 2026-11-29 it was unreachable. Nothing is lost: a genuinely
        # unreadable image now returns "" from the vision path rather than raising, and the
        # MIN_OCR_CHARS guard below answers it with the same actionable guidance.
        #
        # So reaching this handler now means one thing - extraction could not be performed
        # at all - and the message says so instead of "System blocked", which told the user
        # nothing and implied they had done something wrong.
        logger.error(f"[{request_id}] OCR failure: {err_str}")
        write_audit_record(
            request_id=request_id,
            timestamp_start=timestamp_start,
            image_count=len(files),
            ocr_char_count=0,
            result={},
            degraded=True,
            error=f"OCR failure: {err_str}",
        )
        return JSONResponse(
            status_code=503,
            content={
                "error": "fail_closed",
                "message": _fail_closed_message("ocr", request_id),
                "reason": (
                    "We could not read your screenshots just now. This is a fault on our "
                    "side, not a problem with your images, and nothing was analysed. "
                    "Please try again in a few minutes."
                ),
                "request_id": request_id,
                "degradation_state": DegradationState.FAIL_CLOSED.value,
            },
        )

    # PATCH-003: Hard OCR guard.
    # If image yields fewer than MIN_OCR_CHARS, it is unreadable.
    # Return an explicit, honest response. Do NOT analyze noise or placeholder text.
    # A result with no text is not a clean read and must not be logged as one.
    if ocr_char_count < MIN_OCR_CHARS:
        logger.warning(
            f"[{request_id}] OCR returned {ocr_char_count} chars -- below MIN_OCR_CHARS={MIN_OCR_CHARS}. "
            f"Returning insufficient-data response. No analysis run."
        )
        write_audit_record(
            request_id=request_id,
            timestamp_start=timestamp_start,
            image_count=len(files),
            ocr_char_count=ocr_char_count,
            result={},
            degraded=True,
            error=f"OCR insufficient: {ocr_char_count} chars < {MIN_OCR_CHARS} minimum",
        )
        return JSONResponse(
            status_code=422,
            content={
                "request_id": request_id,
                "timestamp": ts,
                "error": "insufficient_ocr_data",
                "message": (
                    "We could not read enough text from your screenshot. "
                    "Try uploading a clearer image with visible conversation text."
                ),
                "ocr_char_count": ocr_char_count,
                "min_required": MIN_OCR_CHARS,
                "degraded": True,
                "degradation_state": DegradationState.FAIL_CLOSED.value,
            },
        )

    # Safety: cap and injection-check context_note before it touches the LLM prompt.
    context_note = context_note[:500]
    from app.analyzer_combined import _check_prompt_injection
    _cn_injected, _cn_match = _check_prompt_injection(context_note)
    if _cn_injected:
        logger.warning(f"[{request_id}] Prompt injection in context_note. Matched: {_cn_match!r}. Clearing.")
        context_note = ""

    # Load-test latency simulation. No-op unless VIBELENZ_LOADTEST=1 (staging only).
    # Mimics the Anthropic vision+analysis round-trip so concurrency/memory behave
    # like production without making real API calls. Never enabled in production.
    from app import loadtest_mode as _loadtest
    if _loadtest.ENABLED:
        import asyncio as _asyncio
        await _asyncio.sleep(_loadtest.simulated_latency_seconds(len(files)))

    # Input acquisition: OCR (or paste), file validation, continuity fetch.
    # _ocr_ms isolates the OCR share of it.
    _mark("input")

    # --- Analysis ---
    analysis_error: str | None = None

    try:
        _analysis_input = (prior_context + "\n\n" + extracted_text)[-6000:] if prior_context else extracted_text
        # The analysis, narrative, and per-screenshot steps make blocking network
        # calls; run them in the thread pool so one read never stalls the site.
        analysis = await run_in_threadpool(
            analyze_text,
            _analysis_input,
            relationship_type=relationship_type,
            context_note=context_note,
            conversation_id=conv_meta["conversation_id"] or None,
        )
        # 55+ romance-setup floor (raise-only; see app/age_voice.py). Never raises.
        if _age_voice and _age_band != "unspecified":
            analysis = _age_voice.apply_age_floor(analysis, _analysis_input, relationship_type, _age_band)
        narrative = await run_in_threadpool(
            interpret_analysis,
            analysis,
            extracted_text=extracted_text,
            requested_mode=requested_mode,
            relationship_type=relationship_type,
            use_llm=True,
            user_side=("right" if use_paste else user_side),
            user_age_band=_age_band,
        )
        turn_analysis = await run_in_threadpool(
            analyze_turns,
            text_chunks=[t for t in text_chunks if t.strip()],
            relationship_type=relationship_type,
        )
    except Exception as e:
        analysis_error = str(e)
        logger.error(f"[{request_id}] Analysis failure: {e}")
        try:
            from app import llm_health
            llm_health.record_read(True, str(e))
        except Exception:  # noqa: BLE001
            pass
        write_audit_record(
            request_id=request_id,
            timestamp_start=timestamp_start,
            image_count=len(files),
            ocr_char_count=ocr_char_count,
            result={},
            degraded=True,
            error=f"Analysis failure: {e}",
        )
        return JSONResponse(
            status_code=503,
            content={
                "error": "fail_closed",
                "message": _fail_closed_message("analysis", request_id),
                "reason": "Analysis engine failed. System blocked.",
                "request_id": request_id,
                "degradation_state": DegradationState.FAIL_CLOSED.value,
            },
        )

    _mark("analysis")

    # --- Reply suggestions ---
    try:
        from app.reply_engine import generate_replies
        _reply_data = await run_in_threadpool(
            generate_replies,
            payload=dict(analysis, **narrative),
            extracted_text=extracted_text,
            other_gender=other_gender,
            user_age_band=_age_band,
        )
    except Exception as _reply_err:
        logger.warning(f"[{request_id}] reply generation failed: {_reply_err}")
        _reply_data = {"suggested_replies": [], "reply_mode": "error", "replies_suppressed": False, "replies_suppressed_reason": "Reply generation unavailable"}

    _mark("replies")

    # --- Degradation assessment ---
    processing_time_ms = int((time.time() - timestamp_start) * 1000)
    confidence = float(analysis.get("confidence", 0.5))

    assessment = assess_degradation(
        ocr_char_count=ocr_char_count,
        confidence=confidence,
        processing_time_ms=processing_time_ms,
        api_error=analysis_error,
        result_degraded=bool(analysis.get("degraded", False)),
    )

    if assessment.should_block:
        logger.error(f"[{request_id}] FAIL_CLOSED triggered — reasons: {assessment.reasons}")
        write_audit_record(
            request_id=request_id,
            timestamp_start=timestamp_start,
            image_count=len(files),
            ocr_char_count=ocr_char_count,
            result=analysis,
            degraded=True,
            error=f"FAIL_CLOSED: {assessment.reasons}",
        )
        return JSONResponse(
            status_code=503,
            content={
                "error": "fail_closed",
                "message": _fail_closed_message("integrity", request_id),
                "reason": "System integrity check failed. Analysis blocked.",
                "degradation_state": DegradationState.FAIL_CLOSED.value,
                "degradation_reasons": assessment.reasons,
                "request_id": request_id,
            },
        )

    # Apply soft/hard degradation penalties
    analysis = apply_degradation(analysis, assessment)

    # --- Build payload ---
    payload = _build_response_payload(
        request_id=request_id,
        ts=ts,
        extracted_text=extracted_text,
        analysis=analysis,
        narrative=narrative,
        turn_analysis=turn_analysis,
    )
    payload["analysis_mode"] = analysis_mode
    payload["input_source"] = "paste" if use_paste else "screenshots"
    if not use_paste:
        payload["user_side"] = user_side  # pasted text carries no side information
    payload["suggested_replies"] = _reply_data.get("suggested_replies", [])
    payload["reply_mode"] = _reply_data.get("reply_mode", "error")
    payload["replies_suppressed"] = _reply_data.get("replies_suppressed", False)
    payload["replies_suppressed_reason"] = _reply_data.get("replies_suppressed_reason")

    # --- Pattern literacy check: REMOVED from the result page (2026-11-01, owner decision).
    # app/literacy.py and POST /literacy/answer stay in place (harmless, tested); the card
    # is no longer built or rendered.
    payload["literacy"] = None

    # --- Pattern glossary (field guide behind the chips; see app/glossary.py) ---
    # Pure + deterministic, no storage. Fail-closed: any error means no glossary.
    try:
        payload["glossary"] = build_glossary(payload)
    except Exception as _glos_err:
        logger.warning(f"[{request_id}] glossary skipped: {_glos_err}")
        payload["glossary"] = None

    # --- Subtle patterns (deterministic backstop + 2 new checks; see app/subtle_patterns.py) ---
    # Pure + deterministic, additive only: never changes lane/risk_score/flags.
    # Runs in degraded mode on purpose. Fail-closed: any error means no card, never a blocked read.
    try:
        payload["subtle_patterns"] = build_subtle_patterns(payload)
        if payload["subtle_patterns"]:
            logger.info(f"[{request_id}] subtle_patterns keys={payload['subtle_patterns']['keys']}")
    except Exception as _subtle_err:
        logger.warning(f"[{request_id}] subtle_patterns skipped: {_subtle_err}")
        payload["subtle_patterns"] = None

    # --- Healthy patterns (what's going right; see app/healthy_patterns.py) ---
    # Must run after subtle_patterns (reads it). Gated off on FRAUD/COERCION, score>=60,
    # and money concerns. Additive only. Fail-closed: any error means no card.
    try:
        payload["healthy_patterns"] = build_healthy_patterns(payload)
        if payload["healthy_patterns"] and payload["healthy_patterns"]["keys"]:
            logger.info(f"[{request_id}] healthy_patterns keys={payload['healthy_patterns']['keys']}")
    except Exception as _healthy_err:
        logger.warning(f"[{request_id}] healthy_patterns skipped: {_healthy_err}")
        payload["healthy_patterns"] = None

    # --- Context reads: grounded "Worth watching" / "Other ways to read it" ---
    # Filters the enrichment call's raw extras (quote must appear in the chat).
    # Fail-closed: any error means the sections hide, never a blocked read.
    try:
        from app.context_reads import build_context_reads, audit_view as _ctx_audit_view
        payload["context_reads"] = build_context_reads(payload)
    except Exception as _ctx_err:  # noqa: BLE001
        logger.warning(f"[{request_id}] context_reads skipped: {type(_ctx_err).__name__}")
        payload["context_reads"] = None
        _ctx_audit_view = lambda _c: None  # noqa: E731
    for _k in ("watch_items_raw", "alt_reads_raw", "effort_balance_raw"):
        payload.pop(_k, None)  # raw LLM extras never leave the server unfiltered

    # --- Consistency gate (SHADOW by default; see app/consistency_gate.py) ---
    _consistency_audit = None
    try:
        from app import consistency_gate as _cgate
        if _cgate.shadow_enabled():
            _cg = _cgate.check_consistency(payload)
            if _cg is not None:
                if _cgate.enforce_enabled():
                    payload = _cgate.apply_enforcement(payload, _cg)
                _consistency_audit = dict(_cg, context=_ctx_audit_view(payload.get("context_reads")))
                if _cg["violations"]:
                    logger.info(f"[{request_id}] consistency_shadow violations={_cg['violations']} enforced={_cg['enforced']}")
    except Exception as _cg_err:  # noqa: BLE001
        logger.warning(f"[{request_id}] consistency gate skipped: {type(_cg_err).__name__}")
        _consistency_audit = None

    # --- Age range: texting-style notes + safety steps card (see app/age_voice.py) ---
    # Pure + deterministic. Fail-closed: any error means no card, never a blocked read.
    payload["user_age_band"] = _age_band
    if payload.get("age_floor"):
        # Warmth is what a romance setup runs on: never show it as "what lowers concern".
        payload["healthy_patterns"] = None
    try:
        payload["age_voice"] = _age_voice.build_age_voice(payload, _age_band, extracted_text) if _age_voice else None
    except Exception as _age_err:  # noqa: BLE001
        logger.warning(f"[{request_id}] age_voice skipped: {type(_age_err).__name__}")
        payload["age_voice"] = None

    _mark("enrich")

    # --- Phase 1 continuity: save this batch frozen + attach continuity fields ---
    # The per-batch score is written once and never updated by future visits.
    try:
        from app.db import save_batch, get_conversation_batches
        _batch_num = save_batch(
            conversation_id=conv_meta["conversation_id"],
            request_id=request_id,
            ocr_text=extracted_text,
            risk_score=payload.get("risk_score"),
            risk_level=payload.get("risk_level"),
            primary_label=payload.get("primary_label"),
        )
        payload["conversation_id"] = conv_meta["conversation_id"]
        payload["batch_number"] = _batch_num
        payload["prior_batches"] = get_conversation_batches(conv_meta["conversation_id"])
        payload["continuity_active"] = continuity_active
        payload["continuity_degraded"] = continuity_degraded
    except Exception as _save_err:
        logger.warning(f"[{request_id}] batch save failed: {_save_err}")
        payload["continuity_degraded"] = True

    # --- Cross-session trajectory ("compared to last time"; see app/trajectory.py) ---
    # Pure comparison over the frozen batch scores above. No new scoring, no new table.
    # Fail-closed: any error means no trajectory shown, never a blocked read.
    try:
        payload["trajectory"] = build_trajectory(payload)
    except Exception as _traj_err:
        logger.warning(f"[{request_id}] trajectory skipped: {_traj_err}")
        payload["trajectory"] = None

    # --- Outcome Engine Phase 1: emit + store one falsifiable prediction ---
    # Derived deterministically from existing payload fields — no new engine.
    # Internal-only: accuracy is never computed or shown at write time.
    # Fail-closed: any error skips prediction storage and never blocks the read.
    try:
        from app.db import save_prediction
        _lane_p = str(payload.get("lane", "BENIGN"))
        _iscore = payload.get("interest_score")
        _direction = str((turn_analysis or {}).get("direction", "neutral"))
        if _lane_p in ("FRAUD", "COERCION_RISK"):
            _ptype, _pval, _pwin = "escalation", "pressure_or_ask_continues", 7
        elif isinstance(_iscore, int) and _iscore >= 60 and _direction not in ("worsening", "concerning"):
            _ptype, _pval, _pwin = "engagement", "reply_or_warmth_continues", 3
        elif (isinstance(_iscore, int) and _iscore <= 35) or _direction in ("worsening", "concerning"):
            _ptype, _pval, _pwin = "fade", "contact_slows_or_stops", 7
        else:
            _ptype, _pval, _pwin = "steady", "no_major_shift", 7
        _cid_p = payload.get("conversation_id") or conv_meta.get("conversation_id") or ""
        if _cid_p:
            save_prediction(
                conversation_id=_cid_p,
                request_id=request_id,
                prediction_type=_ptype,
                predicted_value=_pval,
                window_days=_pwin,
            )
            payload["prediction"] = {"type": _ptype, "value": _pval, "window_days": _pwin}
    except Exception as _pred_err:
        logger.warning(f"[{request_id}] prediction store skipped: {_pred_err}")

    # --- DB log ---
    # WP3: log_analysis returns this row's save token, or None if the row was not
    # inserted (no DB, replayed request_id, write failure). None means no save control
    # is rendered: a dead button is worse than no button.
    _save_token = None
    try:
        from app.db import log_analysis
        _save_token = log_analysis(
            payload,
            conversation_text=extracted_text,
            utm_source=utm_source,
            utm_medium=utm_medium,
            utm_campaign=utm_campaign,
            analysis_mode=analysis_mode,
        )
    except Exception as _db_err:
        logger.warning(f"DB log skipped: {_db_err}")

    # Five Postgres round trips live above this line (save_batch,
    # get_conversation_batches, build_trajectory, save_prediction, log_analysis),
    # and the database is in a different Railway project.
    _mark("db")

    # --- VIE-T shadow trajectory (audit-only) ---
    # Computed AFTER every decision above is final. Never added to the payload,
    # never alters a score/lane/action. run_shadow() never raises; the outer guard
    # is belt-and-braces so this can never block a read.
    _vie_t_audit = None
    if _vie_t_shadow is not None and _VIE_T_SHADOW_ENABLED:
        try:
            _vie_t_audit = await run_in_threadpool(_vie_t_shadow, extracted_text, relationship_type)
        except Exception as _vt_err:  # noqa: BLE001
            _vie_t_audit = {"vie_t_status": "ERROR", "vie_t_error": f"{type(_vt_err).__name__}: {_vt_err}"[:200]}

    _mark("shadow")

    # --- Audit record ---
    write_audit_record(
        request_id=request_id,
        timestamp_start=timestamp_start,
        image_count=len(files),
        ocr_char_count=ocr_char_count,
        result=payload,
        degraded=bool(payload.get("degraded", False)),
        vie_t=_vie_t_audit,
        consistency=_consistency_audit,
        age=(_age_voice.audit_view(payload.get("age_voice"), payload.get("age_floor")) if _age_voice else None),
    )
    try:
        from app.llm_util import finalize_llm_context
        finalize_llm_context(payload.get("lane"))
    except Exception:  # noqa: BLE001
        pass
    # Audit-only key: recorded in the audit line above, never returned to the client.
    payload.pop("injection_suspected", None)

    try:
        from app import llm_health
        llm_health.record_read(bool(payload.get("degraded", False)), payload.get("fallback_reason") or payload.get("llm_error"))
    except Exception:  # noqa: BLE001
        pass

    logger.info(
        f"[{request_id}] Risk={payload.get('risk_score')} Lane={payload.get('lane')} "
        f"Mode={requested_mode} Turns={turn_analysis.get('turn_count', 0)} "
        f"Arc={turn_analysis.get('arc', 'n/a')} "
        f"Degraded={payload.get('degraded', False)} DegState={assessment.state.value} "
        f"TookMs={processing_time_ms} OcrMs={_ocr_ms} Imgs={len(files)} "
        f"Stages={','.join(f'{k}:{v}' for k, v in _stage.items())} "
        f"OcrConc={0 if use_paste else _ocr_concurrency()}"
    )

    # The audit write, finalize_llm_context and llm_health.record_read sit above
    # this line and belonged to no stage, so they were unmeasured.
    _mark("audit")

    accept = request.headers.get("accept", "")
    if "application/json" in accept or "text/html" not in accept:
        _json_resp = JSONResponse(content=payload)
        _cid = payload.get("conversation_id")
        if _cid:
            _json_resp.headers["X-Conversation-Id"] = str(_cid)
        _mark("serialize")
        _log_stages("json")
        return _json_resp

    template_payload = dict(payload)
    template_payload["request"] = request
    template_payload.setdefault("final_risk_score", template_payload.get("risk_score", 0))
    template_payload["followup_enabled"] = _followup_enabled()
    # WP3: the save control renders only when we hold a real token for this row.
    template_payload["save_token"] = _save_token or ""
    template_payload["save_enabled"] = bool(_save_token)
    template_payload["terms_effective_date"] = TERMS_EFFECTIVE_DATE

    result_file = TEMPLATES_DIR / "result.html"
    if result_file.exists():
        # Template-payload assembly only; the audit write is its own stage now.
        _mark("payload")
        _resp = templates.TemplateResponse(request, "result.html", template_payload)
        _mark("render")
        _log_stages("html")
        _cid = payload.get("conversation_id")
        if _cid:
            _resp.headers["X-Conversation-Id"] = str(_cid)
        return _resp

    return _simple_page("VibeLenz Result", payload.get("diagnosis", "Analysis complete."))


@app.get("/conversation/{conversation_id}/summary")
async def conversation_summary(conversation_id: str):
    """
    Phase 1: return summary of a conversation for the 'Continue last' UI.
    Returns batch_count and the last frozen batch read. Fails closed: on any
    error or missing conversation, returns status=not_found with empty data
    so the frontend can fall back to treating it as a new conversation.
    """
    try:
        from app.db import get_conversation_batches
        batches = get_conversation_batches(conversation_id)
        if not batches:
            return JSONResponse({"status": "not_found", "conversation_id": conversation_id, "batch_count": 0})
        last = batches[-1]
        # Outcome Engine: surface the open prediction so the frontend can ask
        # "what happened since?" on continue-last. Fail-closed to None.
        _open_pred = None
        try:
            from app.db import get_open_prediction
            _open_pred = get_open_prediction(conversation_id)
        except Exception as _op_err:
            logger.warning(f"open prediction fetch skipped: {_op_err}")
        return JSONResponse({
            "status": "ok",
            "conversation_id": conversation_id,
            "batch_count": len(batches),
            "last_batch": last,
            "all_batches": batches,
            "open_prediction": _open_pred,
        })
    except Exception as e:
        logger.warning(f"conversation_summary failed: {e}")
        return JSONResponse({"status": "error", "conversation_id": conversation_id, "batch_count": 0})


@app.post("/outcome")
async def outcome(request: Request):
    """
    Outcome Engine Phase 1: record what actually happened, attached to the
    latest open prediction for the conversation. Raw outcome only — no
    scoring at write time. Fail-closed: always returns ok so the frontend
    never breaks on a capture failure.
    """
    try:
        body = await request.json()
        conversation_id = str(body.get("conversation_id", ""))[:64]
        outcome_val = str(body.get("outcome", ""))[:40]
        if not conversation_id:
            return JSONResponse(status_code=422, content={"error": "invalid_outcome"})
        # Only accept answers that fit the open prediction (e.g. a safety read never
        # takes a "warmed up" answer). Fail-closed: no open prediction -> reject.
        from app.db import get_open_prediction, record_outcome
        from app.outcome_scoring import allowed_outcomes
        _open = get_open_prediction(conversation_id) or {}
        if outcome_val not in allowed_outcomes(_open.get("prediction_type")):
            return JSONResponse(status_code=422, content={"error": "invalid_outcome"})
        _recorded = record_outcome(conversation_id, outcome_val, source="continue_last")
        logger.info(f"[outcome] conv={conversation_id} outcome={outcome_val} recorded={_recorded}")
        return JSONResponse({"status": "ok", "recorded": _recorded})
    except Exception as e:
        logger.warning(f"[outcome] error: {e}")
        return JSONResponse({"status": "ok", "recorded": False})


# Per-image vision OCR concurrency. Each screenshot costs one vision call, and before
# 2026-11-22 those ran one after another: a 5-screenshot read made 5 serial calls and
# took about a minute. Bounded so a large upload cannot burst the API into rate
# limiting. 1 restores the old serial behaviour without a redeploy.
def _ocr_concurrency() -> int:
    try:
        n = int(os.environ.get("VL_OCR_CONCURRENCY", "4") or 4)
    except (TypeError, ValueError):
        return 4
    return max(1, min(n, 8))


def _followup_enabled() -> bool:
    """/followup is OFF unless FOLLOWUP_ENABLED is truthy. Read per request so ops (and tests) can flip it
    without a restart. Off because this is the one path where model prose reaches the user behind only a
    phrase filter (audit 2026-11-16); the JSON-validated reply engine is unaffected."""
    return os.environ.get("FOLLOWUP_ENABLED", "").strip().lower() in ("1", "true", "yes", "on")


@app.post("/followup")
async def followup(request: Request):
    """
    Post-analysis follow-up Q&A ("Ask about this read").
    Context is loaded server-side by request_id from the analyses table —
    never trusted from the client. Hard limits: MAX_FOLLOWUP_QUESTIONS per
    analysis, MAX_FOLLOWUP_CHARS per question. Injection-guarded. Lane-aware:
    FRAUD/COERCION_RISK analyses get a clinical protective voice; connection
    reads get the casual voice. Fail-closed: any error returns a safe
    'unavailable' message — no unfiltered LLM output, no page breakage.
    """
    if not _followup_enabled():
        return JSONResponse(status_code=404, content={
            "error": "followup_disabled",
            "message": "Follow-up questions aren't available right now.",
        })
    try:
        body = await request.json()
    except Exception:
        return JSONResponse(status_code=422, content={"error": "invalid_json"})

    request_id = str(body.get("request_id", ""))[:64]
    question = str(body.get("question", "")).strip()[:MAX_FOLLOWUP_CHARS]
    history = body.get("history", [])
    if not isinstance(history, list):
        history = []
    if not request_id or not question:
        return JSONResponse(status_code=422, content={"error": "missing_fields"})

    # Server-side cap: count prior user turns from submitted history.
    _prior_user_turns = len([
        h for h in history
        if isinstance(h, dict) and h.get("role") == "user" and str(h.get("content", "")).strip()
    ])
    _prior_user_turns = max(_prior_user_turns, _followup_used(request_id))
    if _prior_user_turns >= MAX_FOLLOWUP_QUESTIONS:
        return JSONResponse(status_code=429, content={
            "error": "question_limit",
            "message": "That's the limit for this read. Run a fresh analysis as the conversation develops.",
        })

    # Injection guard — same guard as every other text input path.
    from app.analyzer_combined import _check_prompt_injection, _sanitize_prohibited_claims
    _inj, _match = _check_prompt_injection(question)
    if _inj:
        logger.warning(f"[followup:{request_id}] prompt injection blocked: {_match!r}")
        return JSONResponse(status_code=422, content={
            "error": "blocked",
            "message": "That question can't be processed.",
        })

    # Load analysis context server-side.
    row = None
    try:
        from app.db import get_conn
        conn = get_conn()
        if conn:
            try:
                cur = conn.cursor()
                cur.execute("""
                    SELECT risk_score, risk_level, lane, primary_label, presentation_mode,
                           flags, positive_signals, conversation_text, relationship_type
                    FROM analyses WHERE request_id = %s
                """, (request_id,))
                row = cur.fetchone()
                cur.close()
            finally:
                conn.close()
    except Exception as e:
        logger.warning(f"[followup:{request_id}] context load failed: {e}")

    if not row:
        return JSONResponse(status_code=404, content={
            "error": "not_found",
            "message": "This analysis is no longer available for follow-up. Run a fresh one.",
        })

    _risk_score, _risk_level, _lane, _primary_label, _presentation_mode, \
        _flags, _positive_signals, _conversation_text, _relationship_type = row
    _lane = str(_lane or "BENIGN")
    _is_safety = _lane in ("FRAUD", "COERCION_RISK")

    import json as _json
    _context_block = (
        f"ANALYSIS CONTEXT (authoritative — do not contradict it):\n"
        f"Risk score: {_risk_score} ({_risk_level})\n"
        f"Lane: {_lane}\n"
        f"Primary read: {_primary_label}\n"
        f"Mode: {_presentation_mode}\n"
        f"Relationship type: {_relationship_type}\n"
        f"Signals: {_json.dumps(_flags if isinstance(_flags, list) else [])}\n"
        f"Positive signals: {_json.dumps(_positive_signals if isinstance(_positive_signals, list) else [])}\n\n"
        f"THE CONVERSATION THAT WAS ANALYZED:\n{(_conversation_text or '')[:6000]}"
    )

    if _is_safety:
        _fu_system = (
            "You are VibeLenz's follow-up assistant. A safety analysis flagged this conversation "
            "as a fraud or coercion risk. Your job is to answer the user's follow-up questions "
            "clearly and protectively.\n"
            "RULES:\n"
            "- Never soften, walk back, or second-guess the risk finding. If asked 'but could it be fine?', "
            "explain why the flagged pattern matters and what independent verification would look like.\n"
            "- Be clinical, calm, and specific. No slang, no jokes.\n"
            "- Practical protective steps only: verify independently, do not send money or personal "
            "information, involve a trusted person, report to the platform.\n"
            "- Do not provide advice unrelated to this conversation and its risks. Redirect briefly.\n"
            "- Never diagnose people. Describe behavior patterns.\n"
            "- Under 130 words. Plain text only."
        )
    else:
        _fu_system = (
            "You are VibeLenz's follow-up assistant — the group chat's smartest friend, answering "
            "questions about a conversation that was just analyzed.\n"
            "RULES:\n"
            "- Ground every answer ONLY in the analyzed conversation and the analysis context. "
            "Quote or reference specific messages when you can.\n"
            "- Casual, current voice. Contractions. Natural dating vocabulary (vibe, energy, red flag, "
            "mixed signals) where it fits — never forced.\n"
            "- Casual voice, surgical read: stay sharp and specific. Make a call; don't hedge.\n"
            "- If asked something outside this conversation (general life advice, therapy, medical, "
            "legal, other people), say briefly that you only work with this conversation and steer back.\n"
            "- Never diagnose people (narcissist, toxic person) — name behaviors in the messages.\n"
            "- No deception coaching, no manipulation tactics, no messages designed to guilt or coerce.\n"
            "- Under 130 words. Plain text only."
        )

    # Build message list: bounded history + current question.
    _messages = []
    for h in history[-8:]:
        if not isinstance(h, dict):
            continue
        _role = "user" if h.get("role") == "user" else "assistant"
        _content = str(h.get("content", ""))[:MAX_FOLLOWUP_CHARS * 2].strip()
        if _content:
            _messages.append({"role": _role, "content": _content})
    _messages.append({"role": "user", "content": question})

    try:
        import anthropic
        _api_key = os.environ.get("ANTHROPIC_API_KEY", "")
        if not _api_key:
            raise RuntimeError("ANTHROPIC_API_KEY not set")
        from app.llm_util import client_kwargs, logged_create, sdk_kwargs, sdk_text
        _client = anthropic.Anthropic(api_key=_api_key, **client_kwargs())
        _fu_model = os.environ.get("VL_FOLLOWUP_MODEL", "claude-haiku-4-5-20251001")
        if not _followup_take(request_id):
            return JSONResponse(status_code=429, content={
                "error": "question_limit",
                "message": "That's the limit for this read. Run a fresh analysis as the conversation develops.",
            })
        # Blocking network call: run it off the event loop so other visitors aren't stalled.
        _msg = await run_in_threadpool(
            logged_create, _client, "followup",
            model=_fu_model,
            max_tokens=400,
            system=_fu_system + "\n\n" + _context_block,
            messages=_messages,
            **sdk_kwargs(_fu_model),
        )
        _answer = sdk_text(_msg)
        _answer = _sanitize_prohibited_claims(_answer)
        logger.info(f"[followup:{request_id}] q#{_prior_user_turns + 1} lane={_lane} answered ({len(_answer)} chars)")
        return JSONResponse({
            "answer": _answer,
            "questions_used": _prior_user_turns + 1,
            "questions_limit": MAX_FOLLOWUP_QUESTIONS,
        })
    except Exception as e:
        logger.warning(f"[followup:{request_id}] LLM call failed: {e}")
        return JSONResponse(status_code=503, content={
            "error": "unavailable",
            "message": "Follow-up is unavailable right now — the analysis above still stands.",
        })


@app.post("/feedback")
async def feedback(request: Request):
    try:
        body = await request.json()
        request_id = str(body.get("request_id", ""))
        accurate = body.get("accurate")
        note = str(body.get("note", ""))
        if request_id and accurate is not None:
            log_feedback(request_id, bool(accurate), note)
            logger.info(f"[feedback] request_id={request_id} accurate={accurate}")
        return JSONResponse({"status": "ok"})
    except Exception as e:
        logger.warning(f"[feedback] parse error: {e}")
        return JSONResponse({"status": "ok"})


@app.post("/save")
async def save_analysis(request: Request):
    """Set or release the retention hold on one analysis.

    Authorised by the per-row save_token embedded in that analysis's own result
    page, not by visitor identity. email_visitors is deliberately not joined to
    analyses, and this endpoint does not introduce that link.

    Body: {request_id, save_token, hold: bool, training_consent: bool|null}

    "hold" is the retention flag. "training_consent" is a SEPARATE grant and is
    only ever set from its own explicit opt-in; omit it or send null to leave it
    untouched. Saving never implies consent to training use.

    Unlike /feedback, this does NOT return ok on failure. The UI must not show an
    item as saved unless it was. An unknown request_id, a bad token and a missing
    token all return the same 404, so the endpoint cannot be used to probe whether
    a request_id exists.
    """
    try:
        body = await request.json()
    except Exception:
        return JSONResponse(status_code=400, content={"status": "bad_request"})
    request_id = str(body.get("request_id") or "")
    save_token = str(body.get("save_token") or "")
    hold = bool(body.get("hold", True))
    consent = body.get("training_consent", None)
    if consent is not None:
        consent = bool(consent)
    try:
        from app.db import set_retention_hold
        outcome = set_retention_hold(request_id, save_token, hold,
                                     training_consent=consent,
                                     terms_version=TERMS_EFFECTIVE_DATE)
    except Exception as e:  # noqa: BLE001
        logger.warning(f"[save] failed: {type(e).__name__}")
        outcome = "error"
    # The token is never echoed back, and request_id is logged without it.
    logger.info(f"[save] request_id={request_id} hold={hold} consent={consent} -> {outcome}")
    if outcome == "ok":
        return JSONResponse({"status": "ok", "held": hold,
                             "training_consent": consent})
    if outcome == "not_found":
        return JSONResponse(status_code=404, content={"status": "not_found"})
    return JSONResponse(status_code=503, content={"status": "unavailable"})


@app.post("/log-session")
async def log_session(request: Request):
    try:
        await request.json()
        return JSONResponse({"status": "ok"})
    except Exception:
        return JSONResponse({"status": "ok"})
