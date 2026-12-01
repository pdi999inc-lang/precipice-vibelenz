from __future__ import annotations

import json
import logging
import os
import secrets
import uuid

logger = logging.getLogger("vibelenz.db")


def get_conn():
    try:
        import psycopg2
        url = os.environ.get("DATABASE_URL", "")
        if not url:
            return None
        return psycopg2.connect(url)
    except Exception as e:
        logger.warning(f"DB connection failed: {e}")
        return None


def init_db():
    """Idempotent. Safe to run on every startup. Adds missing columns without dropping data."""
    conn = get_conn()
    if not conn:
        logger.warning("init_db: no DB connection, skipping")
        return
    try:
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS analyses (
                id SERIAL PRIMARY KEY,
                request_id TEXT UNIQUE NOT NULL,
                created_at TIMESTAMPTZ DEFAULT NOW(),
                relationship_type TEXT,
                requested_mode TEXT,
                risk_score INTEGER,
                risk_level TEXT,
                primary_label TEXT,
                lane TEXT,
                presentation_mode TEXT,
                flags JSONB,
                positive_signals JSONB,
                conversation_text TEXT,
                feedback_accurate BOOLEAN DEFAULT NULL,
                feedback_note TEXT DEFAULT NULL,
                feedback_at TIMESTAMPTZ DEFAULT NULL
            )
        """)
        for column_sql in [
            "ALTER TABLE analyses ADD COLUMN IF NOT EXISTS analysis_mode TEXT",
            "ALTER TABLE analyses ADD COLUMN IF NOT EXISTS llm_enriched BOOLEAN DEFAULT NULL",
            "ALTER TABLE analyses ADD COLUMN IF NOT EXISTS llm_error TEXT",
            "ALTER TABLE analyses ADD COLUMN IF NOT EXISTS degraded BOOLEAN DEFAULT FALSE",
            "ALTER TABLE analyses ADD COLUMN IF NOT EXISTS user_side TEXT",
            "ALTER TABLE analyses ADD COLUMN IF NOT EXISTS other_gender TEXT",
            "ALTER TABLE analyses ADD COLUMN IF NOT EXISTS utm_source TEXT",
            "ALTER TABLE analyses ADD COLUMN IF NOT EXISTS utm_medium TEXT",
            "ALTER TABLE analyses ADD COLUMN IF NOT EXISTS utm_campaign TEXT",
            # --- WP3 save / retention (2026-11-22) ---
            # retention_hold_at: set when the visitor saves. The retention sweep skips
            # any row with it set, and that row's dependents. Holds do not expire
            # (decided 2026-11-22); releasing one clears the column.
            "ALTER TABLE analyses ADD COLUMN IF NOT EXISTS retention_hold_at TIMESTAMPTZ DEFAULT NULL",
            # training_consent_at: a SEPARATE grant from saving. Saving means "keep this
            # for me"; this column means "you may use it to improve VibeLenz". Never set
            # by the save action alone.
            "ALTER TABLE analyses ADD COLUMN IF NOT EXISTS training_consent_at TIMESTAMPTZ DEFAULT NULL",
            # training_consent_terms: the ToS effective date in force when consent was
            # given, so a later ToS revision cannot retroactively reinterpret it.
            "ALTER TABLE analyses ADD COLUMN IF NOT EXISTS training_consent_terms TEXT DEFAULT NULL",
            # save_token: per-row capability token, issued at insert and embedded in that
            # analysis's own result page. It is what authorises POST /save.
            # email_visitors is DELIBERATELY not joined to analyses (see its _SCHEMA note),
            # so there is no visitor identity to authorise against and none is introduced.
            "ALTER TABLE analyses ADD COLUMN IF NOT EXISTS save_token TEXT DEFAULT NULL",
            # user_age_band: optional front-door age range (app/age_voice.py), e.g. "45-54",
            # or "unspecified" when skipped. A range, never an exact age or birth date.
            # Under-18 attempts never reach this table. Disclosed on /privacy.
            "ALTER TABLE analyses ADD COLUMN IF NOT EXISTS user_age_band TEXT DEFAULT NULL",
        ]:
            try:
                cur.execute(column_sql)
            except Exception as e:
                logger.warning(f"Column add skipped ({column_sql}): {e}")
        # --- Phase 1: multi-session conversation continuity (anonymous, device-local) ---
        # Additive only. No FK constraints to avoid insert-ordering failures under load.
        cur.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                conversation_id TEXT PRIMARY KEY,
                created_at      TIMESTAMPTZ DEFAULT NOW(),
                last_updated    TIMESTAMPTZ DEFAULT NOW(),
                relationship_type TEXT,
                user_email      TEXT DEFAULT NULL,
                expires_at      TIMESTAMPTZ DEFAULT (NOW() + INTERVAL '30 days'),
                batch_count     INTEGER DEFAULT 0
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS conversation_batches (
                id              SERIAL PRIMARY KEY,
                conversation_id TEXT NOT NULL,
                request_id      TEXT,
                batch_number    INTEGER NOT NULL,
                ocr_text        TEXT,
                risk_score      INTEGER,
                risk_level      TEXT,
                primary_label   TEXT,
                created_at      TIMESTAMPTZ DEFAULT NOW()
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_conv_batches_cid
            ON conversation_batches (conversation_id, batch_number)
        """)
        # --- Outcome Engine Phase 1: falsifiable predictions + outcome capture ---
        # Additive only. Accuracy metrics are INTERNAL-ONLY until sample size
        # justifies any user-facing claim. Fail-closed like everything here.
        cur.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id              SERIAL PRIMARY KEY,
                request_id      TEXT,
                conversation_id TEXT NOT NULL,
                prediction_type TEXT NOT NULL,
                predicted_value TEXT NOT NULL,
                window_days     INTEGER DEFAULT 7,
                created_at      TIMESTAMPTZ DEFAULT NOW(),
                outcome         TEXT DEFAULT NULL,
                outcome_at      TIMESTAMPTZ DEFAULT NULL,
                outcome_source  TEXT DEFAULT NULL
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_predictions_conv
            ON predictions (conversation_id, created_at)
        """)
        # WP2b: one row per AI call. No conversation content; joins to analyses by request_id.
        cur.execute("""
            CREATE TABLE IF NOT EXISTS llm_call_log (
                id            SERIAL PRIMARY KEY,
                request_id    TEXT,
                call_site     TEXT NOT NULL,
                lane          TEXT,
                path          TEXT,
                n_images      INTEGER,
                model         TEXT,
                input_tokens  INTEGER,
                output_tokens INTEGER,
                latency_ms    INTEGER,
                status        TEXT,
                created_at    TIMESTAMPTZ DEFAULT NOW()
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_llm_call_log_req
            ON llm_call_log (request_id)
        """)
        conn.commit()
        cur.close()
        logger.info("DB initialized")
    except Exception as e:
        logger.warning(f"DB init failed: {e}")
    finally:
        conn.close()


def log_llm_call(request_id: str, call_site: str, model=None, input_tokens=None, output_tokens=None,
                 latency_ms=None, status: str = "ok", lane=None, path=None, n_images=None) -> None:
    """One row per AI call (WP2b). Call site, model, token counts, latency, status: NO conversation
    content, ever. Best-effort: logs a warning and returns on any failure; never raises."""
    conn = get_conn()
    if not conn:
        return
    try:
        cur = conn.cursor()
        cur.execute("""
            INSERT INTO llm_call_log
                (request_id, call_site, lane, path, n_images, model, input_tokens, output_tokens,
                 latency_ms, status)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """, (str(request_id)[:64], str(call_site)[:20], lane, path, n_images,
              (str(model)[:60] if model else None), input_tokens, output_tokens, latency_ms,
              str(status)[:12]))
        conn.commit()
        cur.close()
    except Exception as e:
        logger.warning(f"llm_call_log insert failed: {e}")
    finally:
        try:
            conn.close()
        except Exception:
            pass


def set_llm_call_lane(request_id: str, lane: str) -> None:
    """Backfill the lane on a request's rows once classification is known. Best-effort."""
    conn = get_conn()
    if not conn:
        return
    try:
        cur = conn.cursor()
        cur.execute("UPDATE llm_call_log SET lane = %s WHERE request_id = %s AND lane IS NULL",
                    (str(lane)[:40], str(request_id)[:64]))
        conn.commit()
        cur.close()
    except Exception as e:
        logger.warning(f"llm_call_log lane backfill failed: {e}")
    finally:
        try:
            conn.close()
        except Exception:
            pass


_AGE_BANDS_DB = {"18-24", "25-34", "35-44", "45-54", "55-64", "65+", "unspecified"}


def _age_band_for_db(band) -> str:
    """Only a known range or 'unspecified' is ever written. under_18 never gets here
    (main.py refuses the read first); anything else is stored as 'unspecified'."""
    return band if isinstance(band, str) and band in _AGE_BANDS_DB else "unspecified"


def log_analysis(payload: dict, conversation_text: str = "",
                 utm_source: str = "", utm_medium: str = "", utm_campaign: str = "",
                 analysis_mode: str = ""):
    # Capability token for POST /save. Returned to the caller so main.py can embed it
    # in this analysis's own result page. None means no save control is offered, which
    # is the correct degraded behaviour: a dead button is worse than no button.
    save_token = secrets.token_urlsafe(32)
    conn = get_conn()
    if not conn:
        return None
    try:
        cur = conn.cursor()
        cur.execute("""
            INSERT INTO analyses (
                request_id, relationship_type, requested_mode,
                risk_score, risk_level, primary_label, lane,
                presentation_mode, flags, positive_signals, conversation_text,
                analysis_mode, llm_enriched, llm_error, degraded,
                user_side, other_gender,
                utm_source, utm_medium, utm_campaign,
                save_token, user_age_band
            ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
            ON CONFLICT (request_id) DO NOTHING
        """, (
            payload.get("request_id"),
            payload.get("relationship_type", "stranger"),
            payload.get("requested_mode", "risk"),
            payload.get("risk_score"),
            payload.get("risk_level"),
            payload.get("primary_label"),
            payload.get("lane"),
            payload.get("presentation_mode"),
            json.dumps(payload.get("flags", [])),
            json.dumps(payload.get("positive_signals", [])),
            conversation_text[:8000] if conversation_text else "",
            payload.get("analysis_mode"),
            payload.get("llm_enriched"),
            payload.get("llm_error"),
            bool(payload.get("degraded", False)),
            payload.get("user_side"),
            payload.get("other_gender"),
            utm_source or None,
            utm_medium or None,
            utm_campaign or None,
            save_token,
            _age_band_for_db(payload.get("user_age_band")),
        ))
        inserted = cur.rowcount
        conn.commit()
        cur.close()
        # ON CONFLICT DO NOTHING: a replayed request_id inserts no row, so the token
        # we generated was never stored and must not be handed out.
        return save_token if inserted else None
    except Exception as e:
        logger.warning(f"DB log failed: {e}")
        return None
    finally:
        conn.close()


def log_feedback(request_id: str, accurate: bool, note: str = ""):
    conn = get_conn()
    if not conn:
        return
    try:
        cur = conn.cursor()
        cur.execute("""
            UPDATE analyses
            SET feedback_accurate = %s,
                feedback_note = %s,
                feedback_at = NOW()
            WHERE request_id = %s
        """, (accurate, note[:2000] if note else "", request_id))
        rows = cur.rowcount
        conn.commit()
        cur.close()
        if rows == 0:
            logger.warning(f"Feedback received for unknown request_id: {request_id}")
    except Exception as e:
        logger.warning(f"DB feedback failed: {e}")
    finally:
        conn.close()


# ===========================================================================
# WP3: save / retention hold (2026-11-22)
#
# Authorisation is by per-row capability token, NOT by visitor identity.
# email_visitors is deliberately not joined to analyses (see its _SCHEMA note in
# app/email_reminders.py) so that a dump of visitor emails reveals no conversation
# content. Adding a visitor_id column here would reverse that, so the token the
# result page already carries is used instead. A visitor can therefore hold only an
# analysis whose own result page they were served, and no new linkage is created.
#
# Saving and granting training use are SEPARATE grants. set_retention_hold never
# sets training_consent_at as a side effect of a save.
# ===========================================================================

def set_retention_hold(request_id: str, save_token: str, hold: bool,
                       training_consent: bool = None,
                       terms_version: str = "") -> str:
    """Set or release the retention hold on one analysis.

    Returns "ok", "not_found" or "error". "not_found" covers an unknown
    request_id, a token mismatch and a missing token alike, so the endpoint
    cannot be used to probe whether a request_id exists.

    training_consent: None leaves the consent columns untouched. True records
    consent with the ToS version in force. False withdraws it.
    """
    if not request_id or not save_token:
        return "not_found"
    conn = get_conn()
    if not conn:
        return "error"
    try:
        cur = conn.cursor()
        sets = ["retention_hold_at = " + ("NOW()" if hold else "NULL")]
        params = []
        if training_consent is True:
            sets.append("training_consent_at = NOW()")
            sets.append("training_consent_terms = %s")
            params.append((terms_version or "")[:64])
        elif training_consent is False:
            sets.append("training_consent_at = NULL")
            sets.append("training_consent_terms = NULL")
        params.extend([request_id, save_token])
        cur.execute(
            "UPDATE analyses SET " + ", ".join(sets) +
            " WHERE request_id = %s AND save_token = %s AND save_token IS NOT NULL",
            tuple(params))
        rows = cur.rowcount
        conn.commit()
        cur.close()
        return "ok" if rows else "not_found"
    except Exception as e:
        logger.warning(f"DB retention hold failed: {e}")
        return "error"
    finally:
        conn.close()


# ===========================================================================
# Phase 1: Multi-session conversation continuity (anonymous, device-local)
# All functions fail closed: on any error, log and return a safe default so
# that a continuity failure degrades to single-batch analysis and never
# blocks a read.
# ===========================================================================

def get_or_create_conversation(conversation_id: str = "",
                               relationship_type: str = "stranger",
                               user_email: str = None) -> dict:
    """
    Return existing non-expired conversation, or create a new one.
    Returns dict: {conversation_id, batch_count, is_new}.
    On DB failure returns a safe ephemeral dict with a fresh id so the
    caller can still proceed without continuity.
    """
    new_id = conversation_id or str(uuid.uuid4())
    safe_default = {"conversation_id": new_id, "batch_count": 0, "is_new": True}
    conn = get_conn()
    if not conn:
        return safe_default
    try:
        cur = conn.cursor()
        row = None
        if conversation_id:
            cur.execute("""
                SELECT conversation_id, batch_count
                FROM conversations
                WHERE conversation_id = %s AND expires_at > NOW()
            """, (conversation_id,))
            row = cur.fetchone()
        if row:
            cur.execute("""
                UPDATE conversations SET last_updated = NOW()
                WHERE conversation_id = %s
            """, (conversation_id,))
            conn.commit()
            cur.close()
            return {"conversation_id": row[0], "batch_count": int(row[1] or 0), "is_new": False}
        # Create new (either none provided, or prior expired/not found)
        cur.execute("""
            INSERT INTO conversations (conversation_id, relationship_type, user_email)
            VALUES (%s, %s, %s)
            ON CONFLICT (conversation_id) DO UPDATE SET last_updated = NOW()
        """, (new_id, relationship_type, user_email))
        conn.commit()
        cur.close()
        return {"conversation_id": new_id, "batch_count": 0, "is_new": True}
    except Exception as e:
        logger.warning(f"get_or_create_conversation failed: {e}")
        return safe_default
    finally:
        conn.close()


def get_accumulated_context(conversation_id: str, char_cap: int = 6000) -> str:
    """
    Concatenate all prior batch OCR text for this conversation, oldest first.
    Truncate from the FRONT if over char_cap (keep most recent context).
    On failure returns "" so analysis proceeds on the new batch alone.
    """
    if not conversation_id:
        return ""
    conn = get_conn()
    if not conn:
        return ""
    try:
        cur = conn.cursor()
        cur.execute("""
            SELECT ocr_text FROM conversation_batches
            WHERE conversation_id = %s
            ORDER BY batch_number ASC
        """, (conversation_id,))
        rows = cur.fetchall()
        cur.close()
        joined = "\n\n".join((r[0] or "") for r in rows if r and r[0])
        if len(joined) > char_cap:
            joined = joined[-char_cap:]
        return joined
    except Exception as e:
        logger.warning(f"get_accumulated_context failed: {e}")
        return ""
    finally:
        conn.close()


def save_batch(conversation_id: str, request_id: str, ocr_text: str,
               risk_score: int, risk_level: str, primary_label: str) -> int:
    """
    Insert a new frozen batch row and increment the conversation batch_count.
    The stored score is immutable — never updated by future visits.
    Returns the assigned batch_number, or 0 on failure.
    """
    if not conversation_id:
        return 0
    conn = get_conn()
    if not conn:
        return 0
    try:
        cur = conn.cursor()
        cur.execute("""
            SELECT COALESCE(MAX(batch_number), 0) FROM conversation_batches
            WHERE conversation_id = %s
        """, (conversation_id,))
        next_num = int((cur.fetchone() or [0])[0] or 0) + 1
        cur.execute("""
            INSERT INTO conversation_batches
                (conversation_id, request_id, batch_number, ocr_text,
                 risk_score, risk_level, primary_label)
            VALUES (%s,%s,%s,%s,%s,%s,%s)
        """, (
            conversation_id, request_id, next_num,
            (ocr_text or "")[:8000], risk_score, risk_level, primary_label,
        ))
        cur.execute("""
            UPDATE conversations
            SET batch_count = %s, last_updated = NOW()
            WHERE conversation_id = %s
        """, (next_num, conversation_id))
        conn.commit()
        cur.close()
        return next_num
    except Exception as e:
        logger.warning(f"save_batch failed: {e}")
        return 0
    finally:
        conn.close()


def get_conversation_batches(conversation_id: str) -> list:
    """
    Return all frozen batch scores oldest first, for trend display.
    Each item: {batch_number, risk_score, risk_level, primary_label, created_at}.
    On failure returns [].
    """
    if not conversation_id:
        return []
    conn = get_conn()
    if not conn:
        return []
    try:
        cur = conn.cursor()
        cur.execute("""
            SELECT batch_number, risk_score, risk_level, primary_label, created_at
            FROM conversation_batches
            WHERE conversation_id = %s
            ORDER BY batch_number ASC
        """, (conversation_id,))
        rows = cur.fetchall()
        cur.close()
        return [
            {
                "batch_number": int(r[0]),
                "risk_score": r[1],
                "risk_level": r[2],
                "primary_label": r[3],
                "created_at": r[4].isoformat() if r[4] else None,
            }
            for r in rows
        ]
    except Exception as e:
        logger.warning(f"get_conversation_batches failed: {e}")
        return []
    finally:
        conn.close()


# ===========================================================================
# Outcome Engine Phase 1: predictions + outcome capture
# The system emits one falsifiable prediction per analysis (derived
# deterministically from existing payload fields — no new engine) and records
# what actually happened, captured on the user's next visit via the
# continue-last flow. All accuracy math stays internal until sample size
# justifies any user-facing claim. Every function fails closed.
# ===========================================================================

def save_prediction(conversation_id: str, request_id: str,
                    prediction_type: str, predicted_value: str,
                    window_days: int = 7) -> bool:
    """Store one falsifiable prediction for this analysis. Fail-closed: False on any error."""
    if not conversation_id or not prediction_type:
        return False
    conn = get_conn()
    if not conn:
        return False
    try:
        cur = conn.cursor()
        cur.execute("""
            INSERT INTO predictions
                (conversation_id, request_id, prediction_type, predicted_value, window_days)
            VALUES (%s,%s,%s,%s,%s)
        """, (conversation_id, request_id, prediction_type[:40], predicted_value[:80], int(window_days)))
        conn.commit()
        cur.close()
        return True
    except Exception as e:
        logger.warning(f"save_prediction failed: {e}")
        return False
    finally:
        conn.close()


def get_open_prediction(conversation_id: str) -> dict | None:
    """
    Latest prediction for this conversation with no recorded outcome.
    Returns {prediction_type, predicted_value, window_days, created_at} or None.
    """
    if not conversation_id:
        return None
    conn = get_conn()
    if not conn:
        return None
    try:
        cur = conn.cursor()
        cur.execute("""
            SELECT prediction_type, predicted_value, window_days, created_at
            FROM predictions
            WHERE conversation_id = %s AND outcome IS NULL
            ORDER BY created_at DESC
            LIMIT 1
        """, (conversation_id,))
        row = cur.fetchone()
        cur.close()
        if not row:
            return None
        return {
            "prediction_type": row[0],
            "predicted_value": row[1],
            "window_days": int(row[2] or 7),
            "created_at": row[3].isoformat() if row[3] else None,
        }
    except Exception as e:
        logger.warning(f"get_open_prediction failed: {e}")
        return None
    finally:
        conn.close()


def record_outcome(conversation_id: str, outcome: str,
                   source: str = "continue_last") -> bool:
    """
    Attach an observed outcome to the latest open prediction for this
    conversation. Stores the raw outcome only — hit/miss scoring is computed
    offline by scripts/score_outcomes.py (rules in app/outcome_scoring.py),
    never at write time. Fail-closed: False on any error.
    """
    if not conversation_id or not outcome:
        return False
    conn = get_conn()
    if not conn:
        return False
    try:
        cur = conn.cursor()
        cur.execute("""
            UPDATE predictions
            SET outcome = %s, outcome_at = NOW(), outcome_source = %s
            WHERE id = (
                SELECT id FROM predictions
                WHERE conversation_id = %s AND outcome IS NULL
                ORDER BY created_at DESC
                LIMIT 1
            )
        """, (outcome[:40], source[:40], conversation_id))
        rows = cur.rowcount
        conn.commit()
        cur.close()
        return rows > 0
    except Exception as e:
        logger.warning(f"record_outcome failed: {e}")
        return False
    finally:
        conn.close()
