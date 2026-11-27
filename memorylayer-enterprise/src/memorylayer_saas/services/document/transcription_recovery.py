# SPDX-License-Identifier: AGPL-3.0-only
"""Persist page outcomes before letting the task engine retry missing pages."""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import httpx

MAX_PAGE_ATTEMPTS = 6


class RetryableTranscriptionError(RuntimeError):
    """The durable task can retry; successfully stored pages are not replayed."""


def failure_code(error):
    if isinstance(error, BaseExceptionGroup):
        codes = {failure_code(child) for child in error.exceptions}
        return next(iter(codes)) if len(codes) == 1 else "ocr_transport_error"
    if isinstance(error, (TimeoutError, httpx.TimeoutException)):
        return "ocr_timeout"
    if isinstance(error, httpx.HTTPStatusError):
        return "ocr_http_%d" % error.response.status_code
    return "ocr_transport_error"


def failure_message(code):
    if code in {"ocr_timeout", "ocr_http_504"}:
        return "The OCR service timed out."
    if code == "ocr_no_usable_transcript":
        return "The OCR service returned no usable transcript."
    return "The OCR request failed."


async def transcribe_page(transcription, image, page, job_id, system_prompt):
    """One request cannot discard successful siblings; never persist response text as an error."""
    previous = dict(page.transcript_attempts or {})
    attempt = previous.get("attempt", 0) if previous.get("job_id") == job_id else 0
    if attempt >= MAX_PAGE_ATTEMPTS:
        return None, {**previous, "retryable": False}
    details = {"job_id": job_id, "attempt": attempt + 1,
               "total_attempts": int(previous.get("total_attempts", 0)) + 1,
               "updated_at": datetime.now(timezone.utc).isoformat()}
    try:
        results = await transcription.transcribe_pages([image], system_prompt=system_prompt)
        details["providers"] = getattr(results, "attempts", {}).get(0, [])
        result = next((r for r in results if r.request_index == 0 and r.content and r.content.strip()), None)
        code = "ocr_no_usable_transcript" if result is None else ""
    except asyncio.CancelledError:
        raise
    except Exception as error:
        result, code = None, failure_code(error)
    details.update(state="succeeded" if result else "failed", code=code,
                   retryable=not result and details["attempt"] < MAX_PAGE_ATTEMPTS)
    # Retain a bounded history even when a later attempt succeeds.
    details["history"] = (previous.get("history", []) + [{k: v for k, v in details.items() if k != "history"}])[-MAX_PAGE_ATTEMPTS:]
    return result, details
