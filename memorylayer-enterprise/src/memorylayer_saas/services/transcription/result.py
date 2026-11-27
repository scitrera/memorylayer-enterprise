# SPDX-FileCopyrightText: 2026 Scitrera LLC
# SPDX-License-Identifier: AGPL-3.0-only

"""Normalization of the embed-server ``POST /v1/transcribe`` response.

The wire shape is the embed-server's ``TranscriptionResponse``::

    {"results": [{"page_index": 0, "content": "...", "success": true,
                  "model_used": "...", "provider_used": "...", "attempts": [...]}],
     "stats": {...}}

Both ingestion paths (the ``document_transcribe`` task and the monolithic
``IngestionService._transcribe_pages``) previously dug into that dict inline,
and both read a shape the server has never emitted -- ``result["pages"]`` with
``page_number`` / ``model`` keys. ``dict.get("pages", [])`` yields an empty
list, so the loop body never ran and **no page was ever assigned a transcript**,
silently: no exception, no warning, just ``0/N pages transcribed``. Both unit
suites mocked ``transcribe_pages`` with the same imagined shape, so the seam
drifted with green tests.

Normalizing in one place is the fix and the guard: the wire shape is now read
once, and the callers consume typed records.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .regions import PageRegion, extract_grounded_page


@dataclass(frozen=True)
class TranscribedPage:
    """One successfully transcribed page.

    ``request_index`` is the page's position **within the request batch**, not
    its ``page_no`` in the document -- the embed server numbers pages 0-based
    per call, and pages are sent in fixed-size batches, so the two diverge after
    the first batch.

    ``regions`` is the page's layout segmentation when the provider produced one
    (grounded OCR models do, including embed-server responses carrying
    a raw transcript and output contract). It is retained so callers can act on
    structure the transcript cannot carry -- most importantly the figure boxes,
    which are the only handle on illustrations the model emits no text for.
    """

    request_index: int
    content: str
    model: str | None
    regions: tuple[PageRegion, ...] = field(default_factory=tuple)
    #: Caption per 1-based figure number, when captioning ran. Kept alongside
    #: the transcript (rather than only inside its ``[figure N: ...]`` marker)
    #: so the persisted figure record can carry it without re-parsing text.
    figure_captions: dict[int, str] = field(default_factory=dict)
    raw_content: str = ""
    provider: str = ""
    output_contract: str = ""
    #: Counterclockwise rotation used for OCR; regions are mapped to the original image.
    rotation_degrees: int = 0

    @property
    def figures(self) -> tuple[PageRegion, ...]:
        """Figure regions, in page order. Croppable via :mod:`.figures`."""
        return tuple(r for r in self.regions if r.is_figure)


class TranscribedPages(list[TranscribedPage]):
    """Successful transcripts plus safe per-request provider diagnostics, including failures."""
    def __init__(self, pages=(), *, attempts=None):
        super().__init__(pages)
        self.attempts = attempts or {}


def safe_attempts(attempts):
    """Retain classifications and counts, never provider error strings or source content."""
    results = []
    for attempt in attempts[:16]:
        get = attempt.get if isinstance(attempt, dict) else lambda k, default=None: getattr(attempt, k, default)
        error = str(get("error") or "").lower()
        reason = str(get("finish_reason") or "unknown")
        code = ""
        if not get("success", False):
            if "token limit" in error or reason in {"length", "max_tokens"}:
                code = "token_limit"
            elif "timeout" in error or "timed out" in error:
                code = "timeout"
            elif "empty" in error:
                code = "empty_output"
            elif "repet" in error:
                code = "repetitive_output"
            else:
                code = "provider_failure"
        results.append({"provider": str(get("provider") or "")[:128],
            "model": str(get("model") or "")[:128], "success": bool(get("success", False)),
            "finish_reason": reason if reason in {"stop", "length", "max_tokens", "end_turn", "error", "unknown"} else "other",
            "code": code, "latency_ms": get("latency_ms", 0),
            "tokens_in": get("tokens_in", 0), "tokens_out": get("tokens_out", 0)})
    return results


def pages_from_embed_server_response(result: dict) -> list[TranscribedPage]:
    """Extract the successfully transcribed pages from a ``/v1/transcribe`` body.

    Pages the cascade failed on are **omitted** rather than returned. On total
    failure the server substitutes the literal string
    ``"**Transcription Failed for this page**"`` as ``content`` and sets
    ``success: false``; persisting that as a page transcript would put a failure
    marker into blob storage, the page record, and every memory derived from it.
    Omitting it leaves ``transcript`` as ``None`` -- the same state as
    "not transcribed yet", which the downstream image-embed and gap-analysis
    paths already handle.

    Malformed or non-dict entries are skipped rather than raising: one bad page
    in a batch should not fail the whole document.
    """
    pages = TranscribedPages()
    for entry in result.get("results") or ():
        if not isinstance(entry, dict):
            continue
        index = entry.get("page_index")
        if isinstance(index, int) and not isinstance(index, bool) and index >= 0:
            attempts = entry.get("attempts")
            pages.attempts[index] = safe_attempts(attempts) if isinstance(attempts, list) else []
        if not entry.get("success"):
            continue
        content = entry.get("content")
        regions = []
        raw = entry.get("raw_content")
        if entry.get("output_contract") in {"unlimited_ocr", "deepseek_ocr"} and isinstance(raw, str):
            content, regions = extract_grounded_page(raw)
        if not isinstance(index, int) or isinstance(index, bool) or index < 0 or not isinstance(content, str) or not content:
            continue
        pages.append(
            TranscribedPage(
                request_index=index,
                content=content,
                model=entry.get("model_used"),
                regions=tuple(regions),
                raw_content=raw if isinstance(raw, str) else content,
                provider=entry.get("provider_used") or "",
                output_contract=entry.get("output_contract") or "",
            )
        )
    return pages
