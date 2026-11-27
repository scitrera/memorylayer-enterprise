# Durable upload handoff and OCR recovery

Upload finalization commits the blob, then waits for Aether to acknowledge the
`doc_added` task. The task uses an idempotency key derived from workspace, VFS
reference and content hash. The VFS entry stores `upload_ingestion_task_id` only
after acknowledgement. If that response is lost, retry finalization against the
same entry: successful bytes are retained and the same task key is reused.
`skip_ingest` commits attachments without creating ingestion work.

The distributed transcription phase saves individual pages as they finish. A
failed page cannot discard successful siblings, and retries send only pages
without usable transcripts. `document_pages.transcript_attempts` records the job,
attempt count, total attempts, sanitized provider diagnostics and the last six
outcomes. No provider error body or source text belongs in those diagnostics.
There are six page attempts per preparation job; the phase uses Aether exponential
backoff, matching its six-attempt budget. A new explicit preparation job starts a
new bounded budget while retaining prior successful transcripts.

Retryable OCR failures keep the document processing and propagate to Aether.
Exhausted pages mark the document/job failed without scheduling embedding or
publishing a fake failure transcript. `metadata.preparation_error` records phase,
one-based page numbers, retryability and an actionable message. Page status adds
`filename`, `missing_transcript_pages`, `preparation_error` and
`recovery_exhausted` so clients can distinguish progress from a blocked document.

`POST /v1/documents/{id}/verify?workspace_id=...&automatic=true` performs scoped
gap recovery with automatic cross-job caps and terminal markers enforced. Omitting
`automatic` is an explicit user/operator retry that can clear terminal markers.
Both require document-write authority in the supplied workspace, retain CAS
protection for in-flight documents, and honor disabled fact decomposition.

Document metadata updates map the public `metadata` field to the SQLAlchemy
`meta` column before attribute lookup. Looking up `metadata` first accidentally
matches SQLAlchemy's inherited schema object and loses JSONB recovery counters.
A real ORM round-trip regression test covers this mapping.

## Whole-page orientation recovery

When the configured OCR provider chain fails with a token limit, empty output or
repetitive output, ingestion retries the complete page at 180°, then 90° and 270°
counterclockwise, stopping at the first usable transcript. Successful pages incur
no extra requests. There is no tiling, no output-budget change and no additional
orientation model dependency. Existing provider concurrency limits still apply.
Transport/auth/provider outages do not trigger extra orientation attempts.

The stored source image remains unchanged. Recovered layout boxes are mapped back
to its coordinate system before figure cropping or source highlighting. Layout
metadata records `ocr_rotation_degrees` and the raw OCR coordinate space; saved raw
output retains the provider's actual rotated-image coordinates. Page diagnostics
record each recovery angle. This is bounded recovery, not a guarantee that every
scan is legible; the existing page-attempt budget and actionable failure reporting
still apply if all orientations fail.
