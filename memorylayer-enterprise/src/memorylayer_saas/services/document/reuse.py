# SPDX-FileCopyrightText: 2026 Scitrera LLC
# SPDX-License-Identifier: AGPL-3.0-only
"""Reuse immutable extraction artifacts after an authorized, byte-identical upload.

Documents, VFS bindings, memories and embeddings remain workspace-owned. This
internal ingestion helper is not an endpoint for looking up another workspace's
files. Tenant identity comes from authoritative workspace rows, never payloads
or the legacy Document.tenant_id default.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import re
import uuid

from scitrera_app_framework import ext_parse_bool
from memorylayer_saas.models.document import Document, DocumentPage, DocumentStatus

PROFILE_KEY = "extraction_reuse_profile"
REUSE_KEY = "processing_reuse"


def extraction_profile(v, doc: Document) -> str:
    """No credentials/addresses: operators bump revision when hosted OCR changes."""
    policy = {
        "schema": 1,
        "revision": v.environ("MEMORYLAYER_DOCUMENT_REUSE_REVISION", default="1"),
        "render_dpi": v.environ("MEMORYLAYER_RENDER_DPI", default="150"),
        "transcription_service": v.environ("MEMORYLAYER_TRANSCRIPTION_SERVICE", default="embed_server"),
        "cascade": v.environ("MEMORYLAYER_TRANSCRIBE_CASCADE", default="unlimited"),
        "transcribe": v.environ("MEMORYLAYER_DOCUMENT_TRANSCRIBE_ENABLED", default=True, type_fn=ext_parse_bool),
        "system_prompt": doc.extraction_options.system_prompt,
        "document_type": doc.document_type.value,
    }
    for key in ("MEMORYLAYER_TRANSCRIBE_FIGURE_CAPTIONS", "MEMORYLAYER_TRANSCRIBE_FIGURE_CAPTION_MODEL",
                "MEMORYLAYER_TRANSCRIBE_FIGURE_CAPTION_INSTRUCTION"):
        policy[key] = v.environ(key, default=None)
    # Direct provider changes are visible locally; remote embed-server model
    # changes require the explicit cache revision above.
    for name in str(policy["cascade"]).split(","):
        prefix = "MEMORYLAYER_TRANSCRIBE_PROFILE_" + name.strip().upper() + "_"
        policy[name] = {key: v.environ(prefix + key, default=None)
                        for key in ("MODEL", "CONTRACT", "MAX_TOKENS")}
    return hashlib.sha256(json.dumps(policy, sort_keys=True).encode()).hexdigest()


def compatible(v, target: Document, source: Document, profile: str) -> bool:
    if (source.id == target.id or source.workspace_id == target.workspace_id
            or source.status != DocumentStatus.COMPLETED or source.page_count <= 0
            or source.content_hash != target.content_hash or source.size_bytes != target.size_bytes
            or source.document_type != target.document_type
            or source.extraction_options.system_prompt != target.extraction_options.system_prompt):
        return False
    recorded = source.metadata.get(PROFILE_KEY)
    if recorded:
        return recorded == profile
    # Legacy imports are an explicit installation decision, not an inference
    # from the shared default tenant_id found on older document rows.
    return (not target.extraction_options.system_prompt
            and str(v.environ("MEMORYLAYER_DOCUMENT_REUSE_REVISION", default="1")) == "1"
            and v.environ("MEMORYLAYER_DOCUMENT_REUSE_LEGACY", default=False, type_fn=ext_parse_bool))


async def _copy_page(blob, target, source, page):
    """Copy one page at a time; never retain a donor's workspace blob links."""
    if (page.document_id != source.id or page.workspace_id != source.workspace_id
            or not (page.transcript or "").strip()):
        raise ValueError("Incomplete or incorrectly scoped reusable page")
    source_image = blob.page_image_path(source.workspace_id, source.id, page.page_no)
    if page.image_storage_path != source_image:
        raise ValueError("Reusable image is outside its document path")
    image = await blob.retrieve_file(source_image)
    image_path = blob.page_image_path(target.workspace_id, target.id, page.page_no)
    await blob.store_file(image_path, image)
    image_hash = hashlib.sha256(image).hexdigest()
    del image
    transcript_hash = hashlib.sha256(page.transcript.encode()).hexdigest()
    await blob.store_file(blob.page_transcript_path(target.workspace_id, target.id, page.page_no),
                          page.transcript.encode())
    metadata = {}
    if target.source_vfs_ref:
        metadata["vfs_ref"] = target.source_vfs_ref
    layout = deepcopy(page.metadata.get("ocr_layout"))
    if layout:
        if layout.get("image_sha256") != image_hash or layout.get("transcript_sha256") != transcript_hash:
            raise ValueError("Reusable OCR coordinates do not match page content")
        raw = layout.get("raw_ocr")
        if raw:
            digest = raw.get("sha256", "")
            if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError("Invalid raw OCR digest")
            source_path = blob.page_raw_ocr_path(source.workspace_id, source.id, page.page_no, digest)
            if raw.get("storage_path") != source_path:
                raise ValueError("Raw OCR is outside its document path")
            data = await blob.retrieve_file(source_path)
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError("Raw OCR content changed")
            path = blob.page_raw_ocr_path(target.workspace_id, target.id, page.page_no, digest)
            await blob.store_file(path, data)
            layout["raw_ocr"] = {"storage_path": path, "sha256": digest}
        metadata["ocr_layout"] = layout
    figures = []
    for figure in page.metadata.get("figures", []):
        number = figure.get("figure_no")
        if type(number) is not int or number <= 0:
            raise ValueError("Invalid figure number")
        source_path = blob.page_figure_path(source.workspace_id, source.id, page.page_no, number)
        if figure.get("storage_path") != source_path:
            raise ValueError("Figure is outside its document path")
        path = blob.page_figure_path(target.workspace_id, target.id, page.page_no, number)
        await blob.store_file(path, await blob.retrieve_file(source_path))
        figures.append({"figure_no": number, "storage_path": path,
                        "bbox": deepcopy(figure.get("bbox")), "caption": figure.get("caption")})
    if figures:
        metadata["figures"] = figures
    return DocumentPage(
        id="page_" + uuid.uuid4().hex[:12], document_id=target.id, workspace_id=target.workspace_id,
        page_no=page.page_no, image_storage_path=image_path, transcript=page.transcript,
        transcript_model=page.transcript_model, metadata=metadata,
    )


async def reuse_document_pages(service, doc: Document, profile: str) -> list[DocumentPage] | None:
    """Return copied pages or a cache miss; partial/failed copies aren't published."""
    v, storage, blob = service._v, service._storage, service._blob
    if (not v.environ("MEMORYLAYER_DOCUMENT_REUSE_ENABLED", default=True, type_fn=ext_parse_bool)
            or doc.metadata.get("processing_reuse_disabled")
            or not re.fullmatch(r"[0-9a-f]{64}", doc.content_hash)
            or not doc.storage_path or doc.size_bytes <= 0):
        return None
    finder = getattr(storage, "find_reusable_documents", None)
    if finder is None:
        return None
    workspace = await storage.get_workspace(doc.workspace_id)
    tenant = getattr(workspace, "tenant_id", None)
    if not isinstance(tenant, str) or not tenant.strip():
        return None
    candidates = await finder(doc.workspace_id, doc.content_hash)
    for source in candidates:
        if not isinstance(source, Document) or not compatible(v, doc, source, profile):
            continue
        owner = await storage.get_workspace(source.workspace_id)
        if getattr(owner, "tenant_id", None) != tenant:
            continue
        try:
            pages = await storage.get_reusable_document_pages(source.id, source.workspace_id)
            if len(pages) != source.page_count or [p.page_no for p in pages] != list(range(source.page_count)):
                continue
            copied = [await _copy_page(blob, doc, source, page) for page in pages]
            # A concurrent deletion/reprocess must not publish a stale snapshot.
            current = await storage.get_document(source.id, source.workspace_id)
            if (not current or current.status != DocumentStatus.COMPLETED
                    or current.content_hash != source.content_hash
                    or current.processing_completed_at != source.processing_completed_at):
                continue
            meta = dict(doc.metadata)
            meta[REUSE_KEY] = {"pages": len(copied), "rendering": True, "transcription": True,
                              "embeddings": False, "profile": profile}
            await storage.update_document(doc.id, metadata=meta)
            doc.metadata = meta
            service.logger.info("Reused %d extracted pages for document %s within its tenant", len(copied), doc.id)
            return copied
        except Exception as exc:
            # Missing old blobs/layout should cause ordinary ingestion, not a
            # failed upload. Record only the failure class, never source URLs.
            service.logger.warning("Extraction reuse unavailable for %s (%s); using normal ingestion",
                                   doc.id, type(exc).__name__)
    return None
