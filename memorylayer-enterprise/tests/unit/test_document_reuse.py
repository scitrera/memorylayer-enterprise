# SPDX-FileCopyrightText: 2026 Scitrera LLC
# SPDX-License-Identifier: AGPL-3.0-only
"""Synthetic tenant isolation, provenance and retry tests for extraction reuse."""
import hashlib
import json
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from memorylayer_saas.models.document import Document, DocumentPage, DocumentStatus, DocumentType
from memorylayer_saas.services.document.blob_storage import BlobStorageService
from memorylayer_saas.services.document.reuse import PROFILE_KEY, extraction_profile, reuse_document_pages


class Config:
    def __init__(self, **values): self.values = values
    def environ(self, key, default=None, **kwargs): return self.values.get(key, default)


def fixture(*, legacy=False):
    v = Config(MEMORYLAYER_DOCUMENT_REUSE_LEGACY=legacy)
    digest = hashlib.sha256(b"synthetic pdf").hexdigest()
    target = Document(id="target", workspace_id="new", filename="new.pdf", document_type=DocumentType.PDF,
                      content_hash=digest, size_bytes=13, storage_path="/blobs/new/documents/target/new.pdf",
                      source_vfs_ref="new-vfs")
    source = target.model_copy(deep=True, update={"id": "source", "workspace_id": "old", "page_count": 1,
        "status": DocumentStatus.COMPLETED, "source_vfs_ref": "old-vfs",
        "processing_completed_at": datetime.now(timezone.utc)})
    if not legacy:
        source.metadata[PROFILE_KEY] = extraction_profile(v, source)
    blob = BlobStorageService(MagicMock(), "/blobs", MagicMock())
    image = b"synthetic original pixels"
    raw = b"synthetic grounded OCR"
    text = "A table with 123 and a figure."
    image_path = blob.page_image_path("old", "source", 0)
    raw_digest = hashlib.sha256(raw).hexdigest()
    raw_path = blob.page_raw_ocr_path("old", "source", 0, raw_digest)
    figure_path = blob.page_figure_path("old", "source", 0, 1)
    data = {image_path: image, raw_path: raw, figure_path: b"synthetic crop"}
    async def read(path): return data[path]
    async def store(path, value): data[path] = value; return path
    blob.retrieve_file, blob.store_file = AsyncMock(side_effect=read), AsyncMock(side_effect=store)
    page = DocumentPage(id="old-page", document_id="source", workspace_id="old", page_no=0,
        image_storage_path=image_path, transcript=text, transcript_model="ocr-test",
        embedding=[1.0], multivector=[[1.0]], visual_tokens={"old-private-path": "do-not-copy"},
        metadata={"vfs_ref": "old-vfs", "private_note": "not part of source processing",
          "ocr_layout": {"version": 1, "image_sha256": hashlib.sha256(image).hexdigest(),
            "transcript_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "regions": [{"bbox": [0.1, 0.2, 0.8, 0.3], "text": "123", "label": "table"}],
            "raw_ocr": {"storage_path": raw_path, "sha256": raw_digest}},
          "figures": [{"figure_no": 1, "storage_path": figure_path, "bbox": [100, 100, 300, 300], "caption": "A figure"}]})
    storage = AsyncMock()
    storage.find_reusable_documents.return_value = [source]
    storage.get_workspace.return_value = SimpleNamespace(tenant_id="tenant-a")
    storage.get_reusable_document_pages.return_value = [page]
    storage.get_document.return_value = source
    service = SimpleNamespace(_v=v, _storage=storage, _blob=blob, logger=MagicMock())
    return service, target, source, page, data


@pytest.mark.asyncio
async def test_same_tenant_reuses_pixels_text_coordinates_and_figures_with_new_ownership():
    svc, target, source, page, data = fixture()
    before = page.model_dump()
    copied = await reuse_document_pages(svc, target, extraction_profile(svc._v, target))
    assert len(copied) == 1
    result = copied[0]
    assert result.id != page.id
    assert (result.document_id, result.workspace_id) == ("target", "new")
    assert result.transcript == page.transcript
    assert result.transcript_model == "ocr-test"
    assert result.embedding is None and result.multivector is None and result.visual_tokens is None
    assert result.metadata["vfs_ref"] == "new-vfs"
    assert "private_note" not in result.metadata
    assert "/old/" not in json.dumps(result.model_dump()) and "old-vfs" not in json.dumps(result.model_dump())
    assert result.metadata["ocr_layout"]["regions"] == page.metadata["ocr_layout"]["regions"]
    assert data[result.image_storage_path] == data[page.image_storage_path]
    assert data[result.metadata["figures"][0]["storage_path"]] == b"synthetic crop"
    assert page.model_dump() == before
    assert target.metadata["processing_reuse"]["pages"] == 1
    assert svc._storage.find_reusable_documents.call_args.args == ("new", target.content_hash)


@pytest.mark.asyncio
@pytest.mark.parametrize("tenant", ["tenant-b", "", None])
async def test_other_tenant_or_unknown_owner_never_reads_source_pages(tenant):
    svc, target, source, page, data = fixture()
    svc._storage.get_workspace.side_effect = [SimpleNamespace(tenant_id="tenant-a"), SimpleNamespace(tenant_id=tenant)]
    assert target.tenant_id == source.tenant_id == "default_tenant"  # legacy rows do not prove tenant ownership
    assert await reuse_document_pages(svc, target, extraction_profile(svc._v, target)) is None
    svc._storage.get_reusable_document_pages.assert_not_awaited()
    svc._blob.retrieve_file.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["hash", "partial", "prompt", "profile", "forced", "disabled"])
async def test_incompatible_or_explicit_full_reprocess_misses_cache(change):
    svc, target, source, page, data = fixture()
    if change == "hash": source.content_hash = "0" * 64
    if change == "partial": source.status = DocumentStatus.PARTIAL
    if change == "prompt": source.extraction_options.system_prompt = "different extraction"
    if change == "profile": svc._v.values["MEMORYLAYER_DOCUMENT_REUSE_REVISION"] = "2"
    if change == "forced": target.metadata["processing_reuse_disabled"] = True
    if change == "disabled": svc._v.values["MEMORYLAYER_DOCUMENT_REUSE_ENABLED"] = False
    assert await reuse_document_pages(svc, target, extraction_profile(svc._v, target)) is None
    svc._blob.retrieve_file.assert_not_awaited()


@pytest.mark.asyncio
async def test_legacy_requires_explicit_compatibility_opt_in():
    svc, target, source, page, data = fixture(legacy=True)
    svc._v.values["MEMORYLAYER_DOCUMENT_REUSE_LEGACY"] = False
    assert await reuse_document_pages(svc, target, extraction_profile(svc._v, target)) is None
    svc._v.values["MEMORYLAYER_DOCUMENT_REUSE_LEGACY"] = True
    assert len(await reuse_document_pages(svc, target, extraction_profile(svc._v, target))) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("broken", ["missing_page", "blank_transcript", "missing_image", "bad_layout", "wrong_scope", "foreign_figure", "deleted_source"])
async def test_broken_source_is_cache_miss_and_never_publishes_partial_pages(broken):
    svc, target, source, page, data = fixture()
    if broken == "missing_page": source.page_count = 2
    if broken == "blank_transcript": page.transcript = " "
    if broken == "missing_image": data.pop(page.image_storage_path)
    if broken == "bad_layout": page.metadata["ocr_layout"]["image_sha256"] = "0" * 64
    if broken == "wrong_scope": page.workspace_id = "foreign"
    if broken == "foreign_figure": page.metadata["figures"][0]["storage_path"] = "/blobs/foreign/private.png"
    if broken == "deleted_source": svc._storage.get_document.return_value = None
    assert await reuse_document_pages(svc, target, extraction_profile(svc._v, target)) is None
    svc._storage.create_page.assert_not_awaited()
    assert "processing_reuse" not in target.metadata
    assert "/blobs/foreign/private.png" not in [c.args[0] for c in svc._blob.retrieve_file.call_args_list]


@pytest.mark.asyncio
async def test_reuse_retry_has_stable_blob_paths_and_does_not_share_source_lifetime():
    svc, target, source, page, data = fixture()
    profile = extraction_profile(svc._v, target)
    one = await reuse_document_pages(svc, target, profile)
    two = await reuse_document_pages(svc, target, profile)
    assert one[0].id != two[0].id
    assert one[0].image_storage_path == two[0].image_storage_path
    for path in list(data):
        if "/old/" in path: del data[path]
    assert data[two[0].image_storage_path]
    assert data[two[0].metadata["figures"][0]["storage_path"]]


@pytest.mark.asyncio
async def test_pipeline_handoff_reuses_pages_without_render_or_ocr_requests():
    from unittest.mock import patch
    from memorylayer_saas.services.document.ingestion_service import DocumentIngestionService
    from memorylayer_saas.tasks.document_render import DocumentRenderTaskHandler
    from memorylayer_saas.tasks.document_transcribe import DocumentTranscribeTaskHandler
    from memorylayer_server.services.storage import EXT_STORAGE_BACKEND
    from memorylayer_server.services.tasks.base import EXT_TASK_SERVICE
    from memorylayer_saas.services.document import EXT_BLOB_STORAGE_SERVICE
    from memorylayer_saas.services.transcription import EXT_TRANSCRIPTION_SERVICE

    svc, target, source, old_page, data = fixture()
    storage, tasks, transcription = svc._storage, AsyncMock(), AsyncMock()
    stored = []
    storage.get_pages.side_effect = lambda *args: list(stored)
    storage.get_document.side_effect = lambda did, *args: source if did == source.id else target
    async def create(**kwargs): stored.append(kwargs["page"]); return kwargs["page"]
    storage.create_page.side_effect = create
    service = DocumentIngestionService(svc._v, storage, svc._blob, AsyncMock(), tasks, AsyncMock(), 1000, svc.logger)
    service._render_pdf_pages = AsyncMock(side_effect=AssertionError("must reuse rendered pages"))
    payload = {"document_id": target.id, "workspace_id": target.workspace_id, "job_id": "job"}
    exts = {EXT_STORAGE_BACKEND: storage, EXT_TASK_SERVICE: tasks,
            EXT_BLOB_STORAGE_SERVICE: svc._blob, EXT_TRANSCRIPTION_SERVICE: transcription}
    for module, handler in [("document_render", DocumentRenderTaskHandler()),
                            ("document_transcribe", DocumentTranscribeTaskHandler())]:
        prefix = "memorylayer_saas.tasks." + module
        with patch(prefix + ".get_extension", side_effect=lambda name, v: exts[name]), \
             patch(prefix + ".get_document_ingestion_service", return_value=service):
            await handler.handle(svc._v, payload)
    assert len(stored) == 1 and stored[0].workspace_id == "new"
    service._render_pdf_pages.assert_not_awaited()
    transcription.transcribe_pages.assert_not_awaited()
    assert [c.args[0] for c in tasks.schedule_task.call_args_list] == ["document_transcribe", "document_embed"]
    assert not any(c.kwargs.get("status") == "failed" for c in storage.update_document.call_args_list)
