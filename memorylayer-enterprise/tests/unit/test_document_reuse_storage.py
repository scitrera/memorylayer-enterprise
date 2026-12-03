# SPDX-FileCopyrightText: 2026 Scitrera LLC
# SPDX-License-Identifier: AGPL-3.0-only
"""Execute the tenant-scoped candidate query against synthetic SQL tables."""
from datetime import datetime, timezone
from unittest.mock import patch
import pytest
from sqlalchemy import Integer, String, DateTime, JSON
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from memorylayer_saas.storage import postgresql as pg


class Base(DeclarativeBase): pass
class Workspace(Base):
    __tablename__ = "workspaces"
    id: Mapped[str] = mapped_column(String, primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String)
class Doc(Base):
    __tablename__ = "documents"
    id: Mapped[str] = mapped_column(String, primary_key=True)
    workspace_id: Mapped[str] = mapped_column(String)
    tenant_id: Mapped[str] = mapped_column(String, default="default_tenant")
    content_hash: Mapped[str] = mapped_column(String, default="identical")
    status: Mapped[str] = mapped_column(String, default="completed")
    page_count: Mapped[int] = mapped_column(Integer, default=1)
    processing_completed_at: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(timezone.utc))


class Page(Base):
    __tablename__ = "document_pages"
    id: Mapped[str] = mapped_column(String, primary_key=True)
    document_id: Mapped[str] = mapped_column(String)
    workspace_id: Mapped[str] = mapped_column(String)
    page_no: Mapped[int] = mapped_column(Integer)
    image_storage_path: Mapped[str] = mapped_column(String)
    transcript: Mapped[str] = mapped_column(String)
    transcript_model: Mapped[str] = mapped_column(String)
    meta: Mapped[dict] = mapped_column("metadata", JSON)


@pytest.mark.asyncio
async def test_extraction_page_query_is_scoped_and_does_not_require_vector_columns():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    try:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        async with sessions() as session:
            session.add_all([Page(id="p", document_id="doc", workspace_id="ws", page_no=0,
                image_storage_path="/synthetic.png", transcript="Synthetic source", transcript_model="ocr", meta={"ocr_layout": {}})])
            await session.commit()
        backend = object.__new__(pg.PostgreSQLBackend)
        backend._session_factory = sessions
        with patch.object(pg, "DocumentPageModel", Page):
            pages = await backend.get_reusable_document_pages("doc", "ws")
            assert len(pages) == 1 and pages[0].transcript == "Synthetic source"
            assert pages[0].metadata == {"ocr_layout": {}}
            assert pages[0].embedding is None and pages[0].multivector is None
            assert await backend.get_reusable_document_pages("doc", "other-workspace") == []
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_candidate_query_uses_workspace_tenant_not_legacy_document_default():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    try:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        async with sessions() as session:
            session.add_all([Workspace(id="new", tenant_id="A"), Workspace(id="old", tenant_id="A"),
                Workspace(id="foreign", tenant_id="B"), Workspace(id="unknown", tenant_id="")])
            session.add_all([Doc(id="same-tenant", workspace_id="old"), Doc(id="same-workspace", workspace_id="new"),
                Doc(id="wrong-tenant", workspace_id="foreign"), Doc(id="missing-workspace", workspace_id="missing"),
                Doc(id="unknown-tenant", workspace_id="unknown"), Doc(id="failed", workspace_id="old", status="failed"),
                Doc(id="partial", workspace_id="old", status="partial"), Doc(id="no-pages", workspace_id="old", page_count=0),
                Doc(id="different-bytes", workspace_id="old", content_hash="different")])
            await session.commit()
        backend = object.__new__(pg.PostgreSQLBackend)
        backend._session_factory = sessions
        backend._document_model_to_domain = lambda row: row.id
        with patch.object(pg, "WorkspaceModel", Workspace), patch.object(pg, "DocumentModel", Doc):
            assert await backend.find_reusable_documents("new", "identical") == ["same-tenant"]
            assert await backend.find_reusable_documents("unknown", "identical") == []
            assert await backend.find_reusable_documents("missing", "identical") == []
    finally:
        await engine.dispose()
