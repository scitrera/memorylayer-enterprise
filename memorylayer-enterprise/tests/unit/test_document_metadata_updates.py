# SPDX-License-Identifier: AGPL-3.0-only
"""Exercise the actual PostgreSQL updater with mapped columns and real SQL persistence."""
from types import SimpleNamespace
from unittest.mock import MagicMock
import pytest
from sqlalchemy import JSON, String, select
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker
from sqlalchemy.orm import DeclarativeBase, mapped_column
from memorylayer_saas.storage import postgresql

class Base(DeclarativeBase):
    pass

class DocumentRow(Base):
    __tablename__ = "test_documents"
    id = mapped_column(String, primary_key=True)
    meta = mapped_column("metadata", JSON)

@pytest.mark.asyncio
async def test_recovery_metadata_survives_reload(monkeypatch):
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    async with sessions() as session:
        session.add(DocumentRow(id="doc", meta={"requested_ingest_flags": {"decompose": False}}))
        await session.commit()
    monkeypatch.setattr(postgresql, "DocumentModel", DocumentRow)
    backend = object.__new__(postgresql.PostgreSQLBackend)
    backend._session_factory = sessions
    backend.logger = MagicMock()
    backend._document_model_to_domain = lambda row: SimpleNamespace(metadata=row.meta)
    expected = {"requested_ingest_flags": {"decompose": False}, "reprocess_attempts": 2,
                "preparation_error": {"retryable": False, "pages": [7]}}
    try:
        await backend.update_document("doc", metadata=expected)
        async with sessions() as session:
            row = (await session.execute(select(DocumentRow))).scalar_one()
            assert row.meta == expected
            assert row.metadata is Base.metadata
    finally:
        await engine.dispose()
