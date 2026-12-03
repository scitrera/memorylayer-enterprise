# MemoryLayer Enterprise

AGPLv3 extensions to the Apache-2.0 MemoryLayer server: PostgreSQL/pgvector and
Apache AGE storage, graph retrieval, document ingestion and transcription,
datasets, background jobs, tenant services, and hot/cold memory tiering.

## Development

Requires Python 3.12+, the matching MemoryLayer 0.2.0 core and RPG packages,
PostgreSQL with the required extensions, and configured embedding services.
See [dependency availability and service setup](../docs/DEVELOPMENT.md) before
installing this initial source snapshot.

```sh
cd .. # repository root
python3 scripts/dev.py enterprise
.venv/bin/python -m pytest memorylayer-enterprise/tests/unit -q
.venv/bin/memorylayer-enterprise --help
```

The installed CLI is `memorylayer-enterprise`; background workers use
`memorylayer-worker`. Python imports retain the `memorylayer_saas` namespace.
Configuration keys include `MEMORYLAYER_POSTGRESQL_URL`,
`MEMORYLAYER_CACHE_REDIS_URL`, and `MEMORYLAYER_EMBED_SERVER_URL`.
Supply database and Aether credentials through your runtime environment.
Select `MEMORYLAYER_OSS_REF` or `MEMORYLAYER_OSS_PATH` at install time for paired
OSS/enterprise development; the linked development guide covers both modes.

Migration source is included in `migrations/` and auxiliary SQL in
`src/memorylayer_saas/storage/migrations/`. For wheel deployments, copy the
versioned migrations and Alembic configuration from the matching source
release and set the migration path overrides documented in the development guide.

## License

Copyright (c) 2026 Scitrera. Licensed under [AGPL-3.0-only](LICENSE).
The separate MemoryLayer core and RPG dependencies retain Apache-2.0.


### Tenant-scoped extraction reuse and ingestion handoffs

The ingestion service can reuse complete rendering/OCR artifacts for byte-identical
uploads in another workspace of the same tenant. It resolves both workspace owners
from storage, creates independent destination page/blob records, rebinds VFS
provenance, and rebuilds embeddings/search memories in the destination workspace.
Document metadata, reviewed results and workspace access grants are not shared.
Missing or incompatible artifacts fall back to ordinary ingestion; full explicit
reprocessing bypasses reuse. Cross-tenant reuse is never permitted.

Configuration:

- `MEMORYLAYER_DOCUMENT_REUSE_ENABLED=true` enables compatible extraction reuse.
- `MEMORYLAYER_DOCUMENT_REUSE_REVISION=1` is the compatibility epoch. Bump it when
  hosted OCR changes must invalidate old output; local prompt/render/provider
  configuration also contributes to the recorded fingerprint.
- `MEMORYLAYER_DOCUMENT_REUSE_LEGACY=false` is the safe default. An operator can
  enable reuse of previously completed default-prompt artifacts without a recorded
  fingerprint for epoch `1` after confirming compatibility for that installation.
- `MEMORYLAYER_DOC_VERIFY_INTERVAL` controls reconciliation frequency (seconds).
  Stale pending uploads are now included. Active Aether tasks block replay even
  beyond the freshness window; inability to inspect ownership also blocks replay.

Deploy with the corresponding MemoryLayer core acknowledged-task creation change
and tenant-scoped workspace task RW grant for the MemoryLayer service. Task
creation failures must propagate rather than being mistaken for a successful
handoff. Existing workspace and checked VFS permissions remain in force.
