-- =============================================================================
-- Kumbukumbu RAG — PostgreSQL Schema + RLS Setup
-- =============================================================================
-- Creates the relational layer for documents, collections, and ingestion
-- tracking.  Vector embeddings remain in Qdrant; this schema handles
-- metadata and lineage.  RLS enforces tenant isolation at the DB level.
--
-- Run manually:
--   psql -U kumbukumbu -d kumbukumbu_rag -f 001_rag_schema.sql
-- =============================================================================

-- ── Extensions ─────────────────────────────────────────────

CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS "pgcrypto";

-- ── Collections ────────────────────────────────────────────

CREATE TABLE IF NOT EXISTS collections (
    id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    name            TEXT NOT NULL,
    tenant_id       TEXT NOT NULL,
    app_id          TEXT NOT NULL,
    document_count  INTEGER NOT NULL DEFAULT 0,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT uq_collections_tenant_app_name UNIQUE (tenant_id, app_id, name)
);

CREATE INDEX idx_collections_tenant_app ON collections(tenant_id, app_id);

-- ── Documents ──────────────────────────────────────────────

CREATE TABLE IF NOT EXISTS documents (
    id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    document_id     TEXT NOT NULL,
    tenant_id       TEXT NOT NULL,
    app_id          TEXT NOT NULL,
    text            TEXT NOT NULL,
    metadata        JSONB NOT NULL DEFAULT '{}',
    domain          TEXT,
    collection_id   UUID REFERENCES collections(id) ON DELETE SET NULL,
    chunks_created  INTEGER NOT NULL DEFAULT 0,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT uq_documents_tenant_app_docid UNIQUE (tenant_id, app_id, document_id)
);

CREATE INDEX idx_documents_tenant_app ON documents(tenant_id, app_id);
CREATE INDEX idx_documents_collection ON documents(collection_id);
CREATE INDEX idx_documents_domain ON documents(domain);
CREATE INDEX idx_documents_metadata ON documents USING GIN (metadata);
CREATE INDEX idx_documents_created_at ON documents(created_at);

-- ── Ingestion Log ──────────────────────────────────────────
-- Audit trail: who ingested what, when, with what parameters.

CREATE TABLE IF NOT EXISTS ingestion_log (
    id                  UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    tenant_id           TEXT NOT NULL,
    app_id              TEXT NOT NULL,
    documents_processed INTEGER NOT NULL DEFAULT 0,
    chunks_created      INTEGER NOT NULL DEFAULT 0,
    chunk_size          INTEGER NOT NULL DEFAULT 256,
    overlap             INTEGER NOT NULL DEFAULT 50,
    domain              TEXT,
    collection_id       UUID REFERENCES collections(id) ON DELETE SET NULL,
    status              TEXT NOT NULL DEFAULT 'completed',  -- completed, failed, partial
    error_message       TEXT,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_ingestion_log_tenant_app ON ingestion_log(tenant_id, app_id);
CREATE INDEX idx_ingestion_log_created_at ON ingestion_log(created_at);

-- ── Application & Admin Roles ──────────────────────────────
-- RLS only protects against a *non-superuser* role. Superusers and
-- table owners bypass RLS unless FORCE ROW LEVEL SECURITY is set (see
-- below), and superusers bypass it unconditionally. Therefore:
--
--   * The application MUST connect as the non-superuser ``kumbukumbu_app``
--     role. Connecting as a superuser (e.g. ``postgres``) silently
--     disables every tenant-isolation policy below.
--   * Schema migrations run as ``kumbukumbu_admin``, which is granted an
--     explicit RLS-bypass policy (USING (true)) so migrations and
--     cross-tenant maintenance can see all rows.
--
-- Both roles are NOSUPERUSER. Grant LOGIN + a password out-of-band
-- (e.g. ``ALTER ROLE kumbukumbu_app WITH LOGIN PASSWORD '…';``) per
-- environment; this migration only creates the roles and privileges.

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'kumbukumbu_app') THEN
        CREATE ROLE kumbukumbu_app NOSUPERUSER NOCREATEDB NOCREATEROLE;
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'kumbukumbu_admin') THEN
        CREATE ROLE kumbukumbu_admin NOSUPERUSER NOCREATEDB NOCREATEROLE;
    END IF;
END
$$;

-- Application role: row-level CRUD only, gated by the RLS policies below.
GRANT SELECT, INSERT, UPDATE, DELETE ON documents, collections, ingestion_log TO kumbukumbu_app;
-- Admin role: same surface, but its dedicated USING (true) policies let it
-- bypass tenant scoping for migrations/maintenance.
GRANT SELECT, INSERT, UPDATE, DELETE ON documents, collections, ingestion_log TO kumbukumbu_admin;

-- ── Row-Level Security ─────────────────────────────────────
-- All tables enforce tenant + app isolation at the database level.
-- The application sets request.jwt.claims (tenant_id, app_id) before each
-- query. FORCE ROW LEVEL SECURITY ensures the policies apply even to the
-- table owner, not just to other non-superuser roles.

-- documents RLS
ALTER TABLE documents ENABLE ROW LEVEL SECURITY;
ALTER TABLE documents FORCE ROW LEVEL SECURITY;

CREATE POLICY documents_tenant_select ON documents FOR SELECT TO kumbukumbu_app
    USING (
        tenant_id = current_setting('request.jwt.claims', true)::json ->> 'tenant_id'
        AND app_id = current_setting('request.jwt.claims', true)::json ->> 'app_id'
    );
CREATE POLICY documents_tenant_insert ON documents FOR INSERT TO kumbukumbu_app
    WITH CHECK (
        tenant_id = current_setting('request.jwt.claims', true)::json ->> 'tenant_id'
        AND app_id = current_setting('request.jwt.claims', true)::json ->> 'app_id'
    );
CREATE POLICY documents_tenant_update ON documents FOR UPDATE TO kumbukumbu_app
    USING (
        tenant_id = current_setting('request.jwt.claims', true)::json ->> 'tenant_id'
        AND app_id = current_setting('request.jwt.claims', true)::json ->> 'app_id'
    )
    WITH CHECK (
        tenant_id = current_setting('request.jwt.claims', true)::json ->> 'tenant_id'
        AND app_id = current_setting('request.jwt.claims', true)::json ->> 'app_id'
    );
CREATE POLICY documents_tenant_delete ON documents FOR DELETE TO kumbukumbu_app
    USING (
        tenant_id = current_setting('request.jwt.claims', true)::json ->> 'tenant_id'
        AND app_id = current_setting('request.jwt.claims', true)::json ->> 'app_id'
    );
-- Admin/migration bypass: full visibility for the dedicated admin role.
CREATE POLICY documents_admin_all ON documents FOR ALL TO kumbukumbu_admin
    USING (true) WITH CHECK (true);

-- collections RLS
ALTER TABLE collections ENABLE ROW LEVEL SECURITY;
ALTER TABLE collections FORCE ROW LEVEL SECURITY;

CREATE POLICY collections_tenant_select ON collections FOR SELECT TO kumbukumbu_app
    USING (
        tenant_id = current_setting('request.jwt.claims', true)::json ->> 'tenant_id'
        AND app_id = current_setting('request.jwt.claims', true)::json ->> 'app_id'
    );
CREATE POLICY collections_tenant_insert ON collections FOR INSERT TO kumbukumbu_app
    WITH CHECK (
        tenant_id = current_setting('request.jwt.claims', true)::json ->> 'tenant_id'
        AND app_id = current_setting('request.jwt.claims', true)::json ->> 'app_id'
    );
CREATE POLICY collections_tenant_update ON collections FOR UPDATE TO kumbukumbu_app
    USING (
        tenant_id = current_setting('request.jwt.claims', true)::json ->> 'tenant_id'
        AND app_id = current_setting('request.jwt.claims', true)::json ->> 'app_id'
    )
    WITH CHECK (
        tenant_id = current_setting('request.jwt.claims', true)::json ->> 'tenant_id'
        AND app_id = current_setting('request.jwt.claims', true)::json ->> 'app_id'
    );
CREATE POLICY collections_tenant_delete ON collections FOR DELETE TO kumbukumbu_app
    USING (
        tenant_id = current_setting('request.jwt.claims', true)::json ->> 'tenant_id'
        AND app_id = current_setting('request.jwt.claims', true)::json ->> 'app_id'
    );
CREATE POLICY collections_admin_all ON collections FOR ALL TO kumbukumbu_admin
    USING (true) WITH CHECK (true);

-- ingestion_log RLS
ALTER TABLE ingestion_log ENABLE ROW LEVEL SECURITY;
ALTER TABLE ingestion_log FORCE ROW LEVEL SECURITY;

CREATE POLICY ingestion_log_tenant_select ON ingestion_log FOR SELECT TO kumbukumbu_app
    USING (
        tenant_id = current_setting('request.jwt.claims', true)::json ->> 'tenant_id'
        AND app_id = current_setting('request.jwt.claims', true)::json ->> 'app_id'
    );
CREATE POLICY ingestion_log_tenant_insert ON ingestion_log FOR INSERT TO kumbukumbu_app
    WITH CHECK (
        tenant_id = current_setting('request.jwt.claims', true)::json ->> 'tenant_id'
        AND app_id = current_setting('request.jwt.claims', true)::json ->> 'app_id'
    );
CREATE POLICY ingestion_log_admin_all ON ingestion_log FOR ALL TO kumbukumbu_admin
    USING (true) WITH CHECK (true);

-- ── Table Comments ────────────────────────────────────────

COMMENT ON TABLE documents IS 'Ingested documents with metadata and collection association.';
COMMENT ON TABLE collections IS 'Document collections for organizational grouping.';
COMMENT ON TABLE ingestion_log IS 'Audit trail for document ingestion operations.';
