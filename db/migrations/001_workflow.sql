-- Additive migration. Existing retrieval/index tables are not changed.
BEGIN;

CREATE TABLE IF NOT EXISTS documents (
    document_id text PRIMARY KEY,
    current_version integer,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS document_versions (
    document_id text NOT NULL REFERENCES documents(document_id),
    document_version integer NOT NULL CHECK (document_version > 0),
    parent_version integer,
    version_status text NOT NULL CHECK (version_status IN ('ready','preparing','failed')),
    source_sha256 text NOT NULL,
    pdf_sha256 text NOT NULL,
    artifact_dir text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (document_id, document_version),
    FOREIGN KEY (document_id, parent_version) REFERENCES document_versions(document_id, document_version)
);

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conname = 'documents_current_version_fk'
          AND conrelid = 'documents'::regclass
    ) THEN
        ALTER TABLE documents ADD CONSTRAINT documents_current_version_fk
            FOREIGN KEY (document_id, current_version)
            REFERENCES document_versions(document_id, document_version);
    END IF;
END $$;

CREATE TABLE IF NOT EXISTS fragment_versions (
    document_id text NOT NULL,
    document_version integer NOT NULL,
    fragment_id text NOT NULL,
    mapping_status text NOT NULL CHECK (mapping_status IN ('verified','unverified')),
    mapping jsonb NOT NULL,
    PRIMARY KEY (document_id, document_version, fragment_id),
    FOREIGN KEY (document_id, document_version)
        REFERENCES document_versions(document_id, document_version),
    FOREIGN KEY (document_id, document_version, fragment_id)
        REFERENCES retrieval_fragments(document_id, document_version, fragment_id)
);

CREATE TABLE IF NOT EXISTS change_requests (
    request_id uuid PRIMARY KEY,
    document_id text NOT NULL,
    base_version integer NOT NULL,
    comment text NOT NULL CHECK (length(btrim(comment)) > 0),
    outcome text CHECK (outcome IN ('proposed_patch','no_change','needs_human_decision','invalid_request')),
    review_status text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (request_id, document_id, base_version),
    FOREIGN KEY (document_id, base_version)
        REFERENCES document_versions(document_id, document_version)
);

CREATE TABLE IF NOT EXISTS request_targets (
    request_id uuid NOT NULL,
    document_id text NOT NULL,
    base_version integer NOT NULL,
    fragment_id text NOT NULL,
    order_index integer NOT NULL CHECK (order_index >= 0),
    PRIMARY KEY (request_id, fragment_id),
    UNIQUE (request_id, order_index),
    FOREIGN KEY (request_id, document_id, base_version)
        REFERENCES change_requests(request_id, document_id, base_version),
    FOREIGN KEY (document_id, base_version, fragment_id)
        REFERENCES fragment_versions(document_id, document_version, fragment_id)
);

CREATE TABLE IF NOT EXISTS jobs (
    job_id uuid PRIMARY KEY,
    request_id uuid NOT NULL REFERENCES change_requests(request_id),
    job_kind text NOT NULL CHECK (job_kind IN ('process','publish')),
    status text NOT NULL CHECK (status IN ('queued','running','completed','failed')),
    run_key text UNIQUE,
    replayed boolean NOT NULL DEFAULT false,
    technical_status text,
    input_tokens integer CHECK (input_tokens >= 0),
    output_tokens integer CHECK (output_tokens >= 0),
    cost_rub numeric CHECK (cost_rub >= 0),
    elapsed_seconds double precision CHECK (elapsed_seconds >= 0),
    trace jsonb,
    created_at timestamptz NOT NULL DEFAULT now(),
    finished_at timestamptz,
    UNIQUE (job_id, request_id)
);

CREATE TABLE IF NOT EXISTS patch_revisions (
    revision_id uuid PRIMARY KEY,
    request_id uuid NOT NULL REFERENCES change_requests(request_id),
    job_id uuid NOT NULL UNIQUE,
    revision_no integer NOT NULL CHECK (revision_no > 0),
    status text NOT NULL CHECK (status IN ('verified_preview','rejected','approved','superseded')),
    patch jsonb NOT NULL,
    artifact_dir text,
    candidate_sha256 text,
    pdf_sha256 text,
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (request_id, revision_no),
    UNIQUE (revision_id, request_id),
    FOREIGN KEY (job_id, request_id) REFERENCES jobs(job_id, request_id)
);

CREATE TABLE IF NOT EXISTS validation_runs (
    validation_id uuid PRIMARY KEY,
    revision_id uuid NOT NULL REFERENCES patch_revisions(revision_id),
    status text NOT NULL CHECK (status IN ('passed','failed')),
    report jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS review_events (
    event_id uuid PRIMARY KEY,
    request_id uuid NOT NULL,
    revision_id uuid NOT NULL,
    decision text NOT NULL CHECK (decision IN ('approve','reject','request_changes')),
    comment text,
    created_at timestamptz NOT NULL DEFAULT now(),
    FOREIGN KEY (revision_id, request_id) REFERENCES patch_revisions(revision_id, request_id)
);

CREATE INDEX IF NOT EXISTS jobs_status_created_idx ON jobs(status, created_at);
CREATE INDEX IF NOT EXISTS requests_document_idx ON change_requests(document_id, base_version, created_at);
COMMIT;
