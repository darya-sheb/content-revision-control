BEGIN;
CREATE TABLE IF NOT EXISTS request_followups (
    job_id uuid PRIMARY KEY,
    request_id uuid NOT NULL,
    previous_job_id uuid NOT NULL UNIQUE,
    kind text NOT NULL CHECK (kind IN ('request_changes','clarification')),
    comment text NOT NULL CHECK (length(btrim(comment)) BETWEEN 1 AND 1000),
    revision_id uuid,
    created_at timestamptz NOT NULL DEFAULT now(),
    FOREIGN KEY (job_id,request_id) REFERENCES jobs(job_id,request_id),
    FOREIGN KEY (previous_job_id,request_id) REFERENCES jobs(job_id,request_id),
    FOREIGN KEY (revision_id,request_id) REFERENCES patch_revisions(revision_id,request_id),
    CHECK ((kind='request_changes')=(revision_id IS NOT NULL))
);
CREATE TABLE IF NOT EXISTS version_rollbacks (
    rollback_id uuid PRIMARY KEY,
    document_id text NOT NULL,
    previous_version integer NOT NULL,
    restored_version integer NOT NULL,
    new_version integer NOT NULL,
    comment text NOT NULL CHECK (length(btrim(comment)) BETWEEN 1 AND 1000),
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE(document_id,new_version),
    FOREIGN KEY (document_id,previous_version) REFERENCES document_versions(document_id,document_version),
    FOREIGN KEY (document_id,restored_version) REFERENCES document_versions(document_id,document_version),
    FOREIGN KEY (document_id,new_version) REFERENCES document_versions(document_id,document_version)
);
COMMIT;
