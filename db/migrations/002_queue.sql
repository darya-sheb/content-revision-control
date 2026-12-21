BEGIN;
ALTER TABLE jobs ADD COLUMN IF NOT EXISTS started_at timestamptz;
ALTER TABLE change_requests ADD COLUMN IF NOT EXISTS signal_type text NOT NULL DEFAULT 'methodist'
    CHECK (signal_type IN ('student','author','methodist'));
COMMIT;
