import csv
import sys
from pathlib import Path
from langfuse import get_client

root = Path(sys.argv[1])
lf = get_client()

with (root / "judged.csv").open(encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

for row in rows:
    with lf.start_as_current_observation(
        name=f"eval-{row['mode']}-{row['case']}",
        as_type="span",
        metadata={**row, "historical_import": True},
    ):
        row["trace_id"] = lf.get_current_trace_id()

with (root / "langfuse-traces.csv").open(
    "w", encoding="utf-8", newline=""
) as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

lf.flush()
print(f"Imported: {len(rows)}")