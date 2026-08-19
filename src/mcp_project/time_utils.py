"""Single source of truth for this project's display timezone.

All stored/returned timestamps (project registration time, test run
timestamps, investigation created_at/updated_at, QA task started_at, MLflow
run times) use IST, by explicit user request - not UTC. One canonical
constant here, imported everywhere a timestamp is created, so the choice
lives in exactly one place rather than being repeated (and potentially
drifting) across every model file.

zoneinfo (stdlib since Python 3.9) rather than a raw fixed UTC+5:30 offset -
self-documenting, and correct by name even though India has had no DST
since 1945 (so in practice this IS a fixed offset, just expressed properly).
"""

from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")
