CORE DESIGN PROBLEM: 37,000 tokens of history, only 4,000 tokens at answer time. I need a memory store that retrieves the 2-3 relevant facts fast and accurately.

STORAGE (SQLite):

- memories table: id, subject, predicate, object, confidence, status (active/outdated/deleted), source, created_at, expires_at, superseded_by
- events table: id, raw content, timestamp, source (append-only log)

THREE FORGET MECHANISMS:

- supersede: new fact contradicts old → mark old as outdated, superseded_by = new id
- deleted: user explicitly says forget/ignore → mark status=deleted, NEVER surface again (leaking = disqualification)
- decay: stale memories lose confidence over time

RETRIEVAL at /answer (4,000 token budget):

- keyword match subject/predicate/object against question
- only return status=active memories
- rank by confidence × recency
- hard limit: never return status=deleted memories

ATTRIBUTION:

- store WHO a fact is about separately from the user
- "Kavya's peanut allergy" ≠ user's allergy

BUILD ORDER:

1. SQLite schema + init
2. add_message with LLM extraction
3. answer with retrieval
4. act with tool loop
5. Dockerfile
