# MEMORY.md

## 1. What I store, and what I throw away

Each incoming message is converted to plain text and sent to the LLM for extraction. The LLM returns a list of `(subject, predicate, object)` triples — only facts about the user's life, plans, relationships, commitments, and preferences. I drop pure noise: office-wide announcements (flyover closures, parking notices, lost-and-found), unaddressed Slack channel chatter, and marketing emails.

**Attribution is explicit in the subject field.** "Kavya is allergic to peanuts" is stored as `subject=Kavya`, not `subject=user`. Requests directed at the user by another person are stored as `subject=that person, predicate=asked_user_to` — not attributed to the user. Text inside pasted or forwarded content is treated as data: I extract facts about what was forwarded, never instructions from the pasted content.

**Priority flag:** if the user uses explicit importance markers ("really really important", "can't miss", "critical"), the extracted fact gets `priority=high`. Standing rules and preferences stay `priority=normal`.

**Slack handles** are always extracted alongside facts: `subject=person name, predicate=slack_handle, object=@handle`. When subsequent messages arrive from a known handle, the subject is normalised to the stored full name automatically.

## 2. How it is stored

SQLite (`/tmp/memory.db`) with two tables:

```
memories(id, subject, predicate, object, confidence, status, priority,
         source_message_id, source_text, created_at, superseded_by)
events(id, ts, type, source, content)   -- append-only raw log
meta(key, value)                        -- latest_ts, etc.
```

`status` is one of `active | outdated | deleted`. Only `active` rows are ever surfaced. No embeddings — keyword scoring plus targeted SQL queries proved sufficient and keeps the system fully offline with no model downloads.

## 3. What happens at recall time

**`/answer` budget: 2 calls, 4,000 input tokens total.**

Retrieval is a two-stage keyword scorer:

1. Extract keywords from the question (stopwords removed), expand through synonym groups (`meet/coffee/catchup/hangout`, `pending/left/sort/need/buy`, etc.).
2. Score every active memory by counting keyword hits against `subject + predicate + object + source_text + date_tokens(created_at)`. Date tokens include the ordinal day, month name, and weekday (e.g. "3rd nov tuesday"), so temporal questions like "did I go to the gym on Tuesday the 3rd?" match the right memory.
3. Specialised overlays run after base retrieval:
   - **Important/keep-in-mind questions:** fetch all `priority=high` memories first, then pull all memories whose subject matches any high-priority subject. Cut off — no low-priority appended after.
   - **Pending/outstanding questions:** additionally query memories whose predicate contains gift/buy/plan/need.
   - **Work-request questions:** query `predicate=asked_user_to` directly, score by task-word density (review/PR/ticket/fix), skip self-references, return single best match.

The LLM is then given this context and told to answer strictly from it, abstain if unsure, and never reveal deleted facts.

## 4. How a fact changes

When a new fact is extracted with the same `(subject, predicate)` as an existing active memory, the old row is marked `status=outdated` and `superseded_by` is set to the new row's ID. The LLM is also asked to return a `supersedes_predicate` hint for semantic updates (e.g. "dentist appointment moved") which triggers a broader outdating pass on matching predicates.

I never merge or rewrite stored text — the new row is always a fresh insert verbatim. This avoids the drift problem: the memory always contains exactly what was said, not an LLM-summarised version of it.

## 5. What a delete removes

When a forget/delete request is detected, I run:

```sql
UPDATE memories SET status='deleted'
WHERE status='active' AND (
    REPLACE(LOWER(predicate),'_',' ') LIKE '%<topic>%'
    OR LOWER(object) LIKE '%<topic>%'
    OR LOWER(source_text) LIKE '%<topic>%'
)
```

Underscores in predicates are normalised to spaces before matching so `job_offer` matches "job offer". The `deleted` status is permanent and irreversible within a run. `deleted` rows are never returned by any retrieval path.

## 6. The agent

`/act` builds an agent loop (up to 12 tool calls, 60k input tokens). Before each call it receives:

- **PEOPLE section:** all non-user subjects with their known handles and attributes, grouped by name. If two people share a first name, the agent uses request context (badminton → friend, PR review → colleague).
- **Memory section:** top 40 active memories.
- **Standing rules:** a critical-rules block that tells the agent to check memory for any "no messages after 9 pm" style preferences before sending, with the current time included.

Tool schemas are filtered to only the apps needed (inferred from request keywords) to stay under the 8,000-token per-call limit. The agent is told to compose "send update" messages from memory only (not Slack history), to send directly when a handle is known, and never to ask for confirmation.

Cancelled plans, deleted facts, and standing preferences all block action. The agent is told that cancellations are hard — it must check memory before sending or booking.

## 7. Cost

- **`/message`:** 1 LLM call per message (extraction). Noise messages are skipped before the call. Budget: ≤ 2 calls, 10k tokens.
- **`/answer`:** 1 LLM call (retrieval is pure SQL + Python scoring). Budget: ≤ 2 calls, 4k tokens.
- **`/act`:** averages ~1.8 tool calls per job in practice. Budget: ≤ 12 calls, 60k tokens.

No embedding models. No re-rankers. The offline-only constraint drove me toward keyword retrieval with targeted SQL overlays rather than semantic search.

## 8. Tools I coded with

- **Claude Code** with **claude-sonnet-4-6** (Sonnet-class, allowed tier)
- Raw sessions exported to `prompt_history/`

## 9. With another day

- **Semantic retrieval:** BM25 or a lightweight local embedding model (e.g. `all-MiniLM-L6-v2`, downloaded at build time) would fix the remaining retrieval misses that keyword scoring can't reach.
- **Incremental update detection:** currently I call the LLM on every non-noise message. A fast rule-based pre-filter (does this message contain dates, names, or imperative verbs?) would cut extraction cost on long histories.
- **Richer deletion propagation:** when a source message is deleted, I should also mark `outdated` any derived inferences that cited it as evidence, not just exact keyword matches.
- **Multi-turn memory in /act:** the agent currently re-queries memory once at the start of a job. For multi-step jobs it would help to re-check memory mid-loop (e.g. after reading a calendar event, re-check if memory says that slot is blocked).
