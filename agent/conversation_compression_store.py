"""Compression's reads and writes of the session store outside the compaction commit, for
``agent.conversation_compression``: the durable cooldown snapshot and its rollback, the rotated-parent and
deliberate-end checks, the orphaned-parent reopen, the active watermark and transcript reads, each through the store's
interface handle when it has one. ``conversation_compression`` imports every name it calls.
"""

from __future__ import annotations

import copy
import json
import logging
import time
from collections import Counter
from typing import Any, Optional

# Log-record parity with the origin module.
logger = logging.getLogger("agent.conversation_compression")

UNREAD_ROWS_BLOCK = "unread_rows"  # why a turn with ``_compaction_put_off`` does not compact


def _compressor_interface(compressor: Any) -> Any:
    """The writer handle bound beside the compressor's store (read off the instance, never a class default)."""
    from agent.agent_init_session import writer_interface
    values = vars(compressor)
    return writer_interface(values.get("_persistence"), values.get("_session_db"))


def _rollback_durable_cooldown(
    compressor: Any, snapshot: dict[str, Any], authoritative: Optional[bool], durable_state: Optional[dict[str, Any]]
) -> None:
    """Recreate/clear the durable cooldown row from the attempt snapshot.
    Authoritative captures use the exact raw-row restore API (verifies read-back, propagates failure); the
    legacy path re-derives deadline/error best-effort."""
    session_db = vars(compressor).get("_session_db")
    session_id = vars(compressor).get("_session_id")
    if session_db is None or not session_id:
        return
    store = _compressor_interface(compressor)
    if authoritative is True and store is not None:
        if durable_state is None:
            raise RuntimeError("exact compression cooldown rollback API is unavailable")
        from persistence.conversation.messages import CooldownSnapshot
        store.messages.restore_compression_cooldown(session_id, CooldownSnapshot(
            durable_state["session_exists"], durable_state["cooldown_until"], durable_state["error"]))
        return
    if authoritative is True:
        restorer = getattr(type(session_db), "restore_compression_failure_cooldown_row", None)
        if not callable(restorer) or durable_state is None:
            raise RuntimeError("exact compression cooldown rollback API is unavailable")
        restorer(session_db, session_id, copy.deepcopy(durable_state))
        return
    from agent.conversation_compression import _swallow
    with _swallow('compression cooldown persistence rollback failed', exc_info=True):
        deadline = float(snapshot["_summary_failure_cooldown_until"] or 0.0)
        remaining = max(0.0, deadline - time.monotonic())
        if remaining > 0 and store is not None:
            store.messages.record_compression_cooldown(
                session_id, time.time() + remaining, snapshot.get("_last_summary_error"))
        elif remaining > 0:
            recorder = getattr(type(session_db), "record_compression_failure_cooldown", None)
            if callable(recorder):
                recorder(session_db, session_id, time.time() + remaining, snapshot.get("_last_summary_error"))
        elif store is not None:
            store.messages.clear_compression_cooldown(session_id)
        else:
            clearer = getattr(type(session_db), "clear_compression_failure_cooldown", None)
            if callable(clearer):
                clearer(session_db, session_id)


def _capture_authoritative_cooldown_under_lease(
    compressor: Any, attempt_snapshot: dict[str, Any]
) -> tuple[Optional[bool], Optional[dict[str, Any]]]:
    """Refresh and snapshot built-in durable cooldown state under the lease.
    Third-party compressors are not invoked: plugin code must not run under the lease. Returns ``False`` on
    durable read failure (rollback must not mistake unknown state for an empty row) and ``None`` when the
    legacy API is absent."""
    try:
        from agent.context_compressor import ContextCompressor
        if not isinstance(compressor, ContextCompressor):
            return None, None
        values = vars(compressor)
        session_db = values.get("_session_db")
        session_id = values.get("_session_id")
        if session_db is None or not session_id:
            # Unbound compressors have no durable row to mutate or restore.
            return None, None
        # Read the raw persisted row: the active getter filters expired rows and is not a lossless rollback snapshot.
        store = _compressor_interface(compressor)
        if store is not None:
            raw = store.messages.read_compression_cooldown_snapshot(session_id)
            durable_state = {"session_exists": raw.present, "cooldown_until": raw.until, "error": raw.error}
        else:
            raw_reader = getattr(type(session_db), "get_compression_failure_cooldown_row", None)
            if not callable(raw_reader):
                return False, None
            durable_state = raw_reader(session_db, session_id)
        if not isinstance(durable_state, dict):
            raise TypeError("raw compression cooldown snapshot must be a mapping")
        ContextCompressor.get_active_compression_failure_cooldown(compressor, refresh=True)
    except Exception as exc:
        logger.debug("authoritative compression cooldown capture failed: %s", exc)
        return False, None
    authoritative = getattr(compressor, "_last_cooldown_refresh_was_authoritative", None)
    if authoritative is not True:
        return authoritative, None
    values = vars(compressor)
    from agent.conversation_compression import _COMPRESSOR_COOLDOWN_STATE_FIELDS
    for name in _COMPRESSOR_COOLDOWN_STATE_FIELDS:
        if name in values:
            attempt_snapshot[name] = copy.deepcopy(values[name])
    return True, copy.deepcopy(durable_state)


def _session_was_rotated_by_compression(session_db: Any, session_id: str, store: Any = None) -> bool:
    """Return whether another path already rotated this compression parent (read through ``store``, the writer
    handle beside ``session_db``, when given)."""
    if store is not None:
        record = store.sessions.list_row(session_id)  # every turn start: no usage flush, no prompt JOIN
        return bool(record and record.ended_at is not None and record.end_reason == "compression")
    getter = getattr(type(session_db), "get_session", None)
    if not callable(getter):
        return False
    session = getter(session_db, session_id)
    return bool(session and session.get("ended_at") is not None and session.get("end_reason") == "compression")


def _held_rows(agent: Any, lease: Any, messages: list, durable: Any) -> tuple[Any, int]:
    """``durable`` (the rows of ``lease.sid``, with ids) as far as this turn's list reaches, and how many of its
    rows are the input this turn saved early itself (``save_input_before_compaction``).

    After that save the held list ends in an exact row: the input, or the last row of the handoff an earlier
    pass published. A newer row was appended meanwhile by another writer, such as a mirrored cron delivery.
    The lease watermark is capped below it, so publication clones it after the handoff instead of leaving it in
    the closed parent, and no summary or request of this turn reads it.

    The saved input is not growth by another writer: counting it would swap the live list, whose current message
    still holds its image parts, for the stored text of a history that repair had only made one row shorter. It
    counts only in the session it was saved in, by its row id: a later pass's child holds it under another id."""
    saved_sid, saved_row = vars(agent).get("_input_saved_for_compaction") or (None, None)
    if saved_sid is None or not isinstance(durable, list):
        return durable, 0
    if lease.watermark is not None:
        from agent.conversation_compression_watermark import held_watermark as _held_watermark
        cap = lease.watermark = _held_watermark(agent, lease.watermark, messages, None)
        durable = [m for m in durable if not isinstance(m.get("_row_id"), int) or m["_row_id"] <= cap]
    return durable, sum(saved_sid == lease.sid and m.get("_row_id") == saved_row for m in durable)


def _row_key(message: dict[str, Any]) -> str:
    """What the commit matches a row without a name by (``retired_row_payload``), as a comparable value."""
    from session_rules.turns import retired_row_payload

    payload = retired_row_payload(message)
    return json.dumps({**payload, "content": payload["content"] or None}, sort_keys=True, default=str)


def _name_held_rows(messages: list, rows: dict[int, dict[str, Any]], saved_row: int) -> tuple[set[int], bool]:
    """``(ids of ``rows`` the held list stands for, certain)``.

    A dict names its row by id or ``message_uid``, and the rows folded into it the same way. One it cannot name
    is matched by its loaded fields, as the commit does. Not ``certain`` when a dict stands for a row nothing
    identifies, or when more rows look alike than the list holds: one of them may be another writer's."""
    from agent.conversation_compression_archive import ABSORBED_ROW_IDS
    from session_rules.turns import (
        ABSORBED_MESSAGE_UIDS, MERGED_DURABLE_ROWS, OWN_ROW, RETIRED_DURABLE_ROWS, UNNAMED_DURABLE_ROWS, uid_list,
    )

    by_uid = {row["message_uid"]: row_id for row_id, row in rows.items() if row.get("message_uid")}
    held, certain, loaded = {saved_row}, True, False
    claims: Counter[str] = Counter()
    for m in messages:
        if not isinstance(m, dict) or m.get("_projected_orphan"):
            continue
        own = m["_row_id"] if m.get("_row_id") in rows else by_uid.get(m.get("message_uid"))
        nameless = own is None and not (m.get("_row_id") or m.get("message_uid"))  # else its own row is gone
        loaded = loaded or own not in (None, saved_row)
        folded = {r for r in m.get(ABSORBED_ROW_IDS) or () if r in rows}
        folded |= {by_uid[uid] for uid in uid_list(m.get(ABSORBED_MESSAGE_UIDS)) if uid in by_uid}
        held |= folded if own is None else {own, *folded}
        retired = [r for r in m.get(RETIRED_DURABLE_ROWS) or () if isinstance(r, dict)]
        merged = int(m.get(MERGED_DURABLE_ROWS) or 1) - 1
        dropped = [r for r in retired if not r.get(OWN_ROW)]
        if merged > sum(rows[r].get("role") == "user" for r in folded) or int(m.get(UNNAMED_DURABLE_ROWS) or 0) > len(dropped):
            certain = False
        named = Counter(_row_key(rows[r]) for r in folded)
        claims.update(Counter(map(_row_key, dropped)) - named)
        if nameless:
            claims[_row_key(next((r for r in retired if r.get(OWN_ROW)), m))] += 1
    if not loaded:
        return set(rows), True  # a client-managed history without row names: covered, as ever
    alike: dict[str, list[int]] = {}
    for row_id, row in rows.items():
        alike.setdefault(_row_key(row), []).append(row_id)
    for key, count in claims.items():
        unnamed = [r for r in alike.get(key, ()) if r not in held]
        if key not in alike or len(unnamed) > count:
            certain = False
        else:
            held.update(unnamed)
    return held, certain


def _cover_unseen_rows(agent: Any, lease: Any, messages: list, in_place: bool) -> tuple[bool, bool]:
    """``(in_place, safe)`` for this pass: keep rows another writer added between this turn's history load and
    the early save of its input (a mirrored cron delivery), which the held list does not have.

    Such a row sits below the saved input, so no watermark separates the two: a rotated child gets one id range,
    and would drop the row or copy the input twice. The in-place commit takes the exact ids it covers and
    re-appends every other row, so this pass commits in place whatever the configured mode, and the next pass
    is back to it. A finished exchange is not kept unread: a rotating pass adopts it as before.
    ``safe`` is False when a row's owner cannot be told: compaction is put off for the whole turn, because its
    later passes run after the turn-start mark is gone. The next turn loads the row with its history."""
    saved_sid, saved_row = vars(agent).get("_input_saved_for_compaction") or (None, None)
    if saved_sid is None or saved_sid != lease.sid or lease.db is None:
        return in_place, True
    try:
        rows = (_read_conversation(lease.store, lease.sid, include_row_ids=True) if lease.store is not None
                else lease.db.get_messages_as_conversation(lease.sid, include_row_ids=True))
    except Exception as exc:  # health: allow BLE001 -- unread rows are never archived; the caller releases the lease
        logger.warning("compression skipped: rows of session=%s could not be read (%s)", lease.sid, exc)
        return in_place, _put_compaction_off(agent)
    ids = {rid: m for m in rows if isinstance(rid := m.get("_row_id"), int)}
    if not isinstance(saved_row, int) or saved_row not in ids:
        return in_place, True  # an earlier in-place pass replaced it, and that commit already kept such rows
    known = {row_id: m for row_id, m in ids.items() if row_id <= saved_row}
    held, certain = _name_held_rows(messages, known, saved_row)
    below = sorted(row_id for row_id in known if row_id != saved_row)
    if not below or below[-1] in held:
        return in_place, True  # nothing landed right before the save
    if not certain:
        logger.info("compression deferred: session=%s has rows this turn may not have read", lease.sid)
        return in_place, _put_compaction_off(agent)
    if not in_place:
        newest = max((row_id for row_id in below if row_id in held), default=0)
        roles = [ids[row_id].get("role") for row_id in below if row_id > newest]
        if "user" in roles and "assistant" in roles[roles.index("user"):]:
            return False, True  # a turn another surface finished: ``_adopt_grown_durable_parent`` reads it in order
    lease.covered_ids = sorted(held)
    return True, True


def _put_compaction_off(agent: Any) -> bool:
    """No automatic compaction for the rest of this turn (``_bind_turn_identity`` lifts it). Always False."""
    agent._compaction_put_off = True
    agent._compression_blocked_transient = UNREAD_ROWS_BLOCK
    return False


def _active_watermark(store: Any, session_db: Any, session_id: str) -> int:
    """MAX(id) of the session's active rows (0 when none), through ``store`` when given, else ``session_db``."""
    if store is not None:
        return int(store.messages.active_watermark(session_id).last_active or 0)
    return session_db.get_active_message_watermark(session_id)


def _read_conversation(store: Any, session_id: str, *, include_row_ids: bool = False) -> list[dict[str, Any]]:
    """The session's active conversation as message dicts, read through the writer handle ``store``."""
    from persistence.conversation.messages import ConversationRequest
    return [message.as_openai_message() for message in store.messages.read_conversation(
        session_id, ConversationRequest(include_row_ids=include_row_ids))]


def _reopen_orphaned_parent(session_db: Any, session_id: str, store: Any = None) -> None:
    """Reopen a compression-ended parent that has no continuation and no lease holder."""
    orphan_reopener = getattr(type(session_db), "reopen_orphaned_compression_session", None)
    if store is None and not callable(orphan_reopener):
        return
    try:
        if store is not None:
            reopened = store.lineage.reopen_orphaned_compression(session_id)
        else:
            assert callable(orphan_reopener)
            reopened = orphan_reopener(session_db, session_id)
        if reopened:
            logger.warning("compression recovery: reopened orphaned session=%s with no continuation", session_id)
    except Exception as exc:
        logger.warning("orphaned compression session reopen failed for %s: %s", session_id, exc)


def _parent_deliberately_ended(session_db: Any, session_id: str, store: Any = None) -> bool:
    """True when the parent row was ended by a non-automatic reason. Fails OPEN: an
    unreadable row must not turn a cheap guard into a new way to lose compression."""
    reader = getattr(session_db, "get_session", None)
    if store is None and not callable(reader):
        return False
    try:
        from persistence.conversation.sessions import is_automatic_end_reason
        if store is not None:
            record = store.sessions.get(session_id)
            ended_at, end_reason = (None, None) if record is None else (record.ended_at, record.end_reason)
        else:
            assert callable(reader)
            row = reader(session_id) or {}
            ended_at, end_reason = row.get("ended_at"), row.get("end_reason")
        return ended_at is not None and not is_automatic_end_reason(end_reason)
    except Exception:  # health: allow BLE001 -- the guard fails open: an unreadable row never blocks compression
        return False
