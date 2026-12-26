"""Private operation identity for conversational scene planning."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Callable

from .inference import (
    MAX_INFERENCE_TEXT_BYTES,
    InferenceKind,
    SCENE_PLANNING_CONTRACT_ID,
    render_prompt,
)


SCENE_PLANNING_MARKER_KEY = "_scene_planning"
# Bound temporary prompt copies while sharing a vocabulary load across suffixes.
_TRIM_BATCH_SIZE = 8
_MARKER_VERSION = 2
_MARKER_KEYS = frozenset(
    {
        "version",
        "project_id",
        "character_id",
        "character_revision_id",
        "character_revision_digest",
        "mode",
        "operation_key_sha256",
        "intent_sha256",
        "proposal_source_operation_key_sha256",
        "proposal_index",
        "allowed_fields",
        "creator_edits",
    }
)
_SCENE_FIELDS = ("activity", "location", "camera", "lighting", "mood")


class ScenePlanningContextOverflow(ValueError):
    """The protected planning context does not fit request limits."""

    def __init__(
        self,
        *,
        input_tokens: int | None,
        input_limit: int,
        input_bytes: int | None = None,
        input_byte_limit: int | None = None,
    ) -> None:
        super().__init__("protected scene planning context exceeds request limits")
        self.input_tokens = input_tokens
        self.input_limit = input_limit
        self.input_bytes = input_bytes
        self.input_byte_limit = input_byte_limit


@dataclass(frozen=True, slots=True)
class ScenePlanningPrompt:
    """Describe the bounded request and the complete turn pairs it retains."""

    prompt: str
    turns: tuple[dict[str, str], ...]
    trimmed_pairs: int
    input_tokens: int


def build_scene_planning_prompt(
    *,
    mode: str,
    character_context: Mapping[str, object],
    original_brief: str,
    turns: tuple[Mapping[str, str], ...],
    active_proposal: Mapping[str, object] | None,
    creator_edits: Mapping[str, str | None],
    proposal_source_operation_key: str | None = None,
    proposal_index: int | None = None,
    allowed_fields: Sequence[str] = (),
    count_rendered_tokens: Callable[[tuple[str, ...]], Sequence[int]],
    context_tokens: int,
    output_tokens: int,
) -> ScenePlanningPrompt:
    """Trim only old assistant/creator pairs until the rendered request fits."""
    if mode not in {"assisted", "director"}:
        raise ValueError("scene planning mode is unsupported")
    if not isinstance(original_brief, str) or not original_brief.strip():
        raise ValueError("scene planning requires the original creator brief")
    if not isinstance(character_context, Mapping):
        raise TypeError("character_context must be a mapping")
    if not callable(count_rendered_tokens):
        raise TypeError("count_rendered_tokens must be callable")
    if (
        isinstance(context_tokens, bool)
        or not isinstance(context_tokens, int)
        or isinstance(output_tokens, bool)
        or not isinstance(output_tokens, int)
        or context_tokens <= 0
        or output_tokens <= 0
        or output_tokens >= context_tokens
    ):
        raise ValueError("scene planning token limits are invalid")
    if not isinstance(creator_edits, Mapping) or set(creator_edits) - set(_SCENE_FIELDS):
        raise ValueError("creator edits must use the structured scene fields")
    for name, value in creator_edits.items():
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"creator edit {name} must be text or an intentional clear")
    if active_proposal is not None:
        if not isinstance(active_proposal, Mapping) or set(active_proposal) - {
            "title",
            "summary",
            "theme",
            *_SCENE_FIELDS,
        }:
            raise ValueError("active proposal fields are invalid")
    normalized_fields = _validate_refinement_target(
        active_proposal=active_proposal,
        proposal_source_operation_key=proposal_source_operation_key,
        proposal_index=proposal_index,
        allowed_fields=allowed_fields,
    )
    all_turns = [dict(turn) for turn in turns]
    validate_scene_planning_turns(all_turns)
    input_limit = context_tokens - output_tokens
    max_trimmed_pairs = max(0, (len(all_turns) - 2) // 2)
    last_count: int | None = None
    protected_bytes: int | None = None
    batch: list[tuple[int, str, str]] = []
    for trimmed_pairs in range(max_trimmed_pairs + 1):
        retained_turns = all_turns[trimmed_pairs * 2 :]
        planning_input: dict[str, object] = {
            "mode": mode,
            "character_context": dict(character_context),
            "original_brief": original_brief,
            "turns": [
                {"role": turn["role"], "content": turn["content"]}
                for turn in retained_turns
            ],
            "active_proposal": (
                None if active_proposal is None else dict(active_proposal)
            ),
            "proposal_index": proposal_index,
            "allowed_fields": list(normalized_fields),
            "creator_edits": dict(creator_edits),
        }
        encoded = json.dumps(
            planning_input,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        encoded_bytes = len(encoded.encode("utf-8"))
        if encoded_bytes > MAX_INFERENCE_TEXT_BYTES:
            protected_bytes = encoded_bytes
            continue
        protected_bytes = None
        rendered = render_prompt(
            InferenceKind.TEXT,
            encoded,
            contract_id=SCENE_PLANNING_CONTRACT_ID,
        )
        batch.append((trimmed_pairs, encoded, rendered))
        if len(batch) < _TRIM_BATCH_SIZE and trimmed_pairs < max_trimmed_pairs:
            continue
        token_counts = count_rendered_tokens(tuple(item[2] for item in batch))
        if not isinstance(token_counts, Sequence) or isinstance(
            token_counts, (str, bytes)
        ) or len(token_counts) != len(batch):
            raise ValueError("native tokenizer returned an invalid batch")
        if any(
            isinstance(token_count, bool)
            or not isinstance(token_count, int)
            or token_count <= 0
            for token_count in token_counts
        ):
            raise ValueError("native tokenizer returned an invalid count")
        for (removed, prompt, _), token_count in zip(batch, token_counts, strict=True):
            if token_count <= input_limit:
                return ScenePlanningPrompt(
                    prompt=prompt,
                    turns=tuple(all_turns[removed * 2 :]),
                    trimmed_pairs=removed,
                    input_tokens=token_count,
                )
        last_count = token_counts[-1]
        batch.clear()
    if protected_bytes is not None:
        raise ScenePlanningContextOverflow(
            input_tokens=last_count,
            input_limit=input_limit,
            input_bytes=protected_bytes,
            input_byte_limit=MAX_INFERENCE_TEXT_BYTES,
        )
    if last_count is None:
        raise ValueError("no scene planning context candidate was evaluated")
    raise ScenePlanningContextOverflow(input_tokens=last_count, input_limit=input_limit)


def merge_scene_planning_refinement(
    active_proposal: Mapping[str, object],
    changes: Mapping[str, str | None],
    creator_edits: Mapping[str, str | None],
    *,
    allowed_fields: Sequence[str],
) -> dict[str, object]:
    """Apply targeted changes while preserving untouched fields and creator edits."""
    if set(changes) - set(_SCENE_FIELDS) or set(creator_edits) - set(_SCENE_FIELDS):
        raise ValueError("scene refinement must use the structured scene fields")
    validate_scene_planning_refinement_fields(changes, allowed_fields)
    result = dict(active_proposal)
    for name, value in changes.items():
        if name not in creator_edits:
            result[name] = value
    result.update(creator_edits)
    return result


class ScenePlanningHistoryPendingError(ValueError):
    """Indicate that a referenced planning operation has no settled response."""


def validate_scene_planning_refinement_history(
    *,
    turns: Sequence[Mapping[str, object]],
    active_proposal: Mapping[str, object],
    proposal_source_operation_key: str,
    proposal_index: int,
    character_revision_id: str,
    character_revision_digest: str,
    load_operation: Callable[
        [str], tuple[Mapping[str, object], Mapping[str, object]] | None
    ],
) -> None:
    """Check a refinement target against its durable proposal and turn history."""
    if not callable(load_operation):
        raise TypeError("scene planning operation lookup must be callable")
    if (
        not isinstance(proposal_source_operation_key, str)
        or not proposal_source_operation_key
        or isinstance(proposal_index, bool)
        or not isinstance(proposal_index, int)
        or proposal_index < 0
    ):
        raise ValueError("scene refinement proposal target is invalid")

    normalized_turns = [dict(turn) for turn in turns]
    validate_scene_planning_turns(normalized_turns)
    source_turn_positions = [
        position
        for position, turn in enumerate(normalized_turns)
        if turn.get("role") == "assistant"
        and turn.get("operation_key") == proposal_source_operation_key
    ]
    if len(source_turn_positions) != 1:
        raise ValueError("scene refinement proposal is absent from durable history")
    source_turn_position = source_turn_positions[0]
    operations: list[
        tuple[str, Mapping[str, object], Mapping[str, object], Mapping[str, object]]
    ] = []
    seen_keys: set[str] = set()
    for turn in normalized_turns[source_turn_position:]:
        if turn["role"] != "assistant":
            continue
        operation_key = turn.get("operation_key")
        if not isinstance(operation_key, str) or not operation_key:
            raise ValueError("scene refinement history is missing durable assistant identity")
        if operation_key in seen_keys:
            raise ValueError("scene refinement history repeats an assistant operation")
        seen_keys.add(operation_key)
        loaded = load_operation(operation_key)
        if loaded is None:
            raise ScenePlanningHistoryPendingError(
                "scene refinement history references an unavailable operation"
            )
        operation, marker = loaded
        if operation.get("status") != "succeeded":
            raise ScenePlanningHistoryPendingError(
                "scene refinement history operation is not settled"
            )
        if (
            marker.get("character_revision_id") != character_revision_id
            or marker.get("character_revision_digest") != character_revision_digest
        ):
            raise ValueError("scene refinement history operation identity is invalid")
        response = operation.get("response")
        if not isinstance(response, Mapping):
            raise ValueError("scene refinement history operation has no response")
        try:
            transcript_response = json.loads(str(turn["content"]))
        except (TypeError, ValueError) as error:
            raise ValueError("scene refinement history response is malformed") from error
        if transcript_response != response:
            raise ValueError("scene refinement history response does not match its operation")
        operations.append((operation_key, operation, marker, response))

    if not operations or operations[0][0] != proposal_source_operation_key:
        raise ValueError("scene refinement proposal source is not the current proposal set")
    source_response = operations[0][3]
    source_proposals = source_response.get("proposals")
    if (
        source_response.get("status") != "proposals"
        or not isinstance(source_proposals, list)
        or proposal_index >= len(source_proposals)
        or any(
            response.get("status") == "proposals"
            for _key, _operation, _marker, response in operations[1:]
        )
    ):
        raise ValueError("scene refinement proposal source is not the current proposal set")
    source_proposal = source_proposals[proposal_index]
    if not isinstance(source_proposal, Mapping):
        raise ValueError("scene refinement proposal record is invalid")
    source_fields = source_proposal.get("fields")
    if not isinstance(source_fields, Mapping) or set(source_fields) != set(_SCENE_FIELDS):
        raise ValueError("scene refinement proposal fields are invalid")
    if any(
        value is not None and (not isinstance(value, str) or not value.strip())
        for value in source_fields.values()
    ):
        raise ValueError("scene refinement proposal fields are invalid")
    if (
        not isinstance(source_proposal.get("title"), str)
        or not isinstance(source_proposal.get("summary"), str)
        or not (
            source_proposal.get("theme") is None
            or isinstance(source_proposal.get("theme"), str)
        )
    ):
        raise ValueError("scene refinement proposal identity is invalid")

    expected: dict[str, object] = {
        "title": source_proposal["title"],
        "summary": source_proposal["summary"],
        "theme": source_proposal["theme"],
        **dict(source_fields),
    }
    if any(
        active_proposal.get(field) != expected[field]
        for field in ("title", "summary", "theme")
    ):
        raise ValueError("scene refinement proposal identity changed")
    source_digest = hashlib.sha256(
        proposal_source_operation_key.encode("utf-8")
    ).hexdigest()
    for _key, _operation, marker, response in operations[1:]:
        if response.get("status") != "refinement":
            continue
        if (
            marker.get("proposal_source_operation_key_sha256") != source_digest
            or marker.get("proposal_index") != proposal_index
        ):
            continue
        changes = response.get("changes")
        if not isinstance(changes, Mapping):
            raise ValueError("scene refinement history changes are invalid")
        allowed_fields = marker.get("allowed_fields")
        creator_edits = _normalize_creator_edits(marker.get("creator_edits"))
        validate_scene_planning_refinement_fields(changes, allowed_fields)
        expected = merge_scene_planning_refinement(
            expected,
            changes,
            creator_edits,
            allowed_fields=allowed_fields,
        )

    if dict(active_proposal) != expected:
        raise ValueError("scene refinement proposal fields changed outside the submitted history")


def validate_scene_planning_refinement_fields(
    changes: Mapping[str, object], allowed_fields: Sequence[str]
) -> None:
    """Reject refinement output that exceeds its submitted structured field set."""
    if not isinstance(changes, Mapping) or set(changes) - set(_SCENE_FIELDS):
        raise ValueError("scene refinement must use the structured scene fields")
    unauthorized = set(changes) - set(_normalize_allowed_fields(allowed_fields))
    if unauthorized:
        raise ValueError("scene refinement changes fields outside the submitted field allowlist")


def _normalize_allowed_fields(fields: Sequence[str]) -> tuple[str, ...]:
    if isinstance(fields, (str, bytes)) or not isinstance(fields, Sequence):
        raise ValueError("scene refinement fields must be a list")
    if any(not isinstance(field, str) or field not in _SCENE_FIELDS for field in fields):
        raise ValueError("scene refinement fields must use structured scene fields")
    if len(set(fields)) != len(fields):
        raise ValueError("scene refinement fields must not contain duplicates")
    return tuple(field for field in _SCENE_FIELDS if field in fields)


def _validate_refinement_target(
    *,
    active_proposal: Mapping[str, object] | None,
    proposal_source_operation_key: str | None,
    proposal_index: int | None,
    allowed_fields: Sequence[str],
) -> tuple[str, ...]:
    fields = _normalize_allowed_fields(allowed_fields)
    if active_proposal is None:
        if proposal_source_operation_key is not None or proposal_index is not None or fields:
            raise ValueError("scene refinement target is missing its active proposal")
        return fields
    if (
        not isinstance(proposal_source_operation_key, str)
        or not proposal_source_operation_key
        or isinstance(proposal_index, bool)
        or not isinstance(proposal_index, int)
        or proposal_index < 0
    ):
        raise ValueError("scene refinement requires a valid proposal target and field allowlist")
    return fields


def validate_scene_planning_turns(turns: Sequence[Mapping[str, object]]) -> None:
    """Reject transcript shapes that cannot represent completed planning turns."""
    if isinstance(turns, (str, bytes)) or not isinstance(turns, Sequence):
        raise ValueError("planning turns must be a sequence")
    if not turns:
        return
    if len(turns) % 2 != 0:
        raise ValueError("planning history must end with a creator turn")
    for index, turn in enumerate(turns):
        if not isinstance(turn, Mapping):
            raise ValueError("planning turns must alternate from assistant to creator")
        expected_role = "assistant" if index % 2 == 0 else "creator"
        expected_keys = {"role", "content"}
        operation_key = turn.get("operation_key")
        if expected_role == "assistant" and operation_key is not None:
            expected_keys.add("operation_key")
        if (
            set(turn) != expected_keys
            or turn.get("role") != expected_role
            or not isinstance(turn.get("content"), str)
            or not turn["content"].strip()
            or (
                expected_role == "assistant"
                and operation_key is not None
                and (not isinstance(operation_key, str) or not operation_key)
            )
        ):
            raise ValueError("planning turns must alternate from assistant to creator")


def make_scene_planning_marker(
    *,
    project_id: str,
    character_id: str,
    character_revision_id: str,
    character_revision_digest: str,
    mode: str,
    idempotency_key: str,
    intent_sha256: str,
    proposal_source_operation_key: str | None = None,
    proposal_index: int | None = None,
    allowed_fields: Sequence[str] = (),
    creator_edits: Mapping[str, str | None] | None = None,
) -> dict[str, object]:
    """Bind a durable planning job to its Project, pinned revision, and turn key."""
    if not isinstance(idempotency_key, str) or not idempotency_key:
        raise ValueError("planning operation key must be non-empty text")
    fields = _normalize_allowed_fields(allowed_fields)
    if proposal_source_operation_key is None:
        if proposal_index is not None or fields:
            raise ValueError("planning proposal target is incomplete")
        source_key_digest = None
    else:
        if (
            not isinstance(proposal_source_operation_key, str)
            or not proposal_source_operation_key
            or isinstance(proposal_index, bool)
            or not isinstance(proposal_index, int)
            or proposal_index < 0
        ):
            raise ValueError("planning proposal target is invalid")
        source_key_digest = hashlib.sha256(
            proposal_source_operation_key.encode("utf-8")
        ).hexdigest()
    marker: dict[str, object] = {
        "version": _MARKER_VERSION,
        "project_id": project_id,
        "character_id": character_id,
        "character_revision_id": character_revision_id,
        "character_revision_digest": character_revision_digest,
        "mode": mode,
        "operation_key_sha256": hashlib.sha256(
            idempotency_key.encode("utf-8")
        ).hexdigest(),
        "intent_sha256": intent_sha256,
        "proposal_source_operation_key_sha256": source_key_digest,
        "proposal_index": proposal_index,
        "allowed_fields": list(fields),
        "creator_edits": _normalize_creator_edits(
            {} if creator_edits is None else creator_edits
        ),
    }
    return validate_scene_planning_marker(marker)


def validate_scene_planning_marker(value: object) -> dict[str, object]:
    """Validate the small server-side identity stored with a planning request."""
    if not isinstance(value, Mapping) or frozenset(value) != _MARKER_KEYS:
        raise ValueError("scene planning marker fields are invalid")
    version = value.get("version")
    if isinstance(version, bool) or version != _MARKER_VERSION:
        raise ValueError("scene planning marker version is unsupported")
    marker: dict[str, object] = {"version": _MARKER_VERSION}
    for name in ("project_id", "character_id", "character_revision_id"):
        item = value.get(name)
        if (
            not isinstance(item, str)
            or not item
            or len(item.encode("utf-8")) > 255
            or any(ord(character) < 32 for character in item)
        ):
            raise ValueError(f"scene planning {name} is invalid")
        marker[name] = item
    for name in (
        "character_revision_digest",
        "operation_key_sha256",
        "intent_sha256",
    ):
        digest = value.get(name)
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise ValueError(f"scene planning {name} must be a lowercase SHA-256 digest")
        marker[name] = digest
    source_digest = value.get("proposal_source_operation_key_sha256")
    if source_digest is not None and (
        not isinstance(source_digest, str)
        or len(source_digest) != 64
        or any(character not in "0123456789abcdef" for character in source_digest)
    ):
        raise ValueError("scene planning proposal source must be a lowercase SHA-256 digest")
    proposal_index = value.get("proposal_index")
    allowed_fields = value.get("allowed_fields")
    if proposal_index is not None and (
        isinstance(proposal_index, bool)
        or not isinstance(proposal_index, int)
        or proposal_index < 0
    ):
        raise ValueError("scene planning proposal index is invalid")
    normalized_fields = _normalize_allowed_fields(allowed_fields)
    if list(normalized_fields) != allowed_fields:
        raise ValueError("scene planning field allowlist is not canonical")
    creator_edits = _normalize_creator_edits(value.get("creator_edits"))
    if (source_digest is None) != (proposal_index is None) or (
        source_digest is None and normalized_fields
    ):
        raise ValueError("scene planning proposal target is incomplete")
    marker["proposal_source_operation_key_sha256"] = source_digest
    marker["proposal_index"] = proposal_index
    marker["allowed_fields"] = list(normalized_fields)
    marker["creator_edits"] = creator_edits
    mode = value.get("mode")
    if mode not in {"assisted", "director"}:
        raise ValueError("scene planning mode is unsupported")
    marker["mode"] = mode
    return marker


def _normalize_creator_edits(value: object) -> dict[str, str | None]:
    if not isinstance(value, Mapping) or set(value) - set(_SCENE_FIELDS):
        raise ValueError("scene planning creator edits must use structured fields")
    result: dict[str, str | None] = {}
    for name in _SCENE_FIELDS:
        if name not in value:
            continue
        item = value[name]
        if item is not None and (not isinstance(item, str) or not item.strip()):
            raise ValueError("scene planning creator edits must be text or an intentional clear")
        result[name] = item
    return result


def scene_planning_intent_sha256(
    *,
    mode: str,
    character_revision_id: str,
    character_revision_digest: str,
    original_brief: str,
    turns: tuple[Mapping[str, str], ...],
    active_proposal: Mapping[str, object] | None,
    creator_edits: Mapping[str, str | None],
    proposal_source_operation_key: str | None = None,
    proposal_index: int | None = None,
    allowed_fields: Sequence[str] = (),
) -> str:
    """Hash the immutable creator input used to recover one planning turn."""
    fields = _validate_refinement_target(
        active_proposal=active_proposal,
        proposal_source_operation_key=proposal_source_operation_key,
        proposal_index=proposal_index,
        allowed_fields=allowed_fields,
    )
    payload = {
        "mode": mode,
        "character_revision_id": character_revision_id,
        "character_revision_digest": character_revision_digest,
        "original_brief": original_brief,
        "turns": [dict(turn) for turn in turns],
        "active_proposal": (
            None if active_proposal is None else dict(active_proposal)
        ),
        "proposal_source_operation_key": proposal_source_operation_key,
        "proposal_index": proposal_index,
        "allowed_fields": list(fields),
        "creator_edits": dict(creator_edits),
    }
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()
