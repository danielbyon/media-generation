"""Bind transient character analysis to durable inference requests."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from collections.abc import Mapping, Sequence


ANALYSIS_MARKER_KEY = "_character_analysis"
ANALYSIS_MARKER_VERSION = 1


def canonical_json(value: object) -> str:
    """Encode intent with stable key ordering and no nonstandard numbers."""
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def sha256_json(value: object) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def character_analysis_intent(marker: Mapping[str, object]) -> dict[str, object]:
    """Return the fields that every reference request in one start must share."""
    return {
        name: marker[name]
        for name in (
            "version",
            "start_key_sha256",
            "session_id",
            "project_id",
            "character_id",
            "expected_current_revision_id",
            "configuration_sha256",
            "response_contract",
            "attempt_policy",
            "references",
        )
    }


def make_character_analysis_marker(
    *,
    start_key_sha256: str,
    session_id: str,
    project_id: str,
    character_id: str | None,
    expected_current_revision_id: str | None,
    configuration_sha256: str,
    response_contract: Mapping[str, str],
    references: Sequence[Mapping[str, object]],
    submitted_reference_id: str,
) -> dict[str, object]:
    """Build one reference's marker from the complete analysis start intent."""
    marker: dict[str, object] = {
        "version": ANALYSIS_MARKER_VERSION,
        "start_key_sha256": start_key_sha256,
        "session_id": session_id,
        "project_id": project_id,
        "character_id": character_id,
        "expected_current_revision_id": expected_current_revision_id,
        "configuration_sha256": configuration_sha256,
        "response_contract": dict(response_contract),
        "attempt_policy": 1,
        "references": [dict(reference) for reference in references],
        "submitted_reference_id": submitted_reference_id,
    }
    marker["intent_sha256"] = sha256_json(character_analysis_intent(marker))
    return validate_character_analysis_marker(marker)


def validate_character_analysis_marker(value: object) -> dict[str, object]:
    """Reject markers that do not bind one request to a complete start intent."""
    expected_keys = {
        "version",
        "start_key_sha256",
        "intent_sha256",
        "session_id",
        "project_id",
        "character_id",
        "expected_current_revision_id",
        "configuration_sha256",
        "response_contract",
        "attempt_policy",
        "references",
        "submitted_reference_id",
    }
    if not isinstance(value, Mapping) or set(value) != expected_keys:
        raise ValueError("character analysis marker is malformed")
    marker = dict(value)
    if type(marker["version"]) is not int or marker["version"] != ANALYSIS_MARKER_VERSION:
        raise ValueError("character analysis marker version is unsupported")
    if type(marker["attempt_policy"]) is not int or marker["attempt_policy"] != 1:
        raise ValueError("character analysis attempt policy is unsupported")
    for name in (
        "start_key_sha256",
        "intent_sha256",
        "configuration_sha256",
    ):
        digest = marker[name]
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise ValueError("character analysis identity must use SHA-256 digests")
    for name in ("session_id", "project_id", "submitted_reference_id"):
        item = marker[name]
        if not isinstance(item, str) or not item or len(item.encode("utf-8")) > 255:
            raise ValueError(f"character analysis {name} is invalid")
    for name in ("character_id", "expected_current_revision_id"):
        item = marker[name]
        if item is not None and (
            not isinstance(item, str) or not item or len(item.encode("utf-8")) > 255
        ):
            raise ValueError(f"character analysis {name} is invalid")
    if (marker["character_id"] is None) != (
        marker["expected_current_revision_id"] is None
    ):
        raise ValueError("character analysis target identity is incomplete")
    contract = marker["response_contract"]
    if not isinstance(contract, Mapping) or not contract:
        raise ValueError("character analysis response contract is invalid")
    references = marker["references"]
    if not isinstance(references, list) or not references or len(references) > 32:
        raise ValueError("character analysis reference set is invalid")
    normalized_references: list[dict[str, object]] = []
    seen_ids: set[str] = set()
    submitted_reference_found = False
    for reference in references:
        if not isinstance(reference, Mapping) or set(reference) != {
            "artifact_id",
            "content_sha256",
            "reuse_job_id",
        }:
            raise ValueError("character analysis reference intent is malformed")
        artifact_id = reference["artifact_id"]
        content_sha256 = reference["content_sha256"]
        reuse_job_id = reference["reuse_job_id"]
        if (
            not isinstance(artifact_id, str)
            or not artifact_id
            or len(artifact_id.encode("utf-8")) > 255
            or artifact_id in seen_ids
        ):
            raise ValueError("character analysis reference identity is invalid")
        if (
            not isinstance(content_sha256, str)
            or len(content_sha256) != 64
            or any(character not in "0123456789abcdef" for character in content_sha256)
        ):
            raise ValueError("character analysis reference digest is invalid")
        if reuse_job_id is not None and (
            not isinstance(reuse_job_id, str)
            or not reuse_job_id
            or len(reuse_job_id.encode("utf-8")) > 255
        ):
            raise ValueError("character analysis reused job identity is invalid")
        seen_ids.add(artifact_id)
        if artifact_id == marker["submitted_reference_id"] and reuse_job_id is None:
            submitted_reference_found = True
        normalized_references.append(
            {
                "artifact_id": artifact_id,
                "content_sha256": content_sha256,
                "reuse_job_id": reuse_job_id,
            }
        )
    marker["references"] = normalized_references
    if not submitted_reference_found:
        raise ValueError("character analysis request does not identify a new reference")
    if marker["intent_sha256"] != sha256_json(character_analysis_intent(marker)):
        raise ValueError("character analysis start intent digest does not match")
    return marker


def analysis_idempotency_prefix(start_key_sha256: str) -> str:
    if not _is_sha256(start_key_sha256):
        raise ValueError("analysis start key digest is invalid")
    return f"ca1:{start_key_sha256}:"


def analysis_reference_idempotency_key(
    start_key_sha256: str, reference_id: str
) -> str:
    if not isinstance(reference_id, str) or not reference_id:
        raise ValueError("analysis reference id is invalid")
    reference_sha256 = hashlib.sha256(reference_id.encode("utf-8")).hexdigest()
    return f"{analysis_idempotency_prefix(start_key_sha256)}{reference_sha256}"


def aggregate_character_analysis(
    results: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    """Group validated traits without hiding cross-reference disagreements."""
    groups: dict[str, dict[str, dict[str, object]]] = defaultdict(dict)
    display_keys: dict[str, str] = {}
    for result in results:
        reference_id = result.get("reference_id")
        content_sha256 = result.get("content_sha256")
        traits = result.get("traits")
        if (
            not isinstance(reference_id, str)
            or not isinstance(content_sha256, str)
            or not isinstance(traits, list)
        ):
            continue
        for trait in traits:
            if not isinstance(trait, Mapping):
                continue
            key = trait.get("key")
            value = trait.get("value")
            observation = trait.get("observation")
            uncertainty = trait.get("uncertainty_note")
            if not all(
                isinstance(item, str) and item.strip()
                for item in (key, value, observation, uncertainty)
            ):
                continue
            key_identity = _normalize_trait_text(key)
            value_identity = _normalize_trait_text(value)
            if not key_identity or not value_identity:
                continue
            display_key = key.strip()
            if key_identity not in display_keys or display_key < display_keys[key_identity]:
                display_keys[key_identity] = display_key
            alternative = groups[key_identity].setdefault(
                value_identity,
                {"value": value.strip(), "observations": []},
            )
            if value.strip() < str(alternative["value"]):
                alternative["value"] = value.strip()
            alternative["observations"].append(
                {
                    "reference_id": reference_id,
                    "content_sha256": content_sha256,
                    "observation": observation.strip(),
                    "uncertainty_note": uncertainty.strip(),
                }
            )
    aggregated: list[dict[str, object]] = []
    for key_identity in sorted(groups):
        alternatives = []
        for value_identity in sorted(groups[key_identity]):
            group = groups[key_identity][value_identity]
            observations = group["observations"]
            observations.sort(
                key=lambda item: (
                    str(item["reference_id"]),
                    str(item["content_sha256"]),
                    str(item["observation"]),
                    str(item["uncertainty_note"]),
                )
            )
            alternatives.append(
                {"value": group["value"], "observations": observations}
            )
        aggregated.append(
            {
                "key": display_keys[key_identity],
                "conflict": len(alternatives) > 1,
                "alternatives": alternatives,
            }
        )
    return aggregated


def _normalize_trait_text(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).casefold()
    return re.sub(r"\s+", " ", normalized).strip()


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )
