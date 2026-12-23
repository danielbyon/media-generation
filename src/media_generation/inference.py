"""Validate the built-in text and vision inference response contracts."""

from __future__ import annotations

import json
import hashlib
import math
import re
from copy import deepcopy
from dataclasses import dataclass
from enum import StrEnum
from importlib.metadata import PackageNotFoundError, version

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError


class ResponseCategory(StrEnum):
    """Classify a response or a generation outcome reported by its caller."""

    VALID_OUTPUT = "valid_output"
    REFUSAL = "refusal"
    INCOMPLETE_JSON_AT_EOF = "incomplete_json_at_eof"
    MALFORMED_JSON_UNKNOWN_TERMINATION = "malformed_json_unknown_termination"
    SCHEMA_REJECTION = "schema_rejection"
    SEMANTIC_REJECTION = "semantic_rejection"
    GENERATION_TRUNCATED = "generation_truncated"
    RESPONSE_CAPTURE_OVERFLOW = "response_capture_overflow"
    RUNTIME_FAILURE = "runtime_failure"
    CANCELLED = "cancelled"
    TIMEOUT = "timeout"


class ScenePlanningSchemaFailureCode(StrEnum):
    """Classify a planning schema failure without retaining validator text."""

    REQUIRED = "required"
    TYPE = "type"
    CONST = "const"
    ADDITIONAL_PROPERTIES = "additional_properties"
    MIN_LENGTH = "min_length"
    MAX_LENGTH = "max_length"
    MIN_ITEMS = "min_items"
    MAX_ITEMS = "max_items"
    MIN_PROPERTIES = "min_properties"
    ONE_OF_MISMATCH = "one_of_mismatch"
    UNKNOWN = "unknown"


class ScenePlanningSchemaPathId(StrEnum):
    """Name a fixed location in the scene-planning response schema."""

    UNKNOWN = "unknown"
    CLARIFICATION = "clarification"
    CLARIFICATION_MESSAGE = "clarification.message"
    CLARIFICATION_QUESTION = "clarification.question"
    PROPOSALS = "proposals"
    PROPOSAL = "proposal"
    PROPOSAL_MESSAGE = "proposals.message"
    PROPOSAL_TITLE = "proposal.title"
    PROPOSAL_SUMMARY = "proposal.summary"
    PROPOSAL_THEME = "proposal.theme"
    PROPOSAL_FIELDS = "proposal.fields"
    PROPOSAL_ACTIVITY = "proposal.fields.activity"
    PROPOSAL_LOCATION = "proposal.fields.location"
    PROPOSAL_CAMERA = "proposal.fields.camera"
    PROPOSAL_LIGHTING = "proposal.fields.lighting"
    PROPOSAL_MOOD = "proposal.fields.mood"
    REFINEMENT = "refinement"
    REFINEMENT_MESSAGE = "refinement.message"
    REFINEMENT_CHANGES = "refinement.changes"
    REFINEMENT_ACTIVITY = "refinement.changes.activity"
    REFINEMENT_LOCATION = "refinement.changes.location"
    REFINEMENT_CAMERA = "refinement.changes.camera"
    REFINEMENT_LIGHTING = "refinement.changes.lighting"
    REFINEMENT_MOOD = "refinement.changes.mood"
    REFUSED = "refused"
    REFUSED_REASON = "refused.reason"


class InferenceKind(StrEnum):
    """Select one of the fixed text or image response contracts."""

    TEXT = "text"
    VISION = "vision"


CHARACTER_ANALYSIS_CONTRACT_ID = "character-analysis/v1"
SCENE_PLANNING_CONTRACT_ID = "scene-planning/v1"


@dataclass(frozen=True, slots=True)
class ResponseResult:
    """Hold a response outcome and its optional validation details."""

    category: ResponseCategory
    value: object | None = None
    detail: str | None = None
    schema_failure_code: ScenePlanningSchemaFailureCode | None = None
    schema_path_id: ScenePlanningSchemaPathId | None = None

    @property
    def repair_eligible(self) -> bool:
        """Return whether this category can be sent for a repair attempt."""
        return is_repair_eligible(self.category)


_REPAIRABLE_CATEGORIES = frozenset(
    {
        ResponseCategory.INCOMPLETE_JSON_AT_EOF,
        ResponseCategory.MALFORMED_JSON_UNKNOWN_TERMINATION,
        ResponseCategory.SCHEMA_REJECTION,
        ResponseCategory.SEMANTIC_REJECTION,
        ResponseCategory.GENERATION_TRUNCATED,
    }
)

_TEXT_RESPONSE_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "oneOf": [
        {
            "type": "object",
            "properties": {
                "status": {"const": "ok"},
                "answer": {"type": "string", "minLength": 1},
                "evidence_spans": {
                    "type": "array",
                    "items": {"type": "string", "minLength": 1},
                },
            },
            "required": ["status", "answer", "evidence_spans"],
            "additionalProperties": False,
        },
        {
            "type": "object",
            "properties": {
                "status": {"const": "refused"},
                "reason": {"type": "string", "minLength": 1},
            },
            "required": ["status", "reason"],
            "additionalProperties": False,
        },
    ],
}

_VISION_RESPONSE_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "oneOf": [
        {
            "type": "object",
            "properties": {
                "status": {"const": "ok"},
                "observations": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "label": {"type": "string", "minLength": 1},
                            "normalized_box": {
                                "type": "array",
                                "items": {"type": "number"},
                                "minItems": 4,
                                "maxItems": 4,
                            },
                        },
                        "required": ["label", "normalized_box"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["status", "observations"],
            "additionalProperties": False,
        },
        {
            "type": "object",
            "properties": {
                "status": {"const": "refused"},
                "reason": {"type": "string", "minLength": 1},
            },
            "required": ["status", "reason"],
            "additionalProperties": False,
        },
    ],
}
_CHARACTER_ANALYSIS_RESPONSE_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "oneOf": [
        {
            "type": "object",
            "properties": {
                "status": {"const": "ok"},
                "traits": {
                    "type": "array",
                    "maxItems": 48,
                    "items": {
                        "type": "object",
                        "properties": {
                            "key": {"type": "string", "minLength": 1, "maxLength": 80},
                            "value": {"type": "string", "minLength": 1, "maxLength": 240},
                            "observation": {
                                "type": "string",
                                "minLength": 1,
                                "maxLength": 500,
                            },
                            "uncertainty_note": {
                                "type": "string",
                                "minLength": 1,
                                "maxLength": 300,
                            },
                        },
                        "required": ["key", "value", "observation", "uncertainty_note"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["status", "traits"],
            "additionalProperties": False,
        },
        {
            "type": "object",
            "properties": {
                "status": {"const": "refused"},
                "reason": {"type": "string", "minLength": 1, "maxLength": 300},
            },
            "required": ["status", "reason"],
            "additionalProperties": False,
        },
    ],
}

_SCENE_PLANNING_RESPONSE_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "oneOf": [
        {
            "type": "object",
            "properties": {
                "status": {"const": "clarification"},
                "message": {"type": "string", "minLength": 1, "maxLength": 1200},
                "question": {"type": "string", "minLength": 1, "maxLength": 600},
            },
            "required": ["status", "message", "question"],
            "additionalProperties": False,
        },
        {
            "type": "object",
            "properties": {
                "status": {"const": "proposals"},
                "message": {"type": "string", "minLength": 1, "maxLength": 1200},
                "proposals": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 4,
                    "items": {
                        "type": "object",
                        "properties": {
                            "title": {"type": "string", "minLength": 1, "maxLength": 160},
                            "summary": {"type": "string", "minLength": 1, "maxLength": 1200},
                            "theme": {
                                "oneOf": [
                                    {"type": "string", "minLength": 1, "maxLength": 200},
                                    {"type": "null"},
                                ]
                            },
                            "fields": {
                                "type": "object",
                                "properties": {
                                    name: {
                                        "oneOf": [
                                            {"type": "string", "minLength": 1, "maxLength": 1000},
                                            {"type": "null"},
                                        ]
                                    }
                                    for name in ("activity", "location", "camera", "lighting", "mood")
                                },
                                "required": ["activity", "location", "camera", "lighting", "mood"],
                                "additionalProperties": False,
                            },
                        },
                        "required": ["title", "summary", "theme", "fields"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["status", "message", "proposals"],
            "additionalProperties": False,
        },
        {
            "type": "object",
            "properties": {
                "status": {"const": "refinement"},
                "message": {"type": "string", "minLength": 1, "maxLength": 1200},
                "changes": {
                    "type": "object",
                    "properties": {
                        name: {
                            "oneOf": [
                                {"type": "string", "minLength": 1, "maxLength": 1000},
                                {"type": "null"},
                            ]
                        }
                        for name in ("activity", "location", "camera", "lighting", "mood")
                    },
                    "minProperties": 1,
                    "additionalProperties": False,
                },
            },
            "required": ["status", "message", "changes"],
            "additionalProperties": False,
        },
        {
            "type": "object",
            "properties": {
                "status": {"const": "refused"},
                "reason": {"type": "string", "minLength": 1, "maxLength": 300},
            },
            "required": ["status", "reason"],
            "additionalProperties": False,
        },
    ],
}

_SCHEMA_VERSIONS = {
    InferenceKind.TEXT: "local-inference-text-response/v1",
    InferenceKind.VISION: "local-inference-vision-response/v1",
}
_TEMPLATE_VERSIONS = {
    InferenceKind.TEXT: "local-inference-text-prompt/v1",
    InferenceKind.VISION: "local-inference-vision-prompt/v1",
}
_CHARACTER_ANALYSIS_TEMPLATE_VERSION = "character-analysis-prompt/v2"
_VALIDATOR_ID = "jsonschema-draft2020-12"
MAX_INFERENCE_TEXT_BYTES = 65_536
MAX_REPAIR_RESPONSE_BYTES = 16_384

Draft202012Validator.check_schema(_SCENE_PLANNING_RESPONSE_SCHEMA)
_SCENE_PLANNING_VALIDATOR = Draft202012Validator(_SCENE_PLANNING_RESPONSE_SCHEMA)

_SCENE_PLANNING_SCHEMA_FAILURE_CODES = {
    "required": ScenePlanningSchemaFailureCode.REQUIRED,
    "type": ScenePlanningSchemaFailureCode.TYPE,
    "const": ScenePlanningSchemaFailureCode.CONST,
    "additionalProperties": ScenePlanningSchemaFailureCode.ADDITIONAL_PROPERTIES,
    "minLength": ScenePlanningSchemaFailureCode.MIN_LENGTH,
    "maxLength": ScenePlanningSchemaFailureCode.MAX_LENGTH,
    "minItems": ScenePlanningSchemaFailureCode.MIN_ITEMS,
    "maxItems": ScenePlanningSchemaFailureCode.MAX_ITEMS,
    "minProperties": ScenePlanningSchemaFailureCode.MIN_PROPERTIES,
    "oneOf": ScenePlanningSchemaFailureCode.ONE_OF_MISMATCH,
}
_SCENE_PLANNING_FIELD_PATHS = {
    "activity": (
        ScenePlanningSchemaPathId.PROPOSAL_ACTIVITY,
        ScenePlanningSchemaPathId.REFINEMENT_ACTIVITY,
    ),
    "location": (
        ScenePlanningSchemaPathId.PROPOSAL_LOCATION,
        ScenePlanningSchemaPathId.REFINEMENT_LOCATION,
    ),
    "camera": (
        ScenePlanningSchemaPathId.PROPOSAL_CAMERA,
        ScenePlanningSchemaPathId.REFINEMENT_CAMERA,
    ),
    "lighting": (
        ScenePlanningSchemaPathId.PROPOSAL_LIGHTING,
        ScenePlanningSchemaPathId.REFINEMENT_LIGHTING,
    ),
    "mood": (
        ScenePlanningSchemaPathId.PROPOSAL_MOOD,
        ScenePlanningSchemaPathId.REFINEMENT_MOOD,
    ),
}


def _leaf_schema_errors(error: ValidationError) -> tuple[ValidationError, ...]:
    """Return leaf errors so composite schema messages stay out of telemetry."""
    if not error.context:
        return (error,)
    return tuple(
        leaf
        for nested in error.context
        for leaf in _leaf_schema_errors(nested)
    )


def _scene_planning_schema_path_id(
    error: ValidationError, branch_status: str | None
) -> ScenePlanningSchemaPathId:
    """Map a schema error to a fixed path ID without retaining a raw path."""
    if branch_status is None:
        return ScenePlanningSchemaPathId.UNKNOWN
    tokens = tuple(
        token for token in error.absolute_schema_path if isinstance(token, str)
    )
    if branch_status == "clarification":
        if "question" in tokens:
            return ScenePlanningSchemaPathId.CLARIFICATION_QUESTION
        if "message" in tokens:
            return ScenePlanningSchemaPathId.CLARIFICATION_MESSAGE
        return ScenePlanningSchemaPathId.CLARIFICATION
    if branch_status == "proposals":
        if "fields" in tokens:
            for field_name, paths in _SCENE_PLANNING_FIELD_PATHS.items():
                if field_name in tokens:
                    return paths[0]
            return ScenePlanningSchemaPathId.PROPOSAL_FIELDS
        if "title" in tokens:
            return ScenePlanningSchemaPathId.PROPOSAL_TITLE
        if "summary" in tokens:
            return ScenePlanningSchemaPathId.PROPOSAL_SUMMARY
        if "theme" in tokens:
            return ScenePlanningSchemaPathId.PROPOSAL_THEME
        if "message" in tokens:
            return ScenePlanningSchemaPathId.PROPOSAL_MESSAGE
        if "items" in tokens:
            return ScenePlanningSchemaPathId.PROPOSAL
        return ScenePlanningSchemaPathId.PROPOSALS
    if branch_status == "refinement":
        if "changes" in tokens:
            for field_name, paths in _SCENE_PLANNING_FIELD_PATHS.items():
                if field_name in tokens:
                    return paths[1]
            return ScenePlanningSchemaPathId.REFINEMENT_CHANGES
        if "message" in tokens:
            return ScenePlanningSchemaPathId.REFINEMENT_MESSAGE
        return ScenePlanningSchemaPathId.REFINEMENT
    if branch_status == "refused":
        if "reason" in tokens:
            return ScenePlanningSchemaPathId.REFUSED_REASON
        return ScenePlanningSchemaPathId.REFUSED
    return ScenePlanningSchemaPathId.UNKNOWN


def _scene_planning_schema_diagnostic(
    value: object, error: ValidationError
) -> tuple[ScenePlanningSchemaFailureCode, ScenePlanningSchemaPathId]:
    """Map a planning schema rejection to fixed, safe diagnostic values."""
    branch_index = None
    branch_status = None
    if isinstance(value, dict):
        status = value.get("status")
        branch_index = next(
            (
                index
                for index, branch in enumerate(_SCENE_PLANNING_RESPONSE_SCHEMA["oneOf"])
                if status == branch["properties"]["status"].get("const")
            ),
            None,
        )
        if branch_index is not None:
            branch_status = _SCENE_PLANNING_RESPONSE_SCHEMA["oneOf"][branch_index][
                "properties"
            ]["status"]["const"]

    selected_error = error
    if error.validator == "oneOf" and branch_index is not None:
        branch_errors = tuple(
            leaf
            for leaf in _leaf_schema_errors(error)
            if tuple(leaf.absolute_schema_path)[:2] == ("oneOf", branch_index)
        )
        if branch_errors:
            selected_error = min(
                branch_errors,
                key=lambda item: tuple(map(str, item.absolute_schema_path)),
            )

    code = _SCENE_PLANNING_SCHEMA_FAILURE_CODES.get(
        selected_error.validator, ScenePlanningSchemaFailureCode.UNKNOWN
    )
    return code, _scene_planning_schema_path_id(selected_error, branch_status)

Draft202012Validator.check_schema(_TEXT_RESPONSE_SCHEMA)
Draft202012Validator.check_schema(_VISION_RESPONSE_SCHEMA)
Draft202012Validator.check_schema(_CHARACTER_ANALYSIS_RESPONSE_SCHEMA)
_TEXT_VALIDATOR = Draft202012Validator(_TEXT_RESPONSE_SCHEMA)
_VISION_VALIDATOR = Draft202012Validator(_VISION_RESPONSE_SCHEMA)
_CHARACTER_ANALYSIS_VALIDATOR = Draft202012Validator(
    _CHARACTER_ANALYSIS_RESPONSE_SCHEMA
)

_JSON_WHITESPACE = " \t\r\n"
_PARTIAL_LITERAL_TOKENS = frozenset(
    {"t", "tr", "tru", "f", "fa", "fal", "fals", "n", "nu", "nul"}
)
_PARTIAL_NUMBER = re.compile(
    r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]*)?(?:[eE][+-]?[0-9]*)?"
)


def response_schema(
    kind: InferenceKind, contract_id: str | None = None
) -> dict[str, object]:
    """Return a defensive copy of the fixed schema for one inference kind."""
    normalized = _normalize_kind(kind)
    selected_contract = _normalize_contract_id(normalized, contract_id)
    if selected_contract == CHARACTER_ANALYSIS_CONTRACT_ID:
        schema = _CHARACTER_ANALYSIS_RESPONSE_SCHEMA
    elif selected_contract == SCENE_PLANNING_CONTRACT_ID:
        schema = _SCENE_PLANNING_RESPONSE_SCHEMA
    elif normalized is InferenceKind.TEXT:
        schema = _TEXT_RESPONSE_SCHEMA
    else:
        schema = _VISION_RESPONSE_SCHEMA
    return deepcopy(schema)


def response_contract(
    kind: InferenceKind, contract_id: str | None = None
) -> dict[str, str]:
    """Return stable schema, template, and validator provenance for a request."""
    try:
        validator_version = version("jsonschema")
    except PackageNotFoundError as error:
        raise RuntimeError("jsonschema package version is unavailable") from error
    return _response_contract(kind, contract_id, validator_version)


def matches_stored_default_response_contract(kind: InferenceKind, contract: object) -> bool:
    """Classify an old default calibration using the validator version recorded at enqueue."""
    if not isinstance(contract, dict):
        return False
    stored_version = contract.get("validator_package_version")
    return (
        isinstance(stored_version, str)
        and bool(stored_version.strip())
        and contract == _response_contract(kind, None, stored_version)
    )


def _response_contract(
    kind: InferenceKind, contract_id: str | None, validator_version: str
) -> dict[str, str]:
    normalized = _normalize_kind(kind)
    selected_contract = _normalize_contract_id(normalized, contract_id)
    schema_json = json.dumps(
        response_schema(normalized, selected_contract),
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    contract = {
        "kind": normalized.value,
        "schema_version": (
            "character-analysis-response/v1"
            if selected_contract == CHARACTER_ANALYSIS_CONTRACT_ID
            else "scene-planning-response/v1"
            if selected_contract == SCENE_PLANNING_CONTRACT_ID
            else _SCHEMA_VERSIONS[normalized]
        ),
        "schema_sha256": hashlib.sha256(schema_json.encode("utf-8")).hexdigest(),
        "template_version": (
            _CHARACTER_ANALYSIS_TEMPLATE_VERSION
            if selected_contract == CHARACTER_ANALYSIS_CONTRACT_ID
            else "scene-planning-prompt/v1"
            if selected_contract == SCENE_PLANNING_CONTRACT_ID
            else _TEMPLATE_VERSIONS[normalized]
        ),
        "validator_id": _VALIDATOR_ID,
        "validator_package_version": validator_version,
    }
    if selected_contract is not None:
        contract["contract_id"] = selected_contract
    return contract


def response_contract_identity_sha256(
    kind: InferenceKind, contract_id: str | None = None
) -> str | None:
    """Hash every versioned schema, prompt, and validator contract identity."""
    contract = response_contract(kind, contract_id)
    if contract_id is None:
        return None
    contract_json = json.dumps(
        contract,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    return hashlib.sha256(contract_json.encode("utf-8")).hexdigest()


def render_prompt(
    kind: InferenceKind,
    prompt: str,
    *,
    repair_category: ResponseCategory | None = None,
    prior_response: str | None = None,
    coordinate_convention: str | None = None,
    processed_image_dimensions: tuple[int, int] | None = None,
    contract_id: str | None = None,
) -> str:
    """Build the versioned user message for one fixed response contract."""
    normalized = _normalize_kind(kind)
    selected_contract = _normalize_contract_id(normalized, contract_id)
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("inference prompt must contain non-whitespace text")
    if len(prompt.encode("utf-8")) > MAX_INFERENCE_TEXT_BYTES:
        raise ValueError(
            f"inference prompt exceeds {MAX_INFERENCE_TEXT_BYTES} UTF-8 bytes"
        )
    if (repair_category is None) != (prior_response is None):
        raise ValueError("repair category and prior response must be supplied together")
    if coordinate_convention is None:
        if processed_image_dimensions is not None:
            raise ValueError("processed image dimensions require a coordinate convention")
    elif coordinate_convention != "processed-image-pixels":
        raise ValueError("coordinate convention is unsupported")
    elif normalized is not InferenceKind.VISION:
        raise ValueError("processed image coordinates require a vision request")
    if coordinate_convention is not None:
        if (
            not isinstance(processed_image_dimensions, tuple)
            or len(processed_image_dimensions) != 2
            or any(
                isinstance(value, bool)
                or not isinstance(value, int)
                or value <= 0
                for value in processed_image_dimensions
            )
        ):
            raise ValueError("processed image dimensions must be positive integers")

    if selected_contract == SCENE_PLANNING_CONTRACT_ID:
        try:
            planning_input = json.loads(prompt)
        except json.JSONDecodeError:
            planning_input = None
        mode = (
            planning_input.get("mode")
            if isinstance(planning_input, dict)
            else None
        )
        mode_instructions = (
            "Assisted mode: make focused changes requested by the creator, preserve every unrelated field, and ask a concise clarification only when needed."
            if mode == "assisted"
            else "Director mode: develop a coherent theme and scenario from the broad brief, and ask a useful clarification when it would improve the proposal."
        )
        task = (
            "Plan scenes from the supplied character context and creator conversation. "
            "Return a clarification when the creator must answer a question, complete "
            "structured proposals when ready, or a targeted refinement when an active "
            "proposal is being changed. Proposals contain the five structured scene "
            "fields activity, location, camera, lighting, and mood. For a refinement, "
            "include only fields to modify. Omit fields that should remain unchanged "
            "and use null to clear a field. Keep theme as display metadata; express any "
            "theme detail that should affect an image in the five scene fields. "
            + mode_instructions
        )
    elif selected_contract == CHARACTER_ANALYSIS_CONTRACT_ID:
        task = (
            "Inspect only the attached reference image for concrete visible character "
            "attributes a creator can review and correct. Examine hair or fur, "
            "clothing, accessories, colors, and distinctive visible features. For "
            "each supported attribute, return a short key, a concise suggested "
            "value, visible evidence supporting that value, and an uncertainty "
            "note. Use \"none\" for the uncertainty note when the evidence is clear; "
            "otherwise describe what is uncertain. Include only attributes grounded "
            "in the image. If the image supports no useful character attribute, "
            "return an empty traits array. Do not infer character identity, "
            "personality, history, or unseen details. Do not include confidence "
            "scores or reference identifiers."
        )
    elif normalized is InferenceKind.TEXT:
        task = (
            "Answer only from the supplied text. Every evidence span must be an "
            "exact substring of that text."
        )
    elif coordinate_convention == "processed-image-pixels":
        width, height = processed_image_dimensions
        task = (
            "Answer about the image attached separately. Give each bounding box "
            "as [x_min, y_min, x_max, y_max] in processed-image pixel coordinates "
            f"on the full {width} by {height} pixel canvas, including any padding. "
            "Keep the required field name normalized_box; the application converts "
            "these pixel values to normalized coordinates."
        )
    else:
        task = (
            "Answer about the image attached separately. Use normalized image "
            "coordinates in the range [0, 1] for every bounding box."
        )
    pieces = [
        "Return exactly one JSON object matching the application-provided JSON "
        "Schema. Do not add markdown, a preamble, or text after the object.",
        task,
        f"Input text as a JSON string: {json.dumps(prompt, ensure_ascii=False)}",
    ]
    if repair_category is not None:
        if not isinstance(repair_category, ResponseCategory) or not is_repair_eligible(
            repair_category
        ):
            raise ValueError("repair category is not eligible for correction")
        if not isinstance(prior_response, str):
            raise ValueError("prior response must be text")
        encoded_response = prior_response.encode("utf-8")
        if len(encoded_response) > MAX_REPAIR_RESPONSE_BYTES:
            encoded_response = encoded_response[:MAX_REPAIR_RESPONSE_BYTES]
            prior_response = encoded_response.decode("utf-8", errors="ignore")
        pieces.extend(
            [
                "Correct the previous response to satisfy the same application "
                "schema and task. This is the single bounded correction attempt.",
                f"Validation category: {repair_category.value}",
                "Previous response as a JSON string: "
                + json.dumps(prior_response, ensure_ascii=False),
            ]
        )
    return "\n\n".join(pieces)


def _normalize_kind(kind: InferenceKind) -> InferenceKind:
    """Parse only the two supported inference kinds."""
    if isinstance(kind, InferenceKind):
        return kind
    try:
        return InferenceKind(kind)
    except (TypeError, ValueError) as error:
        raise ValueError(f"unsupported inference kind: {kind!r}") from error


def is_repair_eligible(category: ResponseCategory) -> bool:
    """Return whether another generation attempt may repair this category."""
    if not isinstance(category, ResponseCategory):
        raise TypeError("category must be a ResponseCategory")
    return category in _REPAIRABLE_CATEGORIES


def validate_text_response(raw_json: str, original_text: str) -> ResponseResult:
    """Validate a text response and verify each evidence span against its input."""
    if not isinstance(raw_json, str):
        raise TypeError("raw_json must be a string")
    if not isinstance(original_text, str):
        raise TypeError("original_text must be a string")

    try:
        value = json.loads(raw_json)
    except json.JSONDecodeError as error:
        category = (
            ResponseCategory.INCOMPLETE_JSON_AT_EOF
            if _is_incomplete_json_at_eof(raw_json, error)
            else ResponseCategory.MALFORMED_JSON_UNKNOWN_TERMINATION
        )
        return ResponseResult(category, detail=error.msg)

    schema_error = next(_TEXT_VALIDATOR.iter_errors(value), None)
    if schema_error is not None:
        return ResponseResult(
            ResponseCategory.SCHEMA_REJECTION,
            value=value,
            detail=schema_error.message,
        )

    semantic_error = _text_semantic_error(value, original_text)
    if semantic_error is not None:
        return ResponseResult(
            ResponseCategory.SEMANTIC_REJECTION,
            value=value,
            detail=semantic_error,
        )

    category = (
        ResponseCategory.REFUSAL
        if value["status"] == "refused"
        else ResponseCategory.VALID_OUTPUT
    )
    return ResponseResult(category, value=value)


def validate_scene_planning_response(raw_json: str) -> ResponseResult:
    """Validate a structured planning response and require UTF-8-encodable text."""
    if not isinstance(raw_json, str):
        raise TypeError("raw_json must be a string")
    try:
        value = json.loads(raw_json)
    except json.JSONDecodeError as error:
        category = (
            ResponseCategory.INCOMPLETE_JSON_AT_EOF
            if _is_incomplete_json_at_eof(raw_json, error)
            else ResponseCategory.MALFORMED_JSON_UNKNOWN_TERMINATION
        )
        return ResponseResult(category, detail=error.msg)

    schema_error = next(_SCENE_PLANNING_VALIDATOR.iter_errors(value), None)
    if schema_error is not None:
        failure_code, path_id = _scene_planning_schema_diagnostic(
            value, schema_error
        )
        return ResponseResult(
            ResponseCategory.SCHEMA_REJECTION,
            value=value,
            detail=schema_error.message,
            schema_failure_code=failure_code,
            schema_path_id=path_id,
        )
    try:
        json.dumps(value, ensure_ascii=False).encode("utf-8", errors="strict")
    except UnicodeEncodeError:
        return ResponseResult(
            ResponseCategory.SEMANTIC_REJECTION,
            detail="response contains text that cannot be encoded as UTF-8",
        )
    semantic_error = _scene_planning_semantic_error(value)
    if semantic_error is not None:
        return ResponseResult(
            ResponseCategory.SEMANTIC_REJECTION,
            value=value,
            detail=semantic_error,
        )
    category = (
        ResponseCategory.REFUSAL
        if value["status"] == "refused"
        else ResponseCategory.VALID_OUTPUT
    )
    return ResponseResult(category, value=value)


def validate_vision_response(
    raw_json: str, contract_id: str | None = None
) -> ResponseResult:
    """Validate a vision response and its normalized bounding boxes."""
    if not isinstance(raw_json, str):
        raise TypeError("raw_json must be a string")
    selected_contract = _normalize_contract_id(InferenceKind.VISION, contract_id)

    try:
        value = json.loads(raw_json)
    except json.JSONDecodeError as error:
        category = (
            ResponseCategory.INCOMPLETE_JSON_AT_EOF
            if _is_incomplete_json_at_eof(raw_json, error)
            else ResponseCategory.MALFORMED_JSON_UNKNOWN_TERMINATION
        )
        return ResponseResult(category, detail=error.msg)

    validator = (
        _CHARACTER_ANALYSIS_VALIDATOR
        if selected_contract == CHARACTER_ANALYSIS_CONTRACT_ID
        else _VISION_VALIDATOR
    )
    schema_error = next(validator.iter_errors(value), None)
    if schema_error is not None:
        return ResponseResult(
            ResponseCategory.SCHEMA_REJECTION,
            value=value,
            detail=schema_error.message,
        )

    semantic_error = (
        _character_analysis_semantic_error(value)
        if selected_contract == CHARACTER_ANALYSIS_CONTRACT_ID
        else _vision_semantic_error(value)
    )
    if semantic_error is not None:
        return ResponseResult(
            ResponseCategory.SEMANTIC_REJECTION,
            value=value,
            detail=semantic_error,
        )

    category = (
        ResponseCategory.REFUSAL
        if value["status"] == "refused"
        else ResponseCategory.VALID_OUTPUT
    )
    return ResponseResult(category, value=value)


def _normalize_contract_id(
    kind: InferenceKind, contract_id: str | None
) -> str | None:
    """Accept each named contract only for its supported inference kind."""
    if contract_id is None:
        return None
    if kind is InferenceKind.VISION and contract_id == CHARACTER_ANALYSIS_CONTRACT_ID:
        return contract_id
    if kind is InferenceKind.TEXT and contract_id == SCENE_PLANNING_CONTRACT_ID:
        return contract_id
    raise ValueError("response contract is unsupported for this inference kind")


def _scene_planning_semantic_error(value: object) -> str | None:
    """Return a fixed error when a planning response lacks semantic content.

    A complete proposal must describe at least one scene field. Other fields
    may be null.
    """
    if not isinstance(value, dict):
        return "response must be an object"
    status = value.get("status")
    if status == "refused":
        reason = value.get("reason")
        return (
            None
            if isinstance(reason, str) and reason.strip() and "\x00" not in reason
            else "refusal reason must contain non-whitespace text without NUL"
        )
    message = value.get("message")
    if not isinstance(message, str) or not message.strip() or "\x00" in message:
        return "message must contain non-whitespace text"
    if status == "clarification":
        question = value.get("question")
        return (
            None
            if isinstance(question, str) and question.strip() and "\x00" not in question
            else "clarification question is empty"
        )
    if status == "proposals":
        proposals = value.get("proposals")
        if not isinstance(proposals, list) or not proposals:
            return "at least one scene proposal is required"
        for proposal in proposals:
            if not isinstance(proposal, dict):
                return "scene proposal must be an object"
            for name in ("title", "summary"):
                item = proposal.get(name)
                if not isinstance(item, str) or not item.strip() or "\x00" in item:
                    return f"proposal {name} must contain non-whitespace text without NUL"
            theme = proposal.get("theme")
            if theme is not None and (
                not isinstance(theme, str) or not theme.strip() or "\x00" in theme
            ):
                return "proposal theme must be nonempty text or null"
            fields = proposal.get("fields")
            if not isinstance(fields, dict):
                return "proposal fields must be an object"
            for name in ("activity", "location", "camera", "lighting", "mood"):
                item = fields.get(name)
                if item is not None and (
                    not isinstance(item, str) or not item.strip() or "\x00" in item
                ):
                    return f"proposal field {name} must be nonempty text or null"
            if all(
                fields[name] is None
                for name in ("activity", "location", "camera", "lighting", "mood")
            ):
                return "proposal must contain at least one scene field"
        return None
    if status == "refinement":
        changes = value.get("changes")
        if not isinstance(changes, dict) or not changes:
            return "refinement must change at least one scene field"
        for name, item in changes.items():
            if item is not None and (
                not isinstance(item, str) or not item.strip() or "\x00" in item
            ):
                return f"refinement field {name} must be nonempty text or null"
        return None
    return "response status is unsupported"


def _character_analysis_semantic_error(value: object) -> str | None:
    if not isinstance(value, dict):
        return "response must be an object"
    if value.get("status") == "refused":
        reason = value.get("reason")
        return None if isinstance(reason, str) and reason.strip() else "refusal reason is empty"
    traits = value.get("traits")
    if not isinstance(traits, list):
        return "traits must be an array"
    for trait in traits:
        if not isinstance(trait, dict):
            return "trait must be an object"
        for name in ("key", "value", "observation", "uncertainty_note"):
            item = trait.get(name)
            if not isinstance(item, str) or not item.strip():
                return f"trait {name} must contain non-whitespace text"
    return None


def _is_incomplete_json_at_eof(
    raw_json: str, error: json.JSONDecodeError
) -> bool:
    """Recognize JSON prefixes that stop while the decoder expects more input."""
    end = len(raw_json.rstrip(_JSON_WHITESPACE))
    if error.msg.startswith("Unterminated string") or error.pos >= end:
        return True

    if error.msg == "Invalid \\uXXXX escape":
        return _has_partial_unicode_escape(raw_json, end, error.pos)

    if error.msg == "Expecting value":
        suffix = raw_json[error.pos:end]
        if suffix in _PARTIAL_LITERAL_TOKENS or suffix == "-":
            return True

    if error.msg in {"Expecting value", "Expecting ',' delimiter", "Extra data"}:
        return _has_partial_number_at_error(raw_json, end, error.pos)
    return False


def _has_partial_unicode_escape(raw_json: str, end: int, position: int) -> bool:
    """Check whether an invalid Unicode escape ends at a valid escape prefix."""
    if position == 0 or raw_json[position - 1 : position + 1] != "\\u":
        return False
    digits = raw_json[position + 1 : end]
    return len(digits) < 4 and all(
        character in "0123456789abcdefABCDEF" for character in digits
    )


def _has_partial_number_at_error(raw_json: str, end: int, position: int) -> bool:
    """Check whether a number token stops at its decimal or exponent marker."""
    start = position
    while start > 0 and raw_json[start - 1] in "0123456789+-.eE":
        start -= 1
    token = raw_json[start:end]
    if token == "-":
        return True
    if start > 0 and raw_json[start - 1] not in _JSON_WHITESPACE + ":[,":
        return False
    return bool(
        _PARTIAL_NUMBER.fullmatch(token)
        and token.endswith((".", "e", "E", "e+", "e-", "E+", "E-"))
    )


def _text_semantic_error(value: dict[str, object], original_text: str) -> str | None:
    """Return the first text-contract rule that the schema cannot express."""
    if value["status"] == "refused":
        if not value["reason"].strip():
            return "refusal reason must contain non-whitespace text"
        return None

    if not value["answer"].strip():
        return "answer must contain non-whitespace text"
    for span in value["evidence_spans"]:
        if not span.strip():
            return "evidence spans must contain non-whitespace text"
        if span not in original_text:
            return "every evidence span must occur verbatim in the original text"
    return None


def _vision_semantic_error(value: dict[str, object]) -> str | None:
    """Return the first box rule that the schema cannot express."""
    if value["status"] == "refused":
        if not value["reason"].strip():
            return "refusal reason must contain non-whitespace text"
        return None

    for observation in value["observations"]:
        if not observation["label"].strip():
            return "observation labels must contain non-whitespace text"
        x0, y0, x1, y1 = observation["normalized_box"]
        if any(not _is_finite_number(coordinate) for coordinate in (x0, y0, x1, y1)):
            return "normalized box coordinates must be finite"
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            return "normalized boxes must have increasing coordinates within [0, 1]"
    return None


def _is_finite_number(value: int | float) -> bool:
    """Check finiteness without converting arbitrary-size JSON integers to float."""
    return isinstance(value, int) or math.isfinite(value)
