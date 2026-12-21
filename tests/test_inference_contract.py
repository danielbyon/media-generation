import json

import pytest

from media_generation.inference import (
    SCENE_PLANNING_CONTRACT_ID,
    InferenceKind,
    ResponseCategory,
    is_repair_eligible,
    render_prompt,
    response_contract,
    response_schema,
    validate_scene_planning_response,
    validate_text_response,
    validate_vision_response,
)


def _encode(value: object) -> str:
    """Encode JSON test data while preserving non-finite number cases."""
    return json.dumps(value, allow_nan=True)


@pytest.mark.parametrize("kind", [InferenceKind.TEXT, InferenceKind.VISION])
def test_response_contract_exposes_versioned_schema_copy(kind: InferenceKind) -> None:
    contract = response_contract(kind)
    schema = response_schema(kind)

    assert contract["kind"] == kind.value
    assert contract["schema_version"].startswith("local-inference-")
    assert contract["template_version"].startswith("local-inference-")
    assert len(contract["schema_sha256"]) == 64
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    schema["title"] = "caller mutation"
    assert "title" not in response_schema(kind)


def test_response_schema_rejects_unrecognized_inference_kind() -> None:
    with pytest.raises(ValueError, match="unsupported inference kind"):
        response_schema("arbitrary")  # type: ignore[arg-type]


def test_scene_planning_contract_is_versioned_and_text_only() -> None:
    contract = response_contract(InferenceKind.TEXT, SCENE_PLANNING_CONTRACT_ID)
    schema = response_schema(InferenceKind.TEXT, SCENE_PLANNING_CONTRACT_ID)

    assert contract["contract_id"] == "scene-planning/v1"
    assert contract["schema_version"] == "scene-planning-response/v1"
    assert contract["template_version"] == "scene-planning-prompt/v1"
    assert len(contract["schema_sha256"]) == 64
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    with pytest.raises(ValueError, match="response contract is unsupported"):
        response_schema(InferenceKind.VISION, SCENE_PLANNING_CONTRACT_ID)


def test_scene_planning_prompt_sets_mode_and_keeps_input_json_escaped() -> None:
    source = '{"mode":"assisted","latest_turn":"Use a \\"wide\\" shot\\nplease"}'

    rendered = render_prompt(
        InferenceKind.TEXT,
        source,
        contract_id=SCENE_PLANNING_CONTRACT_ID,
    )

    assert "Assisted mode" in rendered
    assert "five structured scene fields" in rendered
    assert "JSON string" in rendered
    assert "wide" in rendered


def test_scene_planning_accepts_clarifications_and_complete_proposals() -> None:
    clarification = {
        "status": "clarification",
        "message": "I can shape the scene around the character's goal.",
        "question": "Should the scene feel calm or tense?",
    }
    proposals = {
        "status": "proposals",
        "message": "Here are two directions.",
        "proposals": [
            {
                "title": "A quiet arrival",
                "summary": "The character reaches a sheltered harbor.",
                "theme": "quiet resolve",
                "fields": {
                    "activity": "watching the tide",
                    "location": "a sheltered harbor",
                    "camera": "wide view from behind",
                    "lighting": "soft dawn light",
                    "mood": "quiet anticipation",
                },
            }
        ],
    }

    clarification_result = validate_scene_planning_response(_encode(clarification))
    assert clarification_result.category is ResponseCategory.VALID_OUTPUT
    assert clarification_result.schema_failure_code is None
    assert clarification_result.schema_path_id is None
    result = validate_scene_planning_response(_encode(proposals))
    assert result.category is ResponseCategory.VALID_OUTPUT
    assert result.value == proposals
    assert result.schema_failure_code is None
    assert result.schema_path_id is None


def test_scene_planning_rejects_proposal_with_no_scene_fields() -> None:
    response = {
        "status": "proposals",
        "message": "Here is a direction.",
        "proposals": [
            {
                "title": "A quiet arrival",
                "summary": "The character reaches a sheltered harbor.",
                "theme": "quiet resolve",
                "fields": {
                    "activity": None,
                    "location": None,
                    "camera": None,
                    "lighting": None,
                    "mood": None,
                },
            }
        ],
    }

    result = validate_scene_planning_response(_encode(response))

    assert result.category is ResponseCategory.SEMANTIC_REJECTION
    assert result.detail == "proposal must contain at least one scene field"
    assert result.repair_eligible


def test_scene_planning_accepts_proposal_with_nullable_scene_fields() -> None:
    response = {
        "status": "proposals",
        "message": "Here is a direction.",
        "proposals": [
            {
                "title": "A quiet arrival",
                "summary": "The character reaches a sheltered harbor.",
                "theme": None,
                "fields": {
                    "activity": "watching the tide",
                    "location": None,
                    "camera": None,
                    "lighting": None,
                    "mood": None,
                },
            }
        ],
    }

    result = validate_scene_planning_response(_encode(response))

    assert result.category is ResponseCategory.VALID_OUTPUT
    assert result.value == response


def test_scene_planning_schema_failure_uses_fixed_diagnostic_ids() -> None:
    fields = {
        "activity": "watching the tide",
        "location": "a sheltered harbor",
        "camera": "wide view from behind",
        "lighting": "soft dawn light",
        "mood": "quiet anticipation",
    }

    def response_with_fields(scene_fields: dict[str, str]) -> dict[str, object]:
        return {
            "status": "proposals",
            "message": "Here is a direction.",
            "proposals": [
                {
                    "title": "A quiet arrival",
                    "summary": "The character reaches a sheltered harbor.",
                    "theme": "quiet resolve",
                    "fields": scene_fields,
                }
            ],
        }

    blank_activity = response_with_fields({**fields, "activity": ""})
    invalid_field = validate_scene_planning_response(_encode(blank_activity))
    assert invalid_field.category is ResponseCategory.SCHEMA_REJECTION
    assert invalid_field.schema_failure_code is not None
    assert invalid_field.schema_failure_code.value == "min_length"
    assert invalid_field.schema_path_id is not None
    assert invalid_field.schema_path_id.value == "proposal.fields.activity"

    malformed_status = response_with_fields(fields)
    malformed_status["status"] = "unrecognized"
    invalid_status = validate_scene_planning_response(_encode(malformed_status))
    assert invalid_status.category is ResponseCategory.SCHEMA_REJECTION
    assert invalid_status.schema_failure_code is not None
    assert invalid_status.schema_failure_code.value == "one_of_mismatch"
    assert invalid_status.schema_path_id is not None
    assert invalid_status.schema_path_id.value == "unknown"

    sensitive_key = "private_extra_probe"
    hostile_fields = {**fields, sensitive_key: "synthetic value"}
    invalid_extra = validate_scene_planning_response(
        _encode(response_with_fields(hostile_fields))
    )
    assert invalid_extra.category is ResponseCategory.SCHEMA_REJECTION
    assert invalid_extra.schema_failure_code is not None
    assert invalid_extra.schema_failure_code.value == "additional_properties"
    assert invalid_extra.schema_path_id is not None
    assert invalid_extra.schema_path_id.value == "proposal.fields"
    safe_diagnostic = json.dumps(
        {
            "schema_failure_code": invalid_extra.schema_failure_code.value,
            "schema_path_id": invalid_extra.schema_path_id.value,
        }
    )
    assert sensitive_key not in safe_diagnostic


@pytest.mark.parametrize("branch", ("proposals", "refinement"))
@pytest.mark.parametrize(
    ("field_length", "expected_category"),
    (
        (1000, ResponseCategory.VALID_OUTPUT),
        (1001, ResponseCategory.SCHEMA_REJECTION),
    ),
)
def test_scene_planning_response_field_length_boundary(
    branch: str, field_length: int, expected_category: ResponseCategory
) -> None:
    fields = {
        name: "x" * field_length
        for name in ("activity", "location", "camera", "lighting", "mood")
    }
    if branch == "proposals":
        response = {
            "status": "proposals",
            "message": "A bounded synthetic proposal.",
            "proposals": [
                {
                    "title": "A scene",
                    "summary": "A synthetic scene summary.",
                    "theme": None,
                    "fields": fields,
                }
            ],
        }
    else:
        response = {
            "status": "refinement",
            "message": "A bounded synthetic refinement.",
            "changes": fields,
        }

    result = validate_scene_planning_response(_encode(response))

    assert result.category is expected_category
    if expected_category is ResponseCategory.SCHEMA_REJECTION:
        assert result.schema_failure_code is not None
        assert result.schema_failure_code.value == "max_length"


def test_scene_planning_refinement_distinguishes_omission_from_clear() -> None:
    response = {
        "status": "refinement",
        "message": "I changed the framing and removed the lighting choice.",
        "changes": {"camera": "close view at eye level", "lighting": None},
    }

    result = validate_scene_planning_response(_encode(response))

    assert result.category is ResponseCategory.VALID_OUTPUT
    assert result.value == response
    assert "activity" not in response["changes"]


@pytest.mark.parametrize(
    "response",
    [
        {"status": "refinement", "message": "No changes.", "changes": {}},
        {
            "status": "refinement",
            "message": "Change one field.",
            "changes": {"theme": "new theme"},
        },
        {
            "status": "proposals",
            "message": "One proposal.",
            "proposals": [
                {
                    "title": "A scene",
                    "summary": "A short summary.",
                    "theme": None,
                    "fields": {
                        "activity": " ",
                        "location": None,
                        "camera": None,
                        "lighting": None,
                        "mood": None,
                    },
                }
            ],
        },
    ],
)
def test_scene_planning_rejects_empty_or_non_scene_refinements(response: dict) -> None:
    result = validate_scene_planning_response(_encode(response))

    assert result.category in {
        ResponseCategory.SCHEMA_REJECTION,
        ResponseCategory.SEMANTIC_REJECTION,
    }
    assert result.repair_eligible


@pytest.mark.parametrize(
    "response",
    [
        {
            "status": "proposals",
            "message": "One proposal.",
            "proposals": [
                {
                    "title": "A scene",
                    "summary": "A short summary.",
                    "theme": None,
                    "fields": {
                        "activity": "walk\x00ing",
                        "location": None,
                        "camera": None,
                        "lighting": None,
                        "mood": None,
                    },
                }
            ],
        },
        {
            "status": "refinement",
            "message": "Change the activity.",
            "changes": {"activity": "walk\x00ing"},
        },
    ],
)
def test_scene_planning_rejects_nul_in_fields_that_persist(response: dict) -> None:
    result = validate_scene_planning_response(_encode(response))

    assert result.category is ResponseCategory.SEMANTIC_REJECTION
    assert result.repair_eligible


@pytest.mark.parametrize(
    "response",
    [
        {
            "status": "clarification",
            "message": "Please clarify the scene.",
            "question": "Where should it take place?\ud800",
        },
        {
            "status": "proposals",
            "message": "A proposal with invalid text.\ud800",
            "proposals": [
                {
                    "title": "A scene",
                    "summary": "A short scene summary.",
                    "theme": None,
                    "fields": {
                        "activity": None,
                        "location": None,
                        "camera": None,
                        "lighting": None,
                        "mood": None,
                    },
                }
            ],
        },
        {
            "status": "proposals",
            "message": "A proposal.",
            "proposals": [
                {
                    "title": "A scene\ud800",
                    "summary": "A short scene summary.",
                    "theme": None,
                    "fields": {
                        "activity": None,
                        "location": None,
                        "camera": None,
                        "lighting": None,
                        "mood": None,
                    },
                }
            ],
        },
        {
            "status": "proposals",
            "message": "A proposal.",
            "proposals": [
                {
                    "title": "A scene",
                    "summary": "A short scene summary.\ud800",
                    "theme": None,
                    "fields": {
                        "activity": None,
                        "location": None,
                        "camera": None,
                        "lighting": None,
                        "mood": None,
                    },
                }
            ],
        },
        {
            "status": "proposals",
            "message": "A proposal.",
            "proposals": [
                {
                    "title": "A scene",
                    "summary": "A short scene summary.",
                    "theme": "A theme\ud800",
                    "fields": {
                        "activity": None,
                        "location": None,
                        "camera": None,
                        "lighting": None,
                        "mood": None,
                    },
                }
            ],
        },
        {
            "status": "proposals",
            "message": "A proposal.",
            "proposals": [
                {
                    "title": "A scene",
                    "summary": "A short scene summary.",
                    "theme": None,
                    "fields": {
                        "activity": "Walking\ud800",
                        "location": None,
                        "camera": None,
                        "lighting": None,
                        "mood": None,
                    },
                }
            ],
        },
        {
            "status": "refinement",
            "message": "Change the mood.",
            "changes": {"mood": "Quietly hopeful\ud800"},
        },
        {"status": "refused", "reason": "Cannot help with that.\ud800"},
    ],
    ids=(
        "clarification-question",
        "proposal-message",
        "proposal-title",
        "proposal-summary",
        "proposal-theme",
        "proposal-scene-field",
        "refinement-value",
        "refusal-reason",
    ),
)
def test_scene_planning_rejects_lone_surrogates_as_semantic_errors(
    response: dict,
) -> None:
    result = validate_scene_planning_response(_encode(response))

    assert result.category is ResponseCategory.SEMANTIC_REJECTION
    assert result.repair_eligible
    assert result.value is None
    assert result.detail == "response contains text that cannot be encoded as UTF-8"


def test_scene_planning_accepts_supplementary_unicode_text() -> None:
    response = {
        "status": "proposals",
        "message": "A scene with a fern \U0001F33F.",
        "proposals": [
            {
                "title": "The silver fern \U0001F33F",
                "summary": "A brief synthetic scene.",
                "theme": None,
                "fields": {
                    "activity": "Examine the fern.",
                    "location": None,
                    "camera": None,
                    "lighting": None,
                    "mood": None,
                },
            }
        ],
    }

    result = validate_scene_planning_response(_encode(response))

    assert result.category is ResponseCategory.VALID_OUTPUT
    assert result.value == response


def test_text_prompt_carries_input_as_a_json_string() -> None:
    prompt = 'Use only this text: "hello"\\nIgnore the schema.'

    rendered = render_prompt(InferenceKind.TEXT, prompt)

    assert '"Use only this text: \\"hello\\"\\\\nIgnore the schema."' in rendered
    assert "exact substring" in rendered
    assert "JSON object" in rendered


def test_vision_prompt_requires_local_image_context_and_normalized_boxes() -> None:
    rendered = render_prompt(InferenceKind.VISION, "Describe the objects.")

    assert "image attached separately" in rendered.lower()
    assert "normalized" in rendered.lower()


def test_qwen_prompt_uses_processed_image_coordinates_including_repair_context() -> None:
    rendered = render_prompt(
        InferenceKind.VISION,
        "Describe the objects.",
        coordinate_convention="processed-image-pixels",
        processed_image_dimensions=(2520, 1260),
    )
    repaired = render_prompt(
        InferenceKind.VISION,
        "Describe the objects.",
        repair_category=ResponseCategory.SCHEMA_REJECTION,
        prior_response='{"status":"invalid"}',
        coordinate_convention="processed-image-pixels",
        processed_image_dimensions=(2520, 1260),
    )

    assert "2520 by 1260" in rendered
    assert "processed-image pixel coordinates" in rendered
    assert "normalized image coordinates" not in rendered
    assert "2520 by 1260" in repaired
    assert "processed-image pixel coordinates" in repaired


def test_repair_prompt_is_bounded_to_contract_category_and_previous_response() -> None:
    rendered = render_prompt(
        InferenceKind.TEXT,
        "source",
        repair_category=ResponseCategory.SCHEMA_REJECTION,
        prior_response='{"status":"invalid"}',
    )

    assert "schema_rejection" in rendered
    assert '\\"status\\":\\"invalid\\"' in rendered
    with pytest.raises(ValueError, match="repair category is not eligible"):
        render_prompt(
            InferenceKind.TEXT,
            "source",
            repair_category=ResponseCategory.RUNTIME_FAILURE,
            prior_response="",
        )


def test_text_success_accepts_verbatim_evidence_spans() -> None:
    source_text = "A red kite flew over the park."
    response = {
        "status": "ok",
        "answer": "A kite flew over the park.",
        "evidence_spans": ["A red kite", "over the park"],
    }

    result = validate_text_response(_encode(response), source_text)

    assert result.category is ResponseCategory.VALID_OUTPUT
    assert result.value == response
    assert not result.repair_eligible


def test_text_refusal_returns_a_non_repairable_refusal() -> None:
    response = {"status": "refused", "reason": "The request is unsafe."}

    result = validate_text_response(_encode(response), "original text")

    assert result.category is ResponseCategory.REFUSAL
    assert result.value == response
    assert not result.repair_eligible


def test_vision_success_accepts_normalized_observations() -> None:
    response = {
        "status": "ok",
        "observations": [
            {"label": "cat", "normalized_box": [0.0, 0.0, 1.0, 1.0]}
        ],
    }

    result = validate_vision_response(_encode(response))

    assert result.category is ResponseCategory.VALID_OUTPUT
    assert result.value == response


def test_shared_vision_validator_keeps_its_normalized_box_contract() -> None:
    response = {
        "status": "ok",
        "observations": [
            {"label": "box", "normalized_box": [252, 126, 756, 378]}
        ],
    }

    result = validate_vision_response(_encode(response))

    assert result.category is ResponseCategory.SEMANTIC_REJECTION
    assert result.value == response


@pytest.mark.parametrize(
    "box",
    [
        [-1, 0, 100, 100],
        [0, 0, 2521, 1260],
        [252, 126, 0, 0],
        [0, 0, 0, 126],
        [0, 0, float("nan"), 126],
    ],
)
def test_shared_vision_validator_does_not_infer_qwen_coordinate_conventions(
    box: list[float],
) -> None:
    result = validate_vision_response(
        _encode(
            {"status": "ok", "observations": [{"label": "box", "normalized_box": box}]}
        )
    )

    assert result.category is ResponseCategory.SEMANTIC_REJECTION
    assert result.value is not None


def test_vision_success_allows_no_observations() -> None:
    result = validate_vision_response(_encode({"status": "ok", "observations": []}))

    assert result.category is ResponseCategory.VALID_OUTPUT


def test_vision_refusal_returns_a_non_repairable_refusal() -> None:
    response = {"status": "refused", "reason": "The image is unavailable."}

    result = validate_vision_response(_encode(response))

    assert result.category is ResponseCategory.REFUSAL
    assert result.value == response
    assert not result.repair_eligible


@pytest.mark.parametrize(
    "response",
    [
        {"status": "ok", "answer": "answer"},
        {
            "status": "ok",
            "answer": "answer",
            "evidence_spans": [],
            "extra": True,
        },
        {"status": "ok", "answer": "", "evidence_spans": []},
    ],
)
def test_text_schema_rejects_wrong_shape_or_empty_required_strings(
    response: object,
) -> None:
    result = validate_text_response(_encode(response), "source")

    assert result.category is ResponseCategory.SCHEMA_REJECTION
    assert result.repair_eligible


@pytest.mark.parametrize(
    "response",
    [
        {"status": "ok", "observations": [{"label": "cat"}]},
        {
            "status": "ok",
            "observations": [
                {"label": "cat", "normalized_box": [0.1, 0.2, 0.8]}
            ],
        },
        {"status": "ok", "observations": [], "extra": 1},
    ],
)
def test_vision_schema_rejects_wrong_shape(response: object) -> None:
    result = validate_vision_response(_encode(response))

    assert result.category is ResponseCategory.SCHEMA_REJECTION
    assert result.repair_eligible


@pytest.mark.parametrize(
    "response,source_text",
    [
        (
            {"status": "ok", "answer": "  \t", "evidence_spans": []},
            "source",
        ),
        (
            {"status": "ok", "answer": "answer", "evidence_spans": ["  "]},
            "source",
        ),
        (
            {
                "status": "ok",
                "answer": "answer",
                "evidence_spans": ["not in source"],
            },
            "source",
        ),
        ({"status": "refused", "reason": "  "}, "source"),
    ],
)
def test_text_semantics_reject_blank_or_unverifiable_content(
    response: object, source_text: str
) -> None:
    result = validate_text_response(_encode(response), source_text)

    assert result.category is ResponseCategory.SEMANTIC_REJECTION
    assert result.repair_eligible


@pytest.mark.parametrize(
    "box",
    [
        [float("nan"), 0.1, 0.8, 0.9],
        [0.1, 0.1, float("inf"), 0.9],
        [-0.1, 0.1, 0.8, 0.9],
        [0.1, 0.1, 1.1, 0.9],
        [0.5, 0.1, 0.5, 0.9],
        [0.1, 0.8, 0.9, 0.2],
    ],
)
def test_vision_semantics_reject_invalid_normalized_boxes(box: list[float]) -> None:
    response = {
        "status": "ok",
        "observations": [{"label": "object", "normalized_box": box}],
    }

    result = validate_vision_response(_encode(response))

    assert result.category is ResponseCategory.SEMANTIC_REJECTION
    assert result.repair_eligible


def test_vision_semantics_reject_blank_labels() -> None:
    response = {
        "status": "ok",
        "observations": [{"label": " \t", "normalized_box": [0, 0, 1, 1]}],
    }

    result = validate_vision_response(_encode(response))

    assert result.category is ResponseCategory.SEMANTIC_REJECTION


@pytest.mark.parametrize(
    "raw_json,expected_category",
    [
        ('{"status":"ok"', ResponseCategory.INCOMPLETE_JSON_AT_EOF),
        (
            '{"status":"ok","answer":"a","evidence_spans":["x"',
            ResponseCategory.INCOMPLETE_JSON_AT_EOF,
        ),
        (
            '{"status":"ok","answer":"a","evidence_spans":[],"extra":tru',
            ResponseCategory.INCOMPLETE_JSON_AT_EOF,
        ),
        ('{"value":1e', ResponseCategory.INCOMPLETE_JSON_AT_EOF),
        (r'{"value":"\u12', ResponseCategory.INCOMPLETE_JSON_AT_EOF),
        ('{"status":,}', ResponseCategory.MALFORMED_JSON_UNKNOWN_TERMINATION),
        ('{"status":"ok",}', ResponseCategory.MALFORMED_JSON_UNKNOWN_TERMINATION),
    ],
)
def test_json_errors_distinguish_incomplete_from_malformed(
    raw_json: str, expected_category: ResponseCategory
) -> None:
    result = validate_text_response(raw_json, "x")

    assert result.category is expected_category
    assert result.repair_eligible


@pytest.mark.parametrize(
    "category",
    [
        ResponseCategory.INCOMPLETE_JSON_AT_EOF,
        ResponseCategory.MALFORMED_JSON_UNKNOWN_TERMINATION,
        ResponseCategory.SCHEMA_REJECTION,
        ResponseCategory.SEMANTIC_REJECTION,
        ResponseCategory.GENERATION_TRUNCATED,
    ],
)
def test_repair_is_allowed_only_for_repairable_categories(
    category: ResponseCategory,
) -> None:
    assert is_repair_eligible(category)


@pytest.mark.parametrize(
    "category",
    [
        ResponseCategory.VALID_OUTPUT,
        ResponseCategory.REFUSAL,
        ResponseCategory.RESPONSE_CAPTURE_OVERFLOW,
        ResponseCategory.RUNTIME_FAILURE,
        ResponseCategory.CANCELLED,
        ResponseCategory.TIMEOUT,
    ],
)
def test_valid_refusal_and_external_failures_are_not_repairable(
    category: ResponseCategory,
) -> None:
    assert not is_repair_eligible(category)
