import hashlib
import json

import pytest
import media_generation.scene_planning as scene_planning

from media_generation.inference import (
    InferenceKind,
    SCENE_PLANNING_CONTRACT_ID,
    response_contract_identity_sha256,
)
from media_generation.inference_service import _calibration_marker
from media_generation.privacy import LLAMA_CPP_ADAPTER_ID
from media_generation.scene_planning import (
    ScenePlanningContextOverflow,
    SCENE_PLANNING_MARKER_KEY,
    build_scene_planning_prompt,
    make_scene_planning_marker,
    merge_scene_planning_refinement,
    validate_scene_planning_marker,
)
from media_generation.store import SQLiteStore, _inference_calibration_identity


def test_scene_planning_marker_pins_project_character_and_operation() -> None:
    marker = make_scene_planning_marker(
        project_id="project-1",
        character_id="character-1",
        character_revision_id="revision-1",
        character_revision_digest="a" * 64,
        mode="director",
        idempotency_key="turn-key-1",
        intent_sha256="c" * 64,
    )

    assert marker == {
        "version": 2,
        "project_id": "project-1",
        "character_id": "character-1",
        "character_revision_id": "revision-1",
        "character_revision_digest": "a" * 64,
        "mode": "director",
        "operation_key_sha256": hashlib.sha256(b"turn-key-1").hexdigest(),
        "intent_sha256": "c" * 64,
        "proposal_source_operation_key_sha256": None,
        "proposal_index": None,
        "allowed_fields": [],
        "creator_edits": {},
    }
    assert validate_scene_planning_marker(marker) == marker
    assert SCENE_PLANNING_MARKER_KEY == "_scene_planning"


def test_scene_planning_marker_binds_refinement_target_and_field_allowlist() -> None:
    marker = make_scene_planning_marker(
        project_id="project-1",
        character_id="character-1",
        character_revision_id="revision-1",
        character_revision_digest="a" * 64,
        mode="assisted",
        idempotency_key="turn-key-2",
        intent_sha256="d" * 64,
        proposal_source_operation_key="proposal-key-1",
        proposal_index=1,
        allowed_fields=("camera", "lighting"),
        creator_edits={"location": None},
    )

    assert marker["proposal_source_operation_key_sha256"] == hashlib.sha256(
        b"proposal-key-1"
    ).hexdigest()
    assert marker["proposal_index"] == 1
    assert marker["allowed_fields"] == ["camera", "lighting"]
    assert marker["creator_edits"] == {"location": None}
    assert validate_scene_planning_marker(marker) == marker


@pytest.mark.parametrize(
    "change",
    [
        {"version": 3},
        {"mode": "autonomous"},
        {"character_revision_digest": "A" * 64},
        {"operation_key_sha256": "not-a-digest"},
        {"unexpected": True},
    ],
)
def test_scene_planning_marker_rejects_unrecognized_identity(change) -> None:
    marker = make_scene_planning_marker(
        project_id="project-1",
        character_id="character-1",
        character_revision_id="revision-1",
        character_revision_digest="a" * 64,
        mode="assisted",
        idempotency_key="turn-key-1",
        intent_sha256="c" * 64,
    )
    marker.update(change)

    with pytest.raises(ValueError):
        validate_scene_planning_marker(marker)


def test_scene_planning_calibration_identity_is_supported_by_both_validators() -> None:
    contract_digest = response_contract_identity_sha256(
        InferenceKind.TEXT, SCENE_PLANNING_CONTRACT_ID
    )
    assert contract_digest is not None
    calibration = {
        "version": 2,
        "kind": "text",
        "candidate_sha256": "a" * 64,
        "configuration_sha256": "b" * 64,
        "response_contract_id": SCENE_PLANNING_CONTRACT_ID,
        "response_contract_identity_sha256": contract_digest,
    }

    expected = {
        "kind": "text",
        "candidate_sha256": "a" * 64,
        "configuration_sha256": "b" * 64,
        "response_contract_id": SCENE_PLANNING_CONTRACT_ID,
        "response_contract_identity_sha256": contract_digest,
    }
    assert _calibration_marker({"_calibration": calibration}) == expected
    assert _inference_calibration_identity(calibration) == expected


def test_scene_planning_calibration_identity_can_be_queried_for_restoration(
    tmp_path,
) -> None:
    identity_digest = response_contract_identity_sha256(
        InferenceKind.TEXT, SCENE_PLANNING_CONTRACT_ID
    )
    assert identity_digest is not None
    store = SQLiteStore(tmp_path / "inference.sqlite3")

    assert (
        store.get_completed_inference_calibration(
            adapter_id=LLAMA_CPP_ADAPTER_ID,
            identity={
                "kind": "text",
                "candidate_sha256": "a" * 64,
                "configuration_sha256": "b" * 64,
                "response_contract_id": SCENE_PLANNING_CONTRACT_ID,
                "response_contract_identity_sha256": identity_digest,
            },
        )
        is None
    )


def test_context_budget_trims_oldest_turn_pair_and_preserves_current_intent() -> None:
    turns = (
        {"role": "assistant", "content": "old assistant answer"},
        {"role": "creator", "content": "old creator response"},
        {"role": "assistant", "content": "current assistant answer"},
        {"role": "creator", "content": "latest creator request"},
    )
    result = build_scene_planning_prompt(
        mode="assisted",
        character_context={"revision_id": "revision-1", "attributes": []},
        original_brief="Keep the fox in a woodland setting.",
        turns=turns,
        active_proposal={"title": "Dawn walk", "activity": "walking"},
        creator_edits={"camera": None},
        proposal_source_operation_key="proposal-operation-1",
        proposal_index=0,
        allowed_fields=("camera",),
        count_rendered_tokens=lambda prompts: tuple(
            80 if "old assistant answer" in prompt else 40 for prompt in prompts
        ),
        context_tokens=100,
        output_tokens=50,
    )

    assert result.trimmed_pairs == 1
    assert result.turns == turns[2:]
    planning_input = json.loads(result.prompt)
    assert planning_input["original_brief"] == "Keep the fox in a woodland setting."
    assert planning_input["turns"][-1]["content"] == "latest creator request"
    assert planning_input["active_proposal"]["title"] == "Dawn walk"
    assert planning_input["proposal_index"] == 0
    assert planning_input["allowed_fields"] == ["camera"]
    assert planning_input["creator_edits"] == {"camera": None}


@pytest.mark.parametrize("fits", [True, False])
def test_context_budget_batches_ordered_suffixes(fits: bool) -> None:
    turns = tuple(
        {"role": role, "content": f"{role}-{i:02}"}
        for i in range(19) for role in ("assistant", "creator")
    )
    batches = []

    def count(prompts):
        starts = []
        for prompt in prompts:
            assert "creator-18" in prompt and "protected brief" in prompt
            starts.append(next(i for i in range(19) if f"assistant-{i:02}" in prompt))
        batches.append(starts)
        return tuple(40 if fits and i in (10, 12) else 90 - i for i in starts)

    def build():
        return build_scene_planning_prompt(
            mode="director", character_context={}, original_brief="protected brief",
            turns=turns, active_proposal=None, creator_edits={},
            count_rendered_tokens=count, context_tokens=100, output_tokens=50,
        )

    if fits:
        result = build()
        assert result.trimmed_pairs == 10
        assert result.turns == turns[20:]
        assert result.input_tokens == 40
    else:
        with pytest.raises(ScenePlanningContextOverflow) as error:
            build()
        assert error.value.input_tokens == 72
    assert [i for batch in batches for i in batch] == list(range(16 if fits else 19))
    assert [len(batch) for batch in batches] == ([8, 8] if fits else [8, 8, 3])


@pytest.mark.parametrize("counts", [(1,), (1, 0), (1, True)])
def test_context_budget_validates_entire_batch_before_selection(counts) -> None:
    with pytest.raises(ValueError, match="native tokenizer"):
        build_scene_planning_prompt(
            mode="director",
            character_context={},
            original_brief="Synthetic brief",
            turns=tuple(
                {"role": role, "content": role}
                for role in ("assistant", "creator") * 2
            ),
            active_proposal=None,
            creator_edits={},
            count_rendered_tokens=lambda prompts: counts,
            context_tokens=100,
            output_tokens=50,
        )


def test_context_budget_trims_oversized_history_before_rendering_it(monkeypatch) -> None:
    turns = (
        {"role": "assistant", "content": 'old "answer" ' + '"' * 40_000},
        {"role": "creator", "content": "old request " + "\\" * 36_000},
        {"role": "assistant", "content": "current answer"},
        {"role": "creator", "content": "latest request"},
    )
    rendered_sizes: list[int] = []
    tokenizer_batches: list[tuple[int, ...]] = []
    original_render_prompt = scene_planning.render_prompt

    def guarded_render(kind, prompt, **kwargs):
        size = len(prompt.encode("utf-8"))
        assert size <= scene_planning.MAX_INFERENCE_TEXT_BYTES
        rendered_sizes.append(size)
        return original_render_prompt(kind, prompt, **kwargs)

    def count_tokens(prompts):
        sizes = tuple(len(prompt.encode("utf-8")) for prompt in prompts)
        assert all(size <= scene_planning.MAX_INFERENCE_TEXT_BYTES for size in sizes)
        tokenizer_batches.append(sizes)
        return tuple(40 for _prompt in prompts)

    monkeypatch.setattr(scene_planning, "render_prompt", guarded_render)

    result = build_scene_planning_prompt(
        mode="assisted",
        character_context={"revision_id": "revision-1", "attributes": []},
        original_brief="Keep the fox in a woodland setting.",
        turns=turns,
        active_proposal=None,
        creator_edits={"camera": "creator framing"},
        count_rendered_tokens=count_tokens,
        context_tokens=100,
        output_tokens=50,
    )

    assert result.trimmed_pairs == 1
    assert result.turns == turns[2:]
    planning_input = json.loads(result.prompt)
    assert planning_input["original_brief"] == "Keep the fox in a woodland setting."
    assert planning_input["turns"][-1]["content"] == "latest request"
    assert planning_input["creator_edits"] == {"camera": "creator framing"}
    assert len(rendered_sizes) == 1
    assert len(tokenizer_batches) == 1
    assert len(tokenizer_batches[0]) == 1
    assert tokenizer_batches[0][0] <= scene_planning.MAX_INFERENCE_TEXT_BYTES


def test_context_budget_trims_utf8_oversized_history_before_rendering(monkeypatch) -> None:
    byte_limit = scene_planning.MAX_INFERENCE_TEXT_BYTES
    old_answer = "é" * (byte_limit // 2 + 1)
    assert len(old_answer) < byte_limit
    assert len(old_answer.encode("utf-8")) > byte_limit
    turns = (
        {"role": "assistant", "content": old_answer},
        {"role": "creator", "content": "old creator turn"},
        {"role": "assistant", "content": "current assistant turn"},
        {"role": "creator", "content": "latest creator turn"},
    )
    rendered_sizes: list[int] = []
    token_batches: list[tuple[str, ...]] = []
    original_render_prompt = scene_planning.render_prompt

    def guarded_render(kind, prompt, **kwargs):
        size = len(prompt.encode("utf-8"))
        assert size <= byte_limit
        rendered_sizes.append(size)
        return original_render_prompt(kind, prompt, **kwargs)

    def count_tokens(prompts):
        batch = tuple(prompts)
        assert len(batch) == 1
        assert all(len(prompt.encode("utf-8")) <= byte_limit for prompt in batch)
        token_batches.append(batch)
        return (40,)

    monkeypatch.setattr(scene_planning, "render_prompt", guarded_render)
    result = build_scene_planning_prompt(
        mode="assisted",
        character_context={"revision_id": "revision-1", "attributes": []},
        original_brief="Keep the fox beside the trail.",
        turns=turns,
        active_proposal=None,
        creator_edits={},
        count_rendered_tokens=count_tokens,
        context_tokens=100,
        output_tokens=50,
    )

    assert result.trimmed_pairs == 1
    assert result.turns == turns[2:]
    assert len(rendered_sizes) == 1
    assert len(token_batches) == 1
    assert "é" not in token_batches[0][0]


def test_context_prompt_omits_durable_assistant_operation_metadata() -> None:
    result = build_scene_planning_prompt(
        mode="assisted",
        character_context={"revision_id": "revision-1", "attributes": []},
        original_brief="Keep the fox in a woodland setting.",
        turns=(
            {
                "role": "assistant",
                "content": "A proposal response.",
                "operation_key": "private-operation-key",
            },
            {"role": "creator", "content": "Bring the camera closer."},
        ),
        active_proposal=None,
        creator_edits={},
        count_rendered_tokens=lambda prompts: tuple(40 for _prompt in prompts),
        context_tokens=100,
        output_tokens=50,
    )

    assert result.turns[0]["operation_key"] == "private-operation-key"
    assert "operation_key" not in json.loads(result.prompt)["turns"][0]


def test_context_budget_reports_overflow_when_protected_context_does_not_fit() -> None:
    with pytest.raises(ScenePlanningContextOverflow) as failure:
        build_scene_planning_prompt(
            mode="director",
            character_context={"revision_id": "revision-1", "attributes": []},
            original_brief="A sufficiently broad creative brief.",
            turns=(),
            active_proposal=None,
            creator_edits={},
            count_rendered_tokens=lambda prompts: tuple(51 for _prompt in prompts),
            context_tokens=100,
            output_tokens=50,
        )

    assert failure.value.input_tokens == 51
    assert failure.value.input_limit == 50


def test_context_budget_reports_protected_byte_overflow_without_token_claims() -> None:
    with pytest.raises(ScenePlanningContextOverflow) as failure:
        build_scene_planning_prompt(
            mode="director",
            character_context={"revision_id": "revision-1", "attributes": []},
            original_brief="x" * 70_000,
            turns=(),
            active_proposal=None,
            creator_edits={},
            count_rendered_tokens=lambda _prompts: pytest.fail(
                "an oversized protected prompt must not reach the tokenizer"
            ),
            context_tokens=4096,
            output_tokens=512,
        )

    assert failure.value.input_tokens is None
    assert failure.value.input_bytes is not None
    assert failure.value.input_bytes > failure.value.input_byte_limit


def test_context_budget_rejects_zero_native_token_count() -> None:
    with pytest.raises(ValueError, match="invalid count"):
        build_scene_planning_prompt(
            mode="director",
            character_context={"revision_id": "revision-1", "attributes": []},
            original_brief="A quiet scene at dawn.",
            turns=(),
            active_proposal=None,
            creator_edits={},
            count_rendered_tokens=lambda _prompts: (0,),
            context_tokens=4096,
            output_tokens=512,
        )


def test_refinement_merge_preserves_omitted_fields_and_creator_edits() -> None:
    merged = merge_scene_planning_refinement(
        {
            "title": "Dawn walk",
            "activity": "walking",
            "location": "forest",
            "camera": "wide",
            "lighting": "soft",
            "mood": "calm",
        },
        {"location": None, "lighting": "golden"},
        {"camera": "close-up"},
        allowed_fields=("location", "lighting"),
    )

    assert merged == {
        "title": "Dawn walk",
        "activity": "walking",
        "location": None,
        "camera": "close-up",
        "lighting": "golden",
        "mood": "calm",
    }


def test_refinement_merge_rejects_changes_outside_submitted_field_allowlist() -> None:
    with pytest.raises(ValueError, match="outside the submitted field allowlist"):
        merge_scene_planning_refinement(
            {
                "title": "Dawn walk",
                "activity": "walking",
                "location": "forest",
                "camera": "wide",
                "lighting": "soft",
                "mood": "calm",
            },
            {"location": "clearing"},
            {},
            allowed_fields=("camera",),
        )
