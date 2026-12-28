from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import replace
from io import BytesIO

from PIL import Image

import pytest

from media_generation.characters import (
    CharacterAttribute,
    CharacterReferenceSelection,
    CharacterRevision,
    CharacterRevisionReference,
)
from media_generation.domain import (
    CharacterRevisionBinding,
    GenerationRequest,
    SceneRevisionBinding,
)
from media_generation.errors import (
    BackendPreparationError,
    IdempotencyConflictError,
    InputValidationError,
    PrivacyComplianceError,
    ScenePreviewStaleError,
)
from media_generation.engine import validate_metal_inputs
from media_generation.scene_service import SceneService
from media_generation.service import GenerationService, Project
from media_generation.scenes import (
    METAL_SCENE_PROMPT_FORMATTER_VERSION,
    SceneLockedFieldConflictError,
    SceneFieldState,
    SceneHierarchyCycleError,
    SceneNotFoundError,
    format_metal_scene_prompt,
    metal_scene_adapter_configuration_fingerprint,
    metal_scene_prompt_review_digest,
    scene_revision_digest,
)
from test_scene_store import CREATED_AT, PROJECT_ID, _character, _store


def _store_with_published_reference(tmp_path, image_size=(1, 1)):
    """Create a stored Character whose reference bytes pass publication checks."""
    service = GenerationService(tmp_path / "scene.sqlite3", tmp_path / "images")
    service._store.create_project(Project(PROJECT_ID, "Project A", CREATED_AT))
    image = BytesIO()
    Image.new("RGB", image_size, (24, 48, 72)).save(image, format="PNG")
    imported = service.import_project_reference(
        PROJECT_ID, str(uuid.uuid4()), BytesIO(image.getvalue())
    ).artifact
    assert imported is not None
    reference = CharacterRevisionReference(
        artifact_id=imported.artifact_id,
        publication_project_id=PROJECT_ID,
        artifact_digest=imported.sha256,
    )
    character = _character(service._store, tmp_path, references=(reference,))
    return service, service._store, character


def _effective_reference_roles(request: GenerationRequest) -> tuple[str, ...]:
    return request.reference_roles or tuple("reference" for _ in request.reference_ids)


def _scene_request(character, scene_revision, *, prompt, character_revision=None):
    selected = character if character_revision is None else character_revision
    return GenerationRequest(
        prompt,
        reference_ids=tuple(item.artifact_id for item in selected.references),
        reference_roles=tuple(item.role for item in selected.references),
        character_binding=CharacterRevisionBinding(
            PROJECT_ID,
            selected.character_id,
            selected.revision_id,
            selected.snapshot_digest,
        ),
        scene_revision_binding=SceneRevisionBinding(
            PROJECT_ID,
            scene_revision.scene_id,
            scene_revision.revision_id,
            scene_revision.snapshot_digest,
        ),
    )


def _request_with_scene_preview(character, scene_revision, scenes):
    snapshot, prompt = scenes.preview(
        PROJECT_ID, scene_revision.scene_id, scene_revision.revision_id
    )
    request = _scene_request(character, scene_revision, prompt=prompt)
    return (
        replace(
            request,
            scene_preview_digest=snapshot.snapshot_digest,
        ),
        snapshot,
    )


def _canonical_snapshot_json(snapshot: dict[str, object]) -> str:
    return json.dumps(
        snapshot,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _snapshot_json_with_fresh_digest(snapshot: dict[str, object]) -> str:
    payload = dict(snapshot)
    payload.pop("snapshot_digest", None)
    payload["snapshot_digest"] = hashlib.sha256(
        _canonical_snapshot_json(payload).encode("utf-8")
    ).hexdigest()
    return _canonical_snapshot_json(payload)


def test_generation_persists_exact_scene_revision_binding_and_prompt(tmp_path) -> None:
    store, character = _store(tmp_path)
    scenes = SceneService(store)
    scene_revision = scenes.create_scene(
        project_id=PROJECT_ID,
        character_id=character.character_id,
        character_revision_id=character.revision_id,
        operation_key="scene-for-generation",
        activity="walking",
    )
    prompt = scenes.compile_prompt(PROJECT_ID, scene_revision.scene_id, scene_revision.revision_id)
    request = _scene_request(character, scene_revision, prompt=prompt)
    service = GenerationService(store.database_path, tmp_path / "images")

    result = service.enqueue("generate-scene-1", request)

    saved_request = service._store.get_request(result.request_id).request
    job = service._store.get_job(result.job_id)
    assert saved_request.scene_revision_binding == request.scene_revision_binding
    assert saved_request.character_binding == request.character_binding
    assert job.resolved_prompt == prompt
    assert saved_request.scene_authored_intent_digest == request.authored_scene_intent_digest()
    assert saved_request.effective_scene_snapshot is not None
    assert GenerationRequest.from_dict(saved_request.to_dict()).digest() == saved_request.digest()
    for reviewed_field in (
        "prompt_review_digest",
        "scene_effective_prompt",
        "scene_prompt_formatter_version",
        "scene_prompt_mode",
        "scene_prompt_adapter_id",
        "scene_prompt_adapter_configuration_fingerprint",
    ):
        assert reviewed_field not in saved_request.to_dict()
    assert job.resolved_seed == int(saved_request.digest()[:8], 16)
    with service._store._connection() as connection:
        row = connection.execute(
            "SELECT project_id, scene_id, scene_revision_id, scene_revision_digest "
            "FROM generation_scene_bindings WHERE request_id = ?",
            (result.request_id,),
        ).fetchone()
    assert tuple(row) == (
        PROJECT_ID,
        scene_revision.scene_id,
        scene_revision.revision_id,
        scene_revision.snapshot_digest,
    )


def test_store_rejects_effective_snapshot_with_wrong_project_id(tmp_path) -> None:
    store, character = _store(tmp_path)
    scenes = SceneService(store)
    scene_revision = scenes.create_scene(
        project_id=PROJECT_ID,
        character_id=character.character_id,
        character_revision_id=character.revision_id,
        operation_key="snapshot-project-binding",
        activity="walking",
    )
    request, _ = _request_with_scene_preview(character, scene_revision, scenes)
    service = GenerationService(store.database_path, tmp_path / "images")
    resolved_request = service._resolve_scene_request(request)

    snapshot = resolved_request.effective_scene_snapshot
    assert snapshot is not None
    tampered_snapshot = dict(snapshot)
    tampered_snapshot["project_id"] = "project_other"
    tampered_request = replace(
        resolved_request,
        effective_scene_snapshot_json=_snapshot_json_with_fresh_digest(
            tampered_snapshot
        ),
    )

    with store._connection(transaction=True) as connection:
        with pytest.raises(
            ValueError, match="does not match its revision ancestry"
        ):
            store._validate_effective_scene_snapshot(connection, tampered_request)


def test_scene_request_rejects_preview_metadata_without_scene_binding() -> None:
    with pytest.raises(InputValidationError, match="effective scene data requires a SceneRevision binding"):
        GenerationRequest("A blue cube", scene_preview_digest="a" * 64)


def test_scene_and_request_text_reject_unpaired_surrogates_before_hashing(tmp_path) -> None:
    _, character = _store(tmp_path)
    binding = CharacterRevisionBinding(
        PROJECT_ID,
        character.character_id,
        character.revision_id,
        character.snapshot_digest,
    )

    with pytest.raises(ValueError, match="valid UTF-8"):
        scene_revision_digest(
            project_id=PROJECT_ID,
            scene_id="scene-invalid-unicode",
            character_binding=binding,
            activity="walk\ud800ing",
            location=None,
            camera=None,
            lighting=None,
            mood=None,
        )
    with pytest.raises(InputValidationError, match="valid UTF-8"):
        GenerationRequest("prompt\ud800")


def test_metal_scene_formatter_and_review_digest_bind_exact_prompt_and_configuration(
    tmp_path,
) -> None:
    _service, store, character = _store_with_published_reference(
        tmp_path, image_size=(512, 512)
    )
    scenes = SceneService(store)
    revision = scenes.create_scene(
        project_id=PROJECT_ID,
        character_id=character.character_id,
        character_revision_id=character.revision_id,
        operation_key="metal-formatter-order",
        activity="walking",
        location="Station",
        camera="wide",
        lighting="warm",
        mood="hopeful",
    )
    snapshot, _ = scenes.preview(PROJECT_ID, revision.scene_id, revision.revision_id)
    prompt = format_metal_scene_prompt(character, snapshot)

    assert prompt == (
        "Character: species - fox; Activity: walking; Location: Station; "
        "Camera: wide; Lighting: warm; Mood: hopeful"
    )
    assert METAL_SCENE_PROMPT_FORMATTER_VERSION == "metal-scene/v1"
    digest = metal_scene_prompt_review_digest(
        snapshot,
        prompt,
        adapter_id="stable-diffusion-cpp",
        adapter_configuration_json='{"candidate":"one"}',
        mode="structured",
    )
    assert digest != metal_scene_prompt_review_digest(
        snapshot,
        prompt + " ",
        adapter_id="stable-diffusion-cpp",
        adapter_configuration_json='{"candidate":"one"}',
        mode="structured",
    )
    assert digest != metal_scene_prompt_review_digest(
        snapshot,
        prompt,
        adapter_id="stable-diffusion-cpp",
        adapter_configuration_json='{"candidate":"two"}',
        mode="structured",
    )
    assert digest != metal_scene_prompt_review_digest(
        snapshot,
        prompt,
        adapter_id="stable-diffusion-cpp",
        adapter_configuration_json='{"candidate":"one"}',
        mode="exact_override",
    )


def test_metal_scene_review_rejects_stale_binding_before_prompt_envelope(
    tmp_path, monkeypatch
) -> None:
    service, store, character = _store_with_published_reference(
        tmp_path, image_size=(512, 512)
    )
    monkeypatch.setattr(service, "_supports_metal_scene_prompt_review", lambda: True)
    scenes = SceneService(store)
    revision = scenes.create_scene(
        project_id=PROJECT_ID,
        character_id=character.character_id,
        character_revision_id=character.revision_id,
        operation_key="metal-review-stale-binding",
        activity="walking",
    )
    _snapshot, compiled_prompt = scenes.preview(
        PROJECT_ID, revision.scene_id, revision.revision_id
    )
    request = replace(
        _scene_request(character, revision, prompt=compiled_prompt),
        width=512,
        height=512,
        prompt_override="Stand at the station",
    )
    preview = service.preview_scene_generation(request)
    assert preview.prompt == compiled_prompt
    assert preview.effective_prompt == "Stand at the station"
    assert preview.prompt_review_digest is not None

    missing_snapshot_digest = replace(
        request, prompt_review_digest=preview.prompt_review_digest
    )
    with pytest.raises(InputValidationError, match="preview snapshot digest"):
        service.enqueue("metal-review-missing-preview-digest", missing_snapshot_digest)

    stale_invalid = replace(
        request,
        scene_preview_digest="0" * 64,
        prompt_review_digest=preview.prompt_review_digest,
        prompt_override="\x00",
    )
    with pytest.raises(ScenePreviewStaleError, match="ancestry changed"):
        service.preview_scene_generation(stale_invalid)

    current_privacy = service._current_privacy_snapshot()
    changed_configuration = (
        current_privacy[0],
        '{"candidate_configuration":"changed"}',
        current_privacy[2],
        current_privacy[3],
    )
    monkeypatch.setattr(
        service, "_current_privacy_snapshot", lambda: changed_configuration
    )
    reviewed_request = replace(
        request,
        scene_preview_digest=preview.scene_preview_digest,
        prompt_review_digest=preview.prompt_review_digest,
    )
    with pytest.raises(ScenePreviewStaleError, match="prompt review"):
        service.preview_scene_generation(reviewed_request)


def test_scene_request_rejects_malformed_preview_digest(tmp_path) -> None:
    store, character = _store(tmp_path)
    scenes = SceneService(store)
    scene_revision = scenes.create_scene(
        project_id=PROJECT_ID,
        character_id=character.character_id,
        character_revision_id=character.revision_id,
        operation_key="invalid-preview-digest",
        activity="walking",
    )
    request, _snapshot = _request_with_scene_preview(character, scene_revision, scenes)

    with pytest.raises(InputValidationError, match="lowercase SHA-256 digest"):
        replace(request, scene_preview_digest="not-a-digest")


def test_public_single_admission_rejects_server_scene_metadata_before_write(
    tmp_path,
) -> None:
    store, character = _store(tmp_path)
    scenes = SceneService(store)
    revision = scenes.create_scene(
        project_id=PROJECT_ID,
        character_id=character.character_id,
        character_revision_id=character.revision_id,
        operation_key="direct-metadata-scene",
        activity="walking",
    )
    request, _snapshot = _request_with_scene_preview(character, revision, scenes)
    caller_supplied_receipt = replace(
        request,
        scene_authored_intent_digest=request.authored_scene_intent_digest(),
        prompt_review_digest="a" * 64,
        scene_effective_prompt="Character: species - fox; Activity: walking",
        scene_prompt_formatter_version=METAL_SCENE_PROMPT_FORMATTER_VERSION,
        scene_prompt_mode="structured",
        scene_prompt_adapter_id="metal-test",
        scene_prompt_adapter_configuration_fingerprint="b" * 64,
    )
    service = GenerationService(store.database_path, tmp_path / "images")

    with pytest.raises(InputValidationError, match="stored receipt"):
        service.enqueue("caller-supplied-scene-receipt", caller_supplied_receipt)

    assert store.list_scene_generations(PROJECT_ID, revision.scene_id) == ()


def test_project_receipt_reconciles_authored_intent_before_revision_lookup(
    tmp_path,
) -> None:
    store, character = _store(tmp_path)
    scenes = SceneService(store)
    revision = scenes.create_scene(
        project_id=PROJECT_ID,
        character_id=character.character_id,
        character_revision_id=character.revision_id,
        operation_key="receipt-first-scene",
        activity="walking",
    )
    request, _snapshot = _request_with_scene_preview(character, revision, scenes)
    service = GenerationService(store.database_path, tmp_path / "images")
    operation_key = "receipt-first-generation"
    accepted = service.enqueue(operation_key, request)
    intent = {
        "scene_revision_id": revision.revision_id,
        "preview_digest": request.scene_preview_digest,
        "prompt_review_digest": None,
        "prompt_override": request.prompt_override,
        "seed": request.seed,
        "width": request.width,
        "height": request.height,
    }

    receipt = service.reconcile_scene_generation_intent(
        PROJECT_ID,
        revision.scene_id,
        operation_key,
        **intent,
        output_slot="primary",
        operation="generate",
    )

    assert receipt is not None
    assert receipt[0].request_id == accepted.request_id
    assert receipt[1].job_id == accepted.job_id
    with pytest.raises(IdempotencyConflictError):
        service.reconcile_scene_generation_intent(
            PROJECT_ID,
            revision.scene_id,
            operation_key,
            **{**intent, "prompt_override": ""},
        )
    with pytest.raises(IdempotencyConflictError):
        service.reconcile_scene_generation_intent(
            PROJECT_ID,
            revision.scene_id,
            operation_key,
            **{**intent, "scene_revision_id": "scene_rev_missing"},
        )
    with pytest.raises(IdempotencyConflictError):
        service.reconcile_scene_generation_intent(
            PROJECT_ID,
            revision.scene_id,
            operation_key,
            **intent,
            output_slot="secondary",
        )
    with pytest.raises(IdempotencyConflictError):
        service.reconcile_scene_generation_intent(
            PROJECT_ID,
            revision.scene_id,
            operation_key,
            **intent,
            operation="edit",
        )


def test_review_binding_is_rechecked_after_operation_winner_lookup(
    tmp_path, monkeypatch
) -> None:
    service, store, character = _store_with_published_reference(
        tmp_path, image_size=(512, 512)
    )
    monkeypatch.setattr(service, "_supports_metal_scene_prompt_review", lambda: True)
    monkeypatch.setattr(service, "_validate_capabilities", lambda _request: None)
    scenes = SceneService(store)
    revision = scenes.create_scene(
        project_id=PROJECT_ID,
        character_id=character.character_id,
        character_revision_id=character.revision_id,
        operation_key="writer-drift-scene",
        activity="walking",
    )
    _snapshot, prompt = scenes.preview(PROJECT_ID, revision.scene_id, revision.revision_id)
    raw_request = replace(
        _scene_request(character, revision, prompt=prompt),
        width=512,
        height=512,
    )
    preview = service.preview_scene_generation(raw_request)
    submitted = replace(
        raw_request,
        scene_preview_digest=preview.scene_preview_digest,
        prompt_review_digest=preview.prompt_review_digest,
    )
    original_snapshot = service._current_privacy_snapshot()
    changed_snapshot = (
        original_snapshot[0],
        '{"candidate_configuration":"changed after winner lookup"}',
        original_snapshot[2],
        original_snapshot[3],
    )
    snapshot_reads = 0

    def drift_after_admission_snapshot():
        nonlocal snapshot_reads
        snapshot_reads += 1
        return original_snapshot if snapshot_reads == 1 else changed_snapshot

    monkeypatch.setattr(service, "_current_privacy_snapshot", drift_after_admission_snapshot)

    with pytest.raises(ScenePreviewStaleError, match="adapter configuration"):
        service.enqueue("writer-drift-operation", submitted)

    assert snapshot_reads == 2
    assert store.list_scene_generations(PROJECT_ID, revision.scene_id) == ()


def test_reviewed_receipt_replays_after_adapter_switch_but_new_intent_stales(
    tmp_path, monkeypatch
) -> None:
    service, store, character = _store_with_published_reference(
        tmp_path, image_size=(512, 512)
    )
    monkeypatch.setattr(service, "_supports_metal_scene_prompt_review", lambda: True)
    monkeypatch.setattr(service, "_validate_capabilities", lambda _request: None)
    scenes = SceneService(store)
    revision = scenes.create_scene(
        project_id=PROJECT_ID,
        character_id=character.character_id,
        character_revision_id=character.revision_id,
        operation_key="adapter-switch-scene",
        activity="walking",
    )
    _snapshot, prompt = scenes.preview(PROJECT_ID, revision.scene_id, revision.revision_id)
    raw_request = replace(
        _scene_request(character, revision, prompt=prompt),
        width=512,
        height=512,
    )
    preview = service.preview_scene_generation(raw_request)
    submitted = replace(
        raw_request,
        scene_preview_digest=preview.scene_preview_digest,
        prompt_review_digest=preview.prompt_review_digest,
    )
    accepted = service.enqueue("adapter-switch-receipt", submitted)

    monkeypatch.setattr(service, "_supports_metal_scene_prompt_review", lambda: False)
    replay = service.enqueue("adapter-switch-receipt", submitted)

    assert replay.job_id == accepted.job_id
    with pytest.raises(ScenePreviewStaleError, match="no longer supports"):
        service.enqueue("adapter-switch-new-operation", submitted)
    assert len(store.list_scene_generations(PROJECT_ID, revision.scene_id)) == 1


def test_direct_service_recovers_winner_before_privacy_failure(
    tmp_path, monkeypatch
) -> None:
    service, store, character = _store_with_published_reference(
        tmp_path, image_size=(512, 512)
    )
    winner_service = GenerationService(store.database_path, tmp_path / "images")
    for selected_service in (service, winner_service):
        monkeypatch.setattr(
            selected_service,
            "_supports_metal_scene_prompt_review",
            lambda: True,
        )
        monkeypatch.setattr(selected_service, "_validate_capabilities", lambda _request: None)
    scenes = SceneService(store)
    revision = scenes.create_scene(
        project_id=PROJECT_ID,
        character_id=character.character_id,
        character_revision_id=character.revision_id,
        operation_key="privacy-race-scene",
        activity="walking",
    )
    _snapshot, prompt = scenes.preview(PROJECT_ID, revision.scene_id, revision.revision_id)
    raw_request = replace(
        _scene_request(character, revision, prompt=prompt),
        width=512,
        height=512,
    )
    preview = service.preview_scene_generation(raw_request)
    submitted = replace(
        raw_request,
        scene_preview_digest=preview.scene_preview_digest,
        prompt_review_digest=preview.prompt_review_digest,
    )
    result = service._privacy_policy.evaluate(
        service.adapter.adapter_id, service.adapter.configuration
    )
    key = "privacy-race-operation"
    concurrent_winners = []

    def winner_then_privacy_failure():
        concurrent_winners.append(winner_service.enqueue(key, submitted))
        raise PrivacyComplianceError(result)

    monkeypatch.setattr(service, "_current_privacy_snapshot", winner_then_privacy_failure)

    recovered = service.enqueue(key, submitted)

    assert len(concurrent_winners) == 1
    assert recovered.job_id == concurrent_winners[0].job_id
    assert recovered.request_id == concurrent_winners[0].request_id
    assert len(store.list_scene_generations(PROJECT_ID, revision.scene_id)) == 1


def test_scene_prompt_rejects_non_utf8_override_before_revision_hashing() -> None:
    with pytest.raises(InputValidationError, match="valid UTF-8"):
        GenerationRequest("Scene text", prompt_override="broken \ud800 text")
    with pytest.raises(InputValidationError, match="valid UTF-8"):
        GenerationRequest.from_dict({"prompt": "stored broken \ud800 text"})
    with pytest.raises(ValueError, match="valid UTF-8"):
        scene_revision_digest(
            project_id=PROJECT_ID,
            scene_id="scene_utf8",
            character_binding=CharacterRevisionBinding(
                PROJECT_ID, "character_utf8", "character_rev_utf8", "a" * 64
            ),
            activity="broken \ud800 text",
            location=None,
            camera=None,
            lighting=None,
            mood=None,
        )


def test_reviewed_scene_metadata_survives_persisted_request_round_trip(tmp_path) -> None:
    store, character = _store(tmp_path)
    scenes = SceneService(store)
    revision = scenes.create_scene(
        project_id=PROJECT_ID,
        character_id=character.character_id,
        character_revision_id=character.revision_id,
        operation_key="reviewed-request-round-trip",
        activity="walking",
    )
    request, _snapshot = _request_with_scene_preview(character, revision, scenes)
    effective_prompt = "Character: species - fox; Activity: walking"
    configuration_json = "{}"
    review_digest = metal_scene_prompt_review_digest(
        _snapshot,
        effective_prompt,
        adapter_id="metal-test",
        adapter_configuration_json=configuration_json,
        mode="structured",
    )
    reviewed = replace(
        request,
        prompt_review_digest=review_digest,
        scene_effective_prompt=effective_prompt,
        scene_prompt_formatter_version=METAL_SCENE_PROMPT_FORMATTER_VERSION,
        scene_prompt_mode="structured",
        scene_prompt_adapter_id="metal-test",
        scene_prompt_adapter_configuration_fingerprint=(
            metal_scene_adapter_configuration_fingerprint(configuration_json)
        ),
    )

    loaded = GenerationRequest.from_dict(reviewed.to_dict())

    assert loaded.digest() == reviewed.digest()
    assert loaded.effective_prompt == reviewed.effective_prompt
    assert (
        loaded.scene_prompt_formatter_version
        == reviewed.scene_prompt_formatter_version
    )


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("wrong_type", "must be canonical JSON"),
        ("invalid_json", "must be valid JSON"),
        ("non_object", "unsupported format"),
        ("boolean_version", "unsupported format"),
        ("missing_digest", "requires.*digest"),
        ("digest_mismatch", "digest does not match"),
        ("binding_mismatch", "does not match its scene binding"),
    ],
)
def test_scene_request_rejects_malformed_effective_snapshot(
    tmp_path, case: str, message: str
) -> None:
    store, character = _store(tmp_path)
    scenes = SceneService(store)
    scene_revision = scenes.create_scene(
        project_id=PROJECT_ID,
        character_id=character.character_id,
        character_revision_id=character.revision_id,
        operation_key=f"invalid-snapshot-{case}",
        activity="walking",
    )
    request, snapshot = _request_with_scene_preview(character, scene_revision, scenes)
    payload = snapshot.to_dict()

    if case == "wrong_type":
        snapshot_json: object = 42
    elif case == "invalid_json":
        snapshot_json = "{"
    elif case == "non_object":
        snapshot_json = "[]"
    elif case == "boolean_version":
        payload["format_version"] = True
        snapshot_json = _canonical_snapshot_json(payload)
    elif case == "missing_digest":
        payload.pop("snapshot_digest")
        snapshot_json = _canonical_snapshot_json(payload)
    elif case == "digest_mismatch":
        payload["scene_id"] = "scene_other"
        snapshot_json = _canonical_snapshot_json(payload)
    else:
        payload["scene_id"] = "scene_other"
        snapshot_json = _snapshot_json_with_fresh_digest(payload)

    with pytest.raises(InputValidationError, match=message):
        replace(request, effective_scene_snapshot_json=snapshot_json)


def test_generation_request_from_dict_rejects_non_finite_scene_snapshot() -> None:
    with pytest.raises(InputValidationError, match="effective scene snapshot"):
        GenerationRequest.from_dict(
            {
                "prompt": "A blue cube",
                "effective_scene_snapshot": {"activity": float("nan")},
            }
        )


def test_unbound_scene_request_accessors_are_explicit() -> None:
    request = GenerationRequest("A blue cube")

    assert request.effective_scene_snapshot is None
    with pytest.raises(InputValidationError, match="requires both scene bindings"):
        request.authored_scene_intent_digest()


def test_scene_resolution_rejects_a_missing_selected_revision(tmp_path) -> None:
    store, _character = _store(tmp_path)

    with pytest.raises(SceneNotFoundError, match="SceneRevision not found"):
        SceneService(store).resolve_effective_scene(PROJECT_ID, "scene_rev_missing")


def test_new_generation_rejects_a_stale_effective_preview(tmp_path) -> None:
    store, character = _store(tmp_path)
    scenes = SceneService(store)
    parent = scenes.create_scene(
        project_id=PROJECT_ID,
        character_id=character.character_id,
        character_revision_id=character.revision_id,
        operation_key="stale-preview-parent",
        activity="walking",
    )
    child = scenes.create_scene(
        project_id=PROJECT_ID,
        character_id=character.character_id,
        character_revision_id=character.revision_id,
        operation_key="stale-preview-child",
        parent_scene_id=parent.scene_id,
        activity_state=SceneFieldState.INHERIT,
    )
    preview, prompt = scenes.preview(PROJECT_ID, child.scene_id, child.revision_id)
    request = replace(
        _scene_request(character, child, prompt=prompt),
        scene_preview_digest=preview.snapshot_digest,
    )
    service = GenerationService(store.database_path, tmp_path / "images")
    scenes.save_revision(
        project_id=PROJECT_ID,
        scene_id=parent.scene_id,
        expected_current_revision_id=parent.revision_id,
        character_id=character.character_id,
        character_revision_id=character.revision_id,
        operation_key="stale-preview-parent-revision",
        activity="running",
    )

    with pytest.raises(ScenePreviewStaleError):
        service.enqueue("stale-preview-operation", request)

    assert store.list_scene_generations(PROJECT_ID, child.scene_id) == ()


def test_scene_metal_exact_override(tmp_path) -> None:
    service, store, character = _store_with_published_reference(
        tmp_path, image_size=(512, 512)
    )
    imported = store.get_artifact(character.references[0].artifact_id)
    assert (imported.width, imported.height) == (512, 512)
    assert len(character.references) == 1
    assert character.references[0].role == "reference"
    scenes = SceneService(store)
    revision = scenes.create_scene(
        project_id=PROJECT_ID,
        character_id=character.character_id,
        character_revision_id=character.revision_id,
        operation_key="metal-exact-override-scene",
        activity="Standing",
    )
    snapshot, prompt = scenes.preview(PROJECT_ID, revision.scene_id, revision.revision_id)
    request = replace(
        _scene_request(character, revision, prompt=prompt),
        scene_preview_digest=snapshot.snapshot_digest,
        prompt_override="  Stand on platform.  ",
        width=512,
        height=512,
    )
    request = replace(
        request, scene_authored_intent_digest=request.authored_scene_intent_digest()
    )

    assert request.prompt == "Character: species — fox\nActivity: Standing"
    assert request.effective_prompt.encode("ascii") == b"  Stand on platform.  "
    assert len(request.effective_prompt.encode("ascii")) == 22
    assert request.width == request.height == 512
    assert _effective_reference_roles(request) == ("reference",)
    assert snapshot.activity == "Standing"
    assert store.get_scene_revision(PROJECT_ID, revision.scene_id, revision.revision_id) == revision
    with pytest.raises(BackendPreparationError) as error:
        validate_metal_inputs(
            prompt=request.prompt,
            width=request.width,
            height=request.height,
            reference_roles=_effective_reference_roles(request),
        )
    assert error.value.code == "operation_unsupported"
    assert "printable ASCII" in str(error)
    validate_metal_inputs(
        prompt=request.effective_prompt,
        width=request.width,
        height=request.height,
        reference_roles=_effective_reference_roles(request),
    )


def test_scene_metal_locked_location_before_admission(tmp_path, monkeypatch) -> None:
    service, store, character = _store_with_published_reference(
        tmp_path, image_size=(512, 512)
    )
    characters = service.character_profiles
    locked = characters.revise_character(
        project_id=PROJECT_ID,
        character_id=character.character_id,
        expected_current_revision_id=character.revision_id,
        attributes=(CharacterAttribute("species", "fox"), CharacterAttribute("LOCATION", "Cabin", locked=True)),
        references=tuple(CharacterReferenceSelection(item.artifact_id) for item in character.references),
        operation_key="metal-lock-character-revision",
    )
    scenes = SceneService(store)
    matching = scenes.create_scene(
        project_id=PROJECT_ID,
        character_id=character.character_id,
        character_revision_id=locked.revision_id,
        operation_key="metal-lock-matching-scene",
        location="Cabin",
    )
    matching_snapshot, matching_prompt = scenes.preview(
        PROJECT_ID, matching.scene_id, matching.revision_id
    )
    assert matching_snapshot.location == "Cabin"
    assert matching_prompt == (
        "Character: species — fox; LOCATION — Cabin\nLocation: Cabin"
    )
    conflicting = scenes.create_scene(
        project_id=PROJECT_ID,
        character_id=character.character_id,
        character_revision_id=locked.revision_id,
        operation_key="metal-lock-conflicting-scene",
        location="Train station",
    )
    request = replace(
        _scene_request(character, conflicting, prompt="scene prompt", character_revision=locked),
        prompt_override="  Stand on platform.  ",
        width=512,
        height=512,
    )
    admission_calls = []

    def fail_if_admitted(*_args, **_kwargs):
        admission_calls.append(True)
        raise AssertionError("canonical admission must not be reached")

    monkeypatch.setattr(service, "_admit_canonical_request", fail_if_admitted)
    with pytest.raises(SceneLockedFieldConflictError, match="location"):
        service.enqueue("metal-lock-conflict-operation", request)

    assert admission_calls == []
    assert service.get_scene_generation_operation(PROJECT_ID, "metal-lock-conflict-operation") is None
    assert service.list_scene_generations(PROJECT_ID, conflicting.scene_id) == ()


def test_accepted_generation_replays_its_snapshot_after_hierarchy_cycles(tmp_path) -> None:
    store, character = _store(tmp_path)
    scenes = SceneService(store)
    scene_b = scenes.create_scene(
        project_id=PROJECT_ID,
        character_id=character.character_id,
        character_revision_id=character.revision_id,
        operation_key="cycle-replay-b-create",
        activity="walking",
    )
    scene_a = scenes.create_scene(
        project_id=PROJECT_ID,
        character_id=character.character_id,
        character_revision_id=character.revision_id,
        operation_key="cycle-replay-a-create",
        parent_scene_id=scene_b.scene_id,
        activity_state=SceneFieldState.INHERIT,
    )
    preview, prompt = scenes.preview(PROJECT_ID, scene_a.scene_id, scene_a.revision_id)
    request = replace(
        _scene_request(character, scene_a, prompt=prompt),
        scene_preview_digest=preview.snapshot_digest,
        operation="generate",
    )
    service = GenerationService(store.database_path, tmp_path / "images")
    accepted = service.enqueue("accepted-before-cycle", request)

    current_a = scenes.save_revision(
        project_id=PROJECT_ID,
        scene_id=scene_a.scene_id,
        expected_current_revision_id=scene_a.revision_id,
        character_id=character.character_id,
        character_revision_id=character.revision_id,
        operation_key="cycle-replay-a-root",
        parent_scene_id=None,
        activity_state=SceneFieldState.INHERIT,
    )
    scenes.save_revision(
        project_id=PROJECT_ID,
        scene_id=scene_b.scene_id,
        expected_current_revision_id=scene_b.revision_id,
        character_id=character.character_id,
        character_revision_id=character.revision_id,
        operation_key="cycle-replay-b-inherits-a",
        parent_scene_id=scene_a.scene_id,
        activity_state=SceneFieldState.INHERIT,
    )

    with pytest.raises(SceneHierarchyCycleError):
        scenes.resolve_effective_scene(PROJECT_ID, scene_a.revision_id)

    replay = service.enqueue("accepted-before-cycle", request)

    assert replay.request_id == accepted.request_id
    assert replay.job_id == accepted.job_id
    stored = store.get_request(accepted.request_id).request
    snapshot = stored.effective_scene_snapshot
    assert snapshot is not None
    assert snapshot["activity"] == "walking"
    assert (
        snapshot["contributing_revisions"][0]["revision_id"]
        == scene_a.revision_id
    )
    assert store.get_scene(PROJECT_ID, scene_a.scene_id).current_revision_id == current_a.revision_id


def test_queued_scene_generation_stays_pinned_after_head_advance_and_restart(tmp_path) -> None:
    service, store, character = _store_with_published_reference(tmp_path)
    scenes = SceneService(store)
    first = scenes.create_scene(
        project_id=PROJECT_ID,
        character_id=character.character_id,
        character_revision_id=character.revision_id,
        operation_key="scene-pinned-create",
        activity="walking",
    )
    original_prompt = scenes.compile_prompt(PROJECT_ID, first.scene_id, first.revision_id)
    request = _scene_request(character, first, prompt=original_prompt)
    queued = service.enqueue("scene-generation-pinned-before-save", request)

    second = scenes.save_revision(
        project_id=PROJECT_ID,
        scene_id=first.scene_id,
        expected_current_revision_id=first.revision_id,
        character_id=character.character_id,
        character_revision_id=character.revision_id,
        operation_key="scene-pinned-second-revision",
        activity="running",
    )
    assert second.revision_id != first.revision_id
    assert scenes.compile_prompt(PROJECT_ID, first.scene_id, second.revision_id) != original_prompt

    restarted = GenerationService(store.database_path, tmp_path / "images")
    persisted = restarted._store.get_request(queued.request_id)
    assert persisted.request.scene_revision_binding == request.scene_revision_binding
    assert persisted.request.character_binding == request.character_binding
    assert persisted.request.reference_ids == request.reference_ids
    assert _effective_reference_roles(persisted.request) == _effective_reference_roles(request)
    assert persisted.request.prompt == original_prompt

    report = restarted._run_jobs(limit=1, job_id=queued.job_id)
    assert report["processed"] == 1
    completed = restarted._store.get_job(queued.job_id)
    assert completed.status == "succeeded"
    assert completed.resolved_prompt == original_prompt
    recovered_request = restarted._store.get_request(queued.request_id).request
    assert recovered_request.scene_revision_binding == request.scene_revision_binding
    assert recovered_request.scene_revision_binding.revision_id == first.revision_id
    assert recovered_request.character_binding == request.character_binding
    assert recovered_request.reference_ids == request.reference_ids
    assert _effective_reference_roles(recovered_request) == _effective_reference_roles(request)


def test_three_level_scene_snapshot_and_request_identity_survive_ancestor_revision_and_restart(
    tmp_path,
) -> None:
    service, store, character = _store_with_published_reference(tmp_path)
    scenes = SceneService(store)
    grandparent = scenes.create_scene(
        project_id=PROJECT_ID,
        character_id=character.character_id,
        character_revision_id=character.revision_id,
        operation_key="three-level-grandparent-create",
        activity="walking",
        location="Forest",
    )
    parent = scenes.create_scene(
        project_id=PROJECT_ID,
        character_id=character.character_id,
        character_revision_id=character.revision_id,
        operation_key="three-level-parent-create",
        parent_scene_id=grandparent.scene_id,
        activity="running",
    )
    child = scenes.create_scene(
        project_id=PROJECT_ID,
        character_id=character.character_id,
        character_revision_id=character.revision_id,
        operation_key="three-level-child-create",
        parent_scene_id=parent.scene_id,
    )

    preview, _ = scenes.preview(PROJECT_ID, child.scene_id, child.revision_id)
    request, _ = _request_with_scene_preview(character, child, scenes)
    accepted = service.enqueue("three-level-scene-generation", request)
    accepted_record = store.get_request(accepted.request_id)
    accepted_snapshot = accepted_record.request.effective_scene_snapshot
    assert accepted_snapshot is not None
    assert accepted_snapshot["activity"] == "running"
    assert accepted_snapshot["location"] == "Forest"
    assert accepted_snapshot["field_sources"]["activity"] == parent.revision_id
    assert accepted_snapshot["field_sources"]["location"] == grandparent.revision_id
    assert [
        item["revision_id"] for item in accepted_snapshot["contributing_revisions"]
    ] == [child.revision_id, parent.revision_id, grandparent.revision_id]

    accepted_identity = (
        accepted.request_id,
        accepted.job_id,
        accepted_record.request_digest,
        accepted_record.request.scene_preview_digest,
    )
    assert accepted_record.request.scene_preview_digest == preview.snapshot_digest

    revised_grandparent = scenes.save_revision(
        project_id=PROJECT_ID,
        scene_id=grandparent.scene_id,
        expected_current_revision_id=grandparent.revision_id,
        character_id=character.character_id,
        character_revision_id=character.revision_id,
        operation_key="three-level-grandparent-revise",
        location="Canyon",
    )
    current_preview, _ = scenes.preview(PROJECT_ID, child.scene_id, child.revision_id)
    assert current_preview.snapshot_digest != preview.snapshot_digest
    assert current_preview.to_dict()["field_sources"]["location"] == (
        revised_grandparent.revision_id
    )

    restarted = GenerationService(store.database_path, tmp_path / "images")
    persisted_record = restarted._store.get_request(accepted.request_id)
    persisted_identity = (
        persisted_record.request_id,
        accepted.job_id,
        persisted_record.request_digest,
        persisted_record.request.scene_preview_digest,
    )
    assert persisted_identity == accepted_identity
    assert persisted_record.request.digest() == accepted_record.request.digest()
    assert persisted_record.request.effective_scene_snapshot == accepted_snapshot


def test_generation_rejects_character_revision_that_differs_from_scene_pin(tmp_path) -> None:
    store, character = _store(tmp_path)
    scenes = SceneService(store)
    scene_revision = scenes.create_scene(
        project_id=PROJECT_ID,
        character_id=character.character_id,
        character_revision_id=character.revision_id,
        operation_key="scene-with-character-pin",
    )
    next_character = CharacterRevision(
        revision_id="character-revision-next",
        character_id=character.character_id,
        revision_number=2,
        predecessor_revision_id=character.revision_id,
        creation_project_id=PROJECT_ID,
        created_at="2026-12-05T12:01:00Z",
        attributes=character.attributes,
        references=character.references,
        snapshot_digest="f" * 64,
        operation_key="character-revision-next-op",
        operation_kind="revise",
        mutation_request_digest="e" * 64,
    )
    store.append_character_revision(
        PROJECT_ID, character.character_id, character.revision_id, next_character
    )
    service = GenerationService(store.database_path, tmp_path / "images")
    request = _scene_request(
        character,
        scene_revision,
        prompt="Character: species — fox",
        character_revision=next_character,
    )

    with pytest.raises(ValueError, match="SceneRevision binding"):
        service.enqueue("generation-wrong-character-pin", request)

    with service._store._connection() as connection:
        assert connection.execute("SELECT count(*) FROM generation_jobs").fetchone()[0] == 0
