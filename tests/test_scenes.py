from __future__ import annotations

import hashlib
import string

import pytest

from media_generation.characters import CharacterAttribute, CharacterRevision
from media_generation.domain import CharacterRevisionBinding
from media_generation.engine import validate_metal_inputs
from media_generation.errors import BackendPreparationError
from media_generation.scenes import (
    Scene,
    SceneFieldState,
    SceneRevision,
    compile_scene_prompt,
    scene_revision_digest,
)


PROJECT_ID = "proj_0123456789abcdef0123456789abcdef"
OTHER_PROJECT_ID = "proj_1123456789abcdef0123456789abcdef"
CREATED_AT = "2026-12-05T12:00:00Z"


def _character_revision(
    attributes: tuple[CharacterAttribute, ...] = (),
) -> CharacterRevision:
    return CharacterRevision(
        revision_id="character-revision-1",
        character_id="character-1",
        revision_number=1,
        predecessor_revision_id=None,
        creation_project_id=PROJECT_ID,
        created_at=CREATED_AT,
        attributes=attributes,
        references=(),
        snapshot_digest="a" * 64,
        operation_key="character-create-1",
        operation_kind="create",
        mutation_request_digest="b" * 64,
    )


def _scene_revision(
    character: CharacterRevision,
    *,
    project_id: str = PROJECT_ID,
    revision_id: str = "scene-revision-1",
    revision_number: int = 1,
    predecessor_revision_id: str | None = None,
    activity: str | None = None,
    location: str | None = None,
    camera: str | None = None,
    lighting: str | None = None,
    mood: str | None = None,
    parent_scene_id: str | None = None,
    activity_state: SceneFieldState | None = None,
    location_state: SceneFieldState | None = None,
    camera_state: SceneFieldState | None = None,
    lighting_state: SceneFieldState | None = None,
    mood_state: SceneFieldState | None = None,
    operation_key: str = "scene-save-1",
    operation_kind: str = "create",
    mutation_request_digest: str = "d" * 64,
) -> SceneRevision:
    binding = CharacterRevisionBinding(
        project_id,
        character.character_id,
        character.revision_id,
        character.snapshot_digest,
    )
    digest = scene_revision_digest(
        project_id=project_id,
        scene_id="scene-1",
        character_binding=binding,
        activity=activity,
        location=location,
        camera=camera,
        lighting=lighting,
        mood=mood,
        parent_scene_id=parent_scene_id,
        activity_state=activity_state,
        location_state=location_state,
        camera_state=camera_state,
        lighting_state=lighting_state,
        mood_state=mood_state,
    )
    return SceneRevision(
        revision_id=revision_id,
        scene_id="scene-1",
        project_id=project_id,
        revision_number=revision_number,
        predecessor_revision_id=predecessor_revision_id,
        character_binding=binding,
        created_at=CREATED_AT,
        activity=activity,
        location=location,
        camera=camera,
        lighting=lighting,
        mood=mood,
        snapshot_digest=digest,
        operation_key=operation_key,
        operation_kind=operation_kind,
        mutation_request_digest=mutation_request_digest,
        parent_scene_id=parent_scene_id,
        activity_state=activity_state,
        location_state=location_state,
        camera_state=camera_state,
        lighting_state=lighting_state,
        mood_state=mood_state,
    )


def test_scene_revision_preserves_parent_and_explicit_field_states() -> None:
    character = _character_revision()
    revision = _scene_revision(
        character,
        parent_scene_id="scene-parent",
        location="Forest",
        location_state=SceneFieldState.REPLACE,
        mood_state=SceneFieldState.CLEAR,
    )

    payload = revision.to_dict()

    assert payload["parent_scene_id"] == "scene-parent"
    assert payload["location_state"] == "replace"
    assert payload["mood_state"] == "clear"


def test_scene_revision_digest_distinguishes_clear_from_inherit() -> None:
    character = _character_revision()
    inherited = _scene_revision(
        character,
        parent_scene_id="scene-parent",
        activity_state=SceneFieldState.INHERIT,
    )
    cleared = _scene_revision(
        character,
        parent_scene_id="scene-parent",
        activity_state=SceneFieldState.CLEAR,
    )

    assert inherited.snapshot_digest != cleared.snapshot_digest


@pytest.mark.parametrize(
    ("state", "activity"),
    [
        ("unsupported", None),
        (SceneFieldState.REPLACE, None),
        (SceneFieldState.INHERIT, "walking"),
    ],
)
def test_scene_revision_rejects_inconsistent_field_state(
    state: str | SceneFieldState, activity: str | None
) -> None:
    character = _character_revision()
    binding = _scene_revision(character).character_binding

    with pytest.raises(ValueError, match="activity"):
        scene_revision_digest(
            project_id=PROJECT_ID,
            scene_id="scene-1",
            character_binding=binding,
            activity=activity,
            location=None,
            camera=None,
            lighting=None,
            mood=None,
            activity_state=state,
        )


def test_scene_revision_allows_all_five_descriptors_to_be_absent() -> None:
    character = _character_revision()
    revision = _scene_revision(character)

    assert revision.character_binding.revision_id == character.revision_id
    assert revision.activity is None
    assert revision.location is None
    assert revision.camera is None
    assert revision.lighting is None
    assert revision.mood is None
    assert compile_scene_prompt(character, revision) == ""


def test_scene_revision_digest_covers_the_pinned_character_and_descriptors() -> None:
    character = _character_revision()
    first = _scene_revision(character, activity="walking")

    assert first.snapshot_digest == scene_revision_digest(
        project_id=PROJECT_ID,
        scene_id="scene-1",
        character_binding=first.character_binding,
        activity="walking",
        location=None,
        camera=None,
        lighting=None,
        mood=None,
    )
    assert first.snapshot_digest != scene_revision_digest(
        project_id=PROJECT_ID,
        scene_id="scene-1",
        character_binding=first.character_binding,
        activity="running",
        location=None,
        camera=None,
        lighting=None,
        mood=None,
    )


def test_compiler_uses_character_attributes_then_scene_fields_in_fixed_order() -> None:
    character = _character_revision(
        (CharacterAttribute("species", "fox"), CharacterAttribute("coat", "copper"))
    )
    revision = _scene_revision(
        character,
        activity="reading",
        location="old library",
        camera="wide shot",
        lighting="window light",
        mood="quiet",
    )

    assert compile_scene_prompt(character, revision) == (
        "Character: species — fox; coat — copper\n"
        "Activity: reading\n"
        "Location: old library\n"
        "Camera: wide shot\n"
        "Lighting: window light\n"
        "Mood: quiet"
    )


def test_compiler_rejects_a_character_revision_outside_the_saved_binding() -> None:
    character = _character_revision()
    revision = _scene_revision(character)
    other = CharacterRevision(
        revision_id="character-revision-2",
        character_id=character.character_id,
        revision_number=2,
        predecessor_revision_id=character.revision_id,
        creation_project_id=PROJECT_ID,
        created_at=CREATED_AT,
        attributes=(),
        references=(),
        snapshot_digest="c" * 64,
        operation_key="character-revise-2",
        operation_kind="revise",
        mutation_request_digest="e" * 64,
    )

    with pytest.raises(ValueError, match="does not match"):
        compile_scene_prompt(other, revision)


def test_compiler_accepts_a_shared_character_revision_in_an_associated_project() -> None:
    character = _character_revision((CharacterAttribute("species", "fox"),))
    revision = _scene_revision(
        character, project_id=OTHER_PROJECT_ID, activity="walking"
    )
    assert compile_scene_prompt(character, revision) == (
        "Character: species — fox\nActivity: walking"
    )


@pytest.mark.parametrize(
    ("case", "attributes", "fields", "expected", "accepted"),
    [
        ("A", (), {"activity": "Standing"}, "Activity: Standing", True),
        ("B", (CharacterAttribute("Hair", "Short curls"),), {}, "Character: Hair — Short curls", False),
        ("C", (), {"activity": "Standing", "location": "Train station"}, "Activity: Standing\nLocation: Train station", False),
        ("D", (), {"activity": "a" * 502}, "Activity: " + "a" * 502, True),
        ("E", (), {"activity": "a" * 503}, "Activity: " + "a" * 503, False),
        ("F", (), {}, "", False),
        ("G", (), {"activity": "A<B"}, "Activity: A<B", False),
        ("H", (), {"activity": "A>B"}, "Activity: A>B", False),
        ("I", (), {"activity": "Café"}, "Activity: Café", False),
        ("J", (), {"activity": "Wait\nhere"}, "Activity: Wait\nhere", False),
    ],
)
def test_scene_metal_compiled_prompt(case, attributes, fields, expected, accepted) -> None:
    character = _character_revision(attributes)
    revision = _scene_revision(character, **fields)

    compiled = compile_scene_prompt(character, revision)

    assert compiled == expected
    assert len(compiled.encode("utf-8")) == len(expected.encode("utf-8"))
    if case == "B":
        authored = "".join(attribute.key + attribute.value for attribute in attributes)
        assert authored.isascii() and all(character in string.printable for character in authored)
        assert "<" not in authored and ">" not in authored and "\n" not in authored
        assert compiled.count("—") == 1 and compiled.count("\n") == 0
        assert "U+2014" in [f"U+{ord(char):04X}" for char in compiled]
    if case == "C":
        authored = "StandingTrain station"
        assert authored.isascii() and all(character in string.printable for character in authored)
        assert "<" not in authored and ">" not in authored
        assert compiled.count("\n") == 1 and "—" not in compiled
        assert "U+000A" in [f"U+{ord(char):04X}" for char in compiled]

    try:
        validate_metal_inputs(
            prompt=compiled, width=512, height=512, reference_roles=("reference",)
        )
    except BackendPreparationError as error:
        assert not accepted, case
        assert error.code == "operation_unsupported"
        assert "printable ASCII" in str(error)
    else:
        assert accepted, case


def test_scene_identity_has_a_stable_project_and_revision_head() -> None:
    scene = Scene("scene-1", PROJECT_ID, CREATED_AT, "scene-revision-1")

    assert scene.to_dict() == {
        "scene_id": "scene-1",
        "project_id": PROJECT_ID,
        "created_at": CREATED_AT,
        "current_revision_id": "scene-revision-1",
    }


def test_scene_revision_rejects_blank_optional_text() -> None:
    character = _character_revision()

    with pytest.raises(ValueError, match="activity"):
        _scene_revision(character, activity=" \t ")
