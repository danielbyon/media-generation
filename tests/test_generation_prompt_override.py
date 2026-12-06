from __future__ import annotations

import hashlib
import json

import pytest

from media_generation.domain import GenerationRequest, InputValidationError
from media_generation.errors import IdempotencyConflictError
from media_generation.service import GenerationService


def test_requests_without_override_keep_the_legacy_canonical_payload() -> None:
    request = GenerationRequest("A copper fox", seed=73, width=12, height=9)

    expected = (
        '{"height":9,"output_slot":"primary","prompt":"A copper fox",'
        '"reference_ids":[],"seed":73,"width":12}'
    )
    assert request.canonical_json() == expected
    assert request.digest() == hashlib.sha256(expected.encode("utf-8")).hexdigest()
    assert "prompt_override" not in request.to_dict()


def test_override_is_preserved_exactly_through_canonical_round_trip() -> None:
    override = "  Café 雪\r\nsecond line\n  final line  "
    request = GenerationRequest(
        "Compiled structured prompt",
        prompt_override=override,
    )

    assert request.prompt == "Compiled structured prompt"
    assert request.prompt_override == override
    assert request.effective_prompt == override
    decoded = json.loads(request.canonical_json())
    assert decoded["prompt_override"] == override
    assert GenerationRequest.from_dict(decoded) == request


def test_empty_compiled_prompt_is_valid_when_exact_override_is_nonblank() -> None:
    override = "  exact prompt\n"

    request = GenerationRequest("", prompt_override=override)

    assert request.prompt == ""
    assert request.effective_prompt == override


@pytest.mark.parametrize("override", ["", " \t\r\n "])
def test_blank_prompt_override_is_rejected_without_rewriting_it(override: str) -> None:
    with pytest.raises(InputValidationError, match="prompt_override"):
        GenerationRequest("Compiled prompt", prompt_override=override)


def test_nul_prompt_override_is_rejected() -> None:
    with pytest.raises(InputValidationError, match="NUL"):
        GenerationRequest("Compiled prompt", prompt_override="valid\x00invalid")


def test_empty_compiled_prompt_without_override_is_rejected() -> None:
    with pytest.raises(InputValidationError, match="prompt"):
        GenerationRequest("")


def test_effective_prompt_is_persisted_and_bound_to_request_idempotency(tmp_path) -> None:
    service = GenerationService(tmp_path / "studio.sqlite3", tmp_path / "images")
    override = "  exact override\r\nsecond line  "
    request = GenerationRequest("Compiled prompt", prompt_override=override)

    first = service.enqueue("prompt-operation", request)

    job = service._store.get_job(first.job_id)
    record = service._store.get_request(first.request_id)
    assert job.resolved_prompt == override
    assert record.request.prompt == "Compiled prompt"
    assert record.request.prompt_override == override
    replay = service.enqueue("prompt-operation", request)
    assert replay.job_id == first.job_id

    changed = GenerationRequest("Compiled prompt", prompt_override="different")
    with pytest.raises(IdempotencyConflictError):
        service.enqueue("prompt-operation", changed)


def test_metal_admission_checks_the_effective_prompt(tmp_path) -> None:
    service = GenerationService(tmp_path / "studio.sqlite3", tmp_path / "images")
    observed: list[str] = []
    service._uses_metal = lambda: True
    service._verify_metal_inputs = lambda prompt, *_args: observed.append(prompt)
    service._verify_metal_demand = lambda *_args: None

    service.enqueue(
        "metal-prompt-operation",
        GenerationRequest("compiled prompt", prompt_override="exact override"),
    )

    assert observed == ["exact override"]
