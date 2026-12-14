"""CLI setup keeps web passwords off arguments and binds the server locally."""

import json
from pathlib import Path
import pytest
from types import SimpleNamespace

import media_generation.cli as cli
import media_generation.web as web
from media_generation.cli import (
    _validate_web_runtime_configuration,
    build_parser,
    main,
)
from media_generation.errors import BackendPreparationError, InputValidationError
from media_generation.engine import StableDiffusionCppAdapter


def _protected_args(root: Path) -> list[str]:
    return [
        "--protected-qualification-db",
        str(root / "qualified.sqlite3"),
        "--protected-qualification-media-dir",
        str(root / "qualification-media"),
        "--protected-qualification-evidence-dir",
        str(root / "qualification-evidence"),
    ]


def _qualified_runtime_args(root: Path) -> list[str]:
    return [
        "--engine-candidate",
        str(root / "candidate.json"),
        "--engine-trusted-evidence",
        str(root / "trusted-evidence.json"),
        "--inventory-report",
        str(root / "inventory.json"),
        "--admission-policy",
        str(root / "admission-policy.json"),
        "--workload-demand",
        str(root / "workload-demand.json"),
    ]


def test_password_command_has_no_password_argument() -> None:
    options = build_parser().parse_args(
        ["web-password", "--db", "studio.sqlite3", *_protected_args(Path("/tmp/qualification"))]
    )

    assert options.command == "web-password"
    assert not hasattr(options, "password")


def test_web_command_requires_explicit_qualified_runtime_and_capacity_inputs(
    tmp_path: Path,
) -> None:
    with pytest.raises(SystemExit) as error:
        build_parser().parse_args(
            [
                "web",
                "--db",
                str(tmp_path / "application" / "studio.sqlite3"),
                "--media-dir",
                str(tmp_path / "media"),
                "--staging-dir",
                str(tmp_path / "staging"),
                *_protected_args(tmp_path / "qualification"),
            ]
        )

    assert error.value.code == 2


def test_web_profile_accepts_only_the_pinned_runtime_and_memory_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gib = 1024**3
    configuration = {
        "candidate_id": "sha256:0a920a21d0faa744916ee0b49f8e1b2aff969c076c326c12e8efd2a4d6f578d6",
        "engine": {
            "version": "master-1171-f93d45b",
            "build": "macos-arm64-relwithdebinfo-metal-embedded",
            "executable_sha256": "694e844f296c00bd867c97d540b7f7fd49009f094d27e232ec9e3e226c267c58",
        },
        "recipe": {"id": "qwen-image-edit-2511-recipe"},
    }
    adapter = SimpleNamespace(
        adapter_id=StableDiffusionCppAdapter.adapter_id,
        is_metal=True,
        configuration=configuration,
    )
    profile = SimpleNamespace(
        origin="local_host",
        apex_qualification="unverified",
        apex_evidence=False,
        status="ready",
        topology="unified_shared",
        pools=(SimpleNamespace(id="system_ram", headroom_bytes=8 * gib),),
    )
    demand = SimpleNamespace(
        kind="image",
        memory_status="known",
        system_ram_bytes=112 * gib,
        accelerator_memory_bytes=0,
        accelerator_pool_id=None,
        context=SimpleNamespace(status="known", value=2048),
        offload=SimpleNamespace(status="known", value="none"),
        residency=SimpleNamespace(status="known", value="transient"),
    )

    _validate_web_runtime_configuration(adapter, profile, demand)

    profile.origin = "synthetic_replay"
    with pytest.raises(InputValidationError, match="local-host"):
        _validate_web_runtime_configuration(adapter, profile, demand)
    profile.origin = "local_host"

    adapter.configuration = {**configuration, "candidate_id": "sha256:wrong"}
    with pytest.raises(InputValidationError, match="qualified candidate"):
        _validate_web_runtime_configuration(adapter, profile, demand)
    adapter.configuration = configuration
    demand.system_ram_bytes = 111 * gib
    with pytest.raises(InputValidationError, match="112 GiB"):
        _validate_web_runtime_configuration(adapter, profile, demand)
    demand.system_ram_bytes = 112 * gib
    profile.pools = (SimpleNamespace(id="system_ram", headroom_bytes=7 * gib),)
    with pytest.raises(InputValidationError, match="8 GiB"):
        _validate_web_runtime_configuration(adapter, profile, demand)
    profile.pools = (SimpleNamespace(id="system_ram", headroom_bytes=8 * gib),)

    with pytest.raises(InputValidationError, match="admission profile"):
        _validate_web_runtime_configuration(adapter, None, demand)

    def reject_metal_demand(*_arguments: object) -> None:
        raise BackendPreparationError("admission_mismatch", "synthetic mismatch")

    monkeypatch.setattr(
        cli.GenerationService, "_verify_metal_demand", reject_metal_demand
    )
    with pytest.raises(InputValidationError, match="do not match"):
        _validate_web_runtime_configuration(adapter, profile, demand)


def test_web_command_rejects_non_loopback_bind_before_creating_storage(
    tmp_path: Path,
    capsys,
) -> None:
    database = tmp_path / "application" / "studio.sqlite3"

    result = main(
        [
            "web",
            "--db",
            str(database),
            "--media-dir",
            str(tmp_path / "media"),
            "--staging-dir",
            str(tmp_path / "staging"),
            *_protected_args(tmp_path / "qualification"),
            *_qualified_runtime_args(tmp_path / "profile"),
            "--host",
            "0.0.0.0",
        ]
    )

    assert result == 2
    assert not database.parent.exists()
    assert '"validation_error"' in capsys.readouterr().err


def test_web_command_reports_backend_preparation_code_as_detail(
    tmp_path: Path,
    capsys,
    monkeypatch,
) -> None:
    def reject_web_start(_options: object) -> int:
        raise BackendPreparationError("admission_mismatch", "admission was rejected")

    monkeypatch.setattr(cli, "_run_web", reject_web_start)
    result = main(
        [
            "web",
            "--db",
            str(tmp_path / "application" / "studio.sqlite3"),
            "--media-dir",
            str(tmp_path / "media"),
            "--staging-dir",
            str(tmp_path / "staging"),
            *_protected_args(tmp_path / "qualification"),
            *_qualified_runtime_args(tmp_path / "profile"),
        ]
    )

    assert result == 1
    assert json.loads(capsys.readouterr().err) == {
        "error": {
            "backend_code": "admission_mismatch",
            "code": "backend_preparation_failed",
            "message": "admission was rejected",
        }
    }


def test_https_public_origin_requires_an_explicit_proxy_address(
    tmp_path: Path,
    capsys,
) -> None:
    result = main(
        [
            "web",
            "--db",
            str(tmp_path / "application" / "studio.sqlite3"),
            "--media-dir",
            str(tmp_path / "media"),
            "--staging-dir",
            str(tmp_path / "staging"),
            *_protected_args(tmp_path / "qualification"),
            *_qualified_runtime_args(tmp_path / "profile"),
            "--public-origin",
            "https://studio.example.test",
        ]
    )

    assert result == 2
    assert not (tmp_path / "application").exists()
    assert "--trusted-proxy-ip" in capsys.readouterr().err


@pytest.mark.parametrize("qualified", [True, False], ids=["qualified", "wrong-adapter"])
def test_run_web_verifies_the_adapter_before_starting_uvicorn(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, qualified: bool
) -> None:
    import uvicorn

    calls: list[object] = []

    class QualifiedAdapter:
        def verify_candidate_binding(self) -> None:
            calls.append("candidate-verified")

    adapter = QualifiedAdapter() if qualified else object()
    marker = object()
    monkeypatch.setattr(cli, "StableDiffusionCppAdapter", QualifiedAdapter)
    monkeypatch.setattr(cli, "_engine_adapter", lambda *_args: adapter)
    monkeypatch.setattr(cli, "_admission_inputs", lambda _options: (marker, marker))
    monkeypatch.setattr(
        cli,
        "_validate_web_runtime_configuration",
        lambda *_args: calls.append("profile-validated"),
    )
    monkeypatch.setattr(cli, "_protected_qualification_paths", lambda _options: marker)
    monkeypatch.setattr(
        web,
        "prepare_web_storage_paths",
        lambda *_args, **_kwargs: calls.append("storage-prepared")
        or (marker, marker, marker),
    )
    monkeypatch.setattr(web, "WebSettings", lambda **values: values)
    monkeypatch.setattr(
        web,
        "create_app",
        lambda settings, **values: calls.append(("app-created", settings, values))
        or marker,
    )
    monkeypatch.setattr(
        uvicorn,
        "run",
        lambda app, **values: calls.append(("uvicorn", app, values)),
    )
    options = SimpleNamespace(
        host="127.0.0.1",
        port=8765,
        public_origin=None,
        trusted_proxy_ip=[],
        character_analysis_runtime_config=None,
        character_analysis_runtime_qualification=None,
        character_analysis_candidate=None,
        character_analysis_trusted_evidence=None,
        character_analysis_workload_demands=None,
        db=tmp_path / "studio.sqlite3",
        media_dir=tmp_path / "media",
        staging_dir=tmp_path / "staging",
    )

    if not qualified:
        with pytest.raises(InputValidationError, match="qualified stable-diffusion.cpp"):
            cli._run_web(options)
        assert calls == ["profile-validated"]
        return

    assert cli._run_web(options) == 0
    assert calls[0:2] == ["profile-validated", "candidate-verified"]
    assert calls[2] == "storage-prepared"
    assert calls[3][0] == "app-created"
    assert calls[4][0] == "uvicorn"
    assert calls[4][2]["workers"] == 1


def _configured_analysis_options(tmp_path: Path) -> SimpleNamespace:
    qualification = tmp_path / "qualification"
    qualification.mkdir()
    (qualification / "qualified.sqlite3").touch(mode=0o600)
    for name in ("qualification-media", "qualification-evidence"):
        (qualification / name).mkdir(mode=0o700)
    application = tmp_path / "application"
    return SimpleNamespace(
        host="127.0.0.1",
        port=8765,
        public_origin=None,
        trusted_proxy_ip=[],
        character_analysis_runtime_config=tmp_path / "runtime.json",
        character_analysis_runtime_qualification=tmp_path / "qualification.json",
        character_analysis_candidate=tmp_path / "candidate.json",
        character_analysis_trusted_evidence=tmp_path / "trusted-evidence.json",
        character_analysis_workload_demands=tmp_path / "demands.json",
        db=application / "studio.sqlite3",
        media_dir=application / "media",
        staging_dir=application / "staging",
        protected_qualification_db=qualification / "qualified.sqlite3",
        protected_qualification_media_dir=qualification / "qualification-media",
        protected_qualification_evidence_dir=qualification / "qualification-evidence",
    )


def _stub_configured_analysis_startup(
    monkeypatch: pytest.MonkeyPatch,
    *,
    service_factory,
) -> None:
    import uvicorn

    import media_generation.inference_service as inference_service_module
    from media_generation import candidate
    from media_generation.inference import InferenceKind

    class QualifiedAdapter:
        def verify_candidate_binding(self) -> None:
            return None

    monkeypatch.setattr(cli, "StableDiffusionCppAdapter", QualifiedAdapter)
    monkeypatch.setattr(cli, "_engine_adapter", lambda *_args: QualifiedAdapter())
    monkeypatch.setattr(cli, "_admission_inputs", lambda _options: (object(), object()))
    monkeypatch.setattr(cli, "_validate_web_runtime_configuration", lambda *_args: None)
    monkeypatch.setattr(cli, "_load_llama_cpp_configuration", lambda _path: object())
    monkeypatch.setattr(
        cli,
        "_load_runtime_qualifications",
        lambda _path: {InferenceKind.VISION: object()},
    )
    monkeypatch.setattr(
        cli,
        "_load_inference_workload_demands",
        lambda _path: {InferenceKind.VISION: object()},
    )
    monkeypatch.setattr(candidate, "parse_trusted_evidence", lambda _path: object())
    monkeypatch.setattr(inference_service_module, "InferenceService", service_factory)
    monkeypatch.setattr(web, "create_app", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(uvicorn, "run", lambda *_args, **_kwargs: None)


def test_configured_analysis_prepares_fresh_private_storage_before_service_creation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    options = _configured_analysis_options(tmp_path)
    created: list[object] = []

    def create_inference_service(**values: object) -> SimpleNamespace:
        database = Path(values["database_path"])
        staging = Path(values["output_directory"])
        assert database.is_file()
        assert database.stat().st_mode & 0o777 == 0o600
        assert staging.is_dir()
        assert staging.stat().st_mode & 0o777 == 0o700
        created.append(values)
        return SimpleNamespace(
            database_path=database.resolve(), output_directory=staging.resolve()
        )

    _stub_configured_analysis_startup(
        monkeypatch, service_factory=create_inference_service
    )

    assert cli._run_web(options) == 0
    assert len(created) == 1
    assert options.media_dir.is_dir()
    assert options.media_dir.stat().st_mode & 0o777 == 0o700


@pytest.mark.parametrize("conflict", ["protected", "application-overlap"])
def test_configured_analysis_rejects_unsafe_paths_before_storage_mutation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, conflict: str
) -> None:
    options = _configured_analysis_options(tmp_path)
    if conflict == "protected":
        options.media_dir = options.protected_qualification_media_dir
    else:
        options.staging_dir = options.media_dir / "nested-staging"
    created: list[object] = []

    _stub_configured_analysis_startup(
        monkeypatch,
        service_factory=lambda **values: created.append(values) or object(),
    )

    with pytest.raises(ValueError, match="overlap"):
        cli._run_web(options)
    assert created == []
    assert not (tmp_path / "application").exists()
