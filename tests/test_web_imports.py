"""Project-scoped reference uploads use the durable artifact publisher."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image

from media_generation.domain import ImportedArtifact, Project
from media_generation.errors import (
    InputValidationError,
    PublicationError,
    RecordNotFoundError,
    ReferenceImportConflictError,
)
from media_generation.service import GenerationService


def _png_bytes(color: tuple[int, int, int]) -> bytes:
    output = BytesIO()
    Image.new("RGB", (4, 3), color).save(output, format="PNG")
    return output.getvalue()


def _service(tmp_path: Path) -> GenerationService:
    service = GenerationService(tmp_path / "app.sqlite3", tmp_path / "media")
    service._store.create_project(
        Project(
            "proj_0123456789abcdef0123456789abcdef",
            "Reference board",
            "2026-12-03T12:00:00+00:00",
        )
    )
    return service


def test_reference_import_uses_durable_publisher_and_project_association(
    tmp_path: Path,
) -> None:
    service = _service(tmp_path)
    content = _png_bytes((12, 34, 56))

    result = service.import_project_reference(
        "proj_0123456789abcdef0123456789abcdef",
        "123e4567-e89b-42d3-a456-426614174000",
        BytesIO(content),
    )

    assert result.state == "committed"
    assert isinstance(result.artifact, ImportedArtifact)
    assert result.artifact.sha256 == sha256(content).hexdigest()
    assert service._store.project_reference_artifacts(
        "proj_0123456789abcdef0123456789abcdef"
    ) == [result.artifact]
    journal = service._store.project_reference_import(
        "proj_0123456789abcdef0123456789abcdef",
        "123e4567-e89b-42d3-a456-426614174000",
    )
    assert journal["state"] == "committed"
    assert journal["request_sha256"] == sha256(content).hexdigest()
    assert Path(result.artifact.path).parent == service.output_directory
    assert not list(service.output_directory.glob("*.stage"))


def test_reference_import_retries_are_bound_to_operation_and_content(
    tmp_path: Path,
) -> None:
    service = _service(tmp_path)
    project_id = "proj_0123456789abcdef0123456789abcdef"
    operation_id = "123e4567-e89b-42d3-a456-426614174000"
    content = _png_bytes((80, 90, 100))

    first = service.import_project_reference(project_id, operation_id, BytesIO(content))
    retry = service.import_project_reference(project_id, operation_id, BytesIO(content))

    assert retry == first
    assert service.import_project_reference(
        project_id,
        "123e4567-e89b-42d3-a456-426614174001",
        BytesIO(content),
    ).artifact.artifact_id != first.artifact.artifact_id
    with pytest.raises(ReferenceImportConflictError):
        service.import_project_reference(
            project_id, operation_id, BytesIO(_png_bytes((101, 102, 103)))
        )


def test_concurrent_reference_imports_with_same_operation_publish_once(
    tmp_path: Path,
) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    project_id = "proj_0123456789abcdef0123456789abcdef"
    operation_id = "123e4567-e89b-42d3-a456-426614174007"
    content = _png_bytes((81, 91, 101))
    service = _service(tmp_path)
    service.output_directory.mkdir(parents=True, exist_ok=True)
    assert service.reconcile()["status"] == "complete"
    start_import = Barrier(2)

    def import_reference(_: int):
        start_import.wait(timeout=5)
        return service.import_project_reference(
            project_id, operation_id, BytesIO(content)
        )

    with ThreadPoolExecutor(max_workers=2) as workers:
        results = list(workers.map(import_reference, range(2)))

    assert results[0] == results[1]
    assert results[0].state == "committed"
    for result in results:
        assert result.operation_id == operation_id
    final = service.get_project_reference_import(project_id, operation_id)
    assert final.state == "committed"
    artifacts = service._store.project_reference_artifacts(project_id)
    assert artifacts == [final.artifact]
    assert len(list(service.output_directory.glob("*.png"))) == 1


def test_distinct_import_waits_for_unresolved_publication_reconciliation(
    tmp_path: Path,
) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event, Lock

    project_id = "proj_0123456789abcdef0123456789abcdef"
    first_operation_id = "123e4567-e89b-42d3-a456-426614174010"
    second_operation_id = "123e4567-e89b-42d3-a456-426614174011"
    first_ready = Event()
    release_first = Event()
    second_waiting_for_admission = Event()
    ready_count = 0
    ready_count_lock = Lock()

    def interrupt_after_ready(checkpoint: str) -> None:
        nonlocal ready_count
        if checkpoint != "ready_committed":
            return
        with ready_count_lock:
            ready_count += 1
            first_publication = ready_count == 1
        if first_publication:
            first_ready.set()
            if not release_first.wait(timeout=10):
                raise TimeoutError("test did not release the ready publication")
            raise RuntimeError("simulated lost response")

    service = GenerationService(
        tmp_path / "app.sqlite3",
        tmp_path / "media",
        publication_checkpoint=interrupt_after_ready,
    )
    service._store.create_project(
        Project(project_id, "Reference board", "2026-12-03T12:00:00+00:00")
    )

    class AdmissionLockProbe:
        def __init__(self) -> None:
            self.lock = Lock()
            self.entries_lock = Lock()
            self.entries = 0
            self.second_was_blocked = False

        def __enter__(self):
            with self.entries_lock:
                self.entries += 1
                second_entry = self.entries == 2
            if second_entry:
                acquired = self.lock.acquire(blocking=False)
                self.second_was_blocked = not acquired
                second_waiting_for_admission.set()
                if not acquired:
                    self.lock.acquire()
            else:
                self.lock.acquire()
            return self

        def __exit__(self, *_: object) -> None:
            self.lock.release()

    admission_lock_probe = AdmissionLockProbe()
    service._project_reference_import_lock = admission_lock_probe

    with ThreadPoolExecutor(max_workers=2) as workers:
        first = workers.submit(
            service.import_project_reference,
            project_id,
            first_operation_id,
            BytesIO(_png_bytes((30, 40, 50))),
        )
        assert first_ready.wait(timeout=5)
        second = workers.submit(
            service.import_project_reference,
            project_id,
            second_operation_id,
            BytesIO(_png_bytes((31, 41, 51))),
        )
        try:
            assert second_waiting_for_admission.wait(timeout=5)
            assert admission_lock_probe.second_was_blocked
            assert service._store.project_reference_import(
                project_id, second_operation_id
            ) is None
        finally:
            release_first.set()

        first_result = first.result(timeout=10)
        assert first_result.state == "unresolved"
        with pytest.raises(PublicationError, match="paused until recovery"):
            second.result(timeout=10)

    assert service._store.project_reference_import(project_id, second_operation_id) is None
    assert service._store.project_reference_artifacts(project_id) == []
    assert service.project_reference_imports_blocked is True

    report = service.reconcile()
    assert report["status"] == "complete"
    recovered = service.get_project_reference_import(project_id, first_operation_id)
    assert recovered.state == "committed"
    assert service._store.project_reference_artifacts(project_id) == [recovered.artifact]

    second_result = service.import_project_reference(
        project_id,
        second_operation_id,
        BytesIO(_png_bytes((31, 41, 51))),
    )
    assert second_result.state == "committed"
    assert second_result.artifact.artifact_id != recovered.artifact.artifact_id
    assert len(service._store.artifacts()) == 2
    assert service._store.project_reference_artifacts(project_id) == [
        recovered.artifact,
        second_result.artifact,
    ]


def test_invalid_reference_bytes_keep_a_terminal_operation_record(
    tmp_path: Path,
) -> None:
    service = _service(tmp_path)
    project_id = "proj_0123456789abcdef0123456789abcdef"
    operation_id = "123e4567-e89b-42d3-a456-426614174002"
    content = b"not an image"

    with pytest.raises(InputValidationError):
        service.import_project_reference(project_id, operation_id, BytesIO(content))

    journal = service._store.project_reference_import(project_id, operation_id)
    assert journal["state"] == "abandoned"
    assert journal["request_sha256"] == sha256(content).hexdigest()
    assert service.get_project_reference_import(project_id, operation_id).state == "abandoned"


def test_ready_reference_publication_reconciles_with_project_identity(
    tmp_path: Path,
) -> None:
    project_id = "proj_0123456789abcdef0123456789abcdef"
    operation_id = "123e4567-e89b-42d3-a456-426614174005"
    interrupt_first_publication = True

    def interrupt_after_ready(checkpoint: str) -> None:
        nonlocal interrupt_first_publication
        if checkpoint == "ready_committed" and interrupt_first_publication:
            interrupt_first_publication = False
            raise RuntimeError("simulated lost response")

    service = GenerationService(
        tmp_path / "app.sqlite3",
        tmp_path / "media",
        publication_checkpoint=interrupt_after_ready,
    )
    service._store.create_project(
        Project(project_id, "Reference board", "2026-12-03T12:00:00+00:00")
    )
    unresolved = service.import_project_reference(
        project_id, operation_id, BytesIO(_png_bytes((20, 30, 40)))
    )
    assert unresolved.state == "unresolved"
    assert service.get_project_reference_import(project_id, operation_id).state == "unresolved"
    assert service.project_reference_imports_blocked is True
    next_operation_id = "123e4567-e89b-42d3-a456-426614174006"
    with pytest.raises(PublicationError, match="paused until recovery"):
        service.import_project_reference(
            project_id, next_operation_id, BytesIO(_png_bytes((21, 31, 41)))
        )
    assert service._store.project_reference_import(project_id, next_operation_id) is None

    report = service.recover()

    assert report["status"] == "complete"
    assert report["publications"]["status"] == "complete"
    assert service.project_reference_imports_blocked is False
    result = service.get_project_reference_import(project_id, operation_id)
    assert result.state == "committed"
    assert service._store.project_reference_artifacts(project_id) == [result.artifact]
    subsequent = service.import_project_reference(
        project_id, next_operation_id, BytesIO(_png_bytes((21, 31, 41)))
    )
    assert subsequent.state == "committed"


@pytest.mark.parametrize(
    ("checkpoint_name", "expected_state"),
    [("before_validation", "abandoned"), ("ready_committed", "committed")],
)
def test_reference_import_process_interruption_recovers_publication_state(
    tmp_path: Path, checkpoint_name: str, expected_state: str
) -> None:
    import base64
    import os
    import subprocess
    import sys

    project_id = "proj_0123456789abcdef0123456789abcdef"
    operation_id = (
        "123e4567-e89b-42d3-a456-426614174008"
        if checkpoint_name == "before_validation"
        else "123e4567-e89b-42d3-a456-426614174009"
    )
    content = _png_bytes((22, 32, 42))
    service = _service(tmp_path)
    repository = Path(__file__).resolve().parents[1]
    environment = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(
            (str(repository / "src"), str(repository / "tests"))
        ),
    }
    child = r"""
import base64
import os
from io import BytesIO
from pathlib import Path
import sys
from media_generation.service import GenerationService

database, media, project_id, operation_id, encoded, checkpoint_name = sys.argv[1:]
def interrupt_at_checkpoint(name):
    if name == checkpoint_name:
        os._exit(73)
service = GenerationService(
    Path(database), Path(media), publication_checkpoint=interrupt_at_checkpoint
)
service.import_project_reference(
    project_id, operation_id, BytesIO(base64.b64decode(encoded))
)
"""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            child,
            str(tmp_path / "app.sqlite3"),
            str(tmp_path / "media"),
            project_id,
            operation_id,
            base64.b64encode(content).decode("ascii"),
            checkpoint_name,
        ],
        cwd=tmp_path,
        env=environment,
        timeout=10,
        check=False,
    )

    assert result.returncode == 73
    recovered = GenerationService(tmp_path / "app.sqlite3", tmp_path / "media")
    report = recovered.reconcile()

    assert report["status"] == "complete"
    assert not list(recovered.output_directory.glob("*.stage"))
    result = recovered.get_project_reference_import(project_id, operation_id)
    assert result.state == expected_state
    if expected_state == "abandoned":
        assert recovered._store.project_reference_artifacts(project_id) == []
        assert recovered.import_project_reference(
            project_id, operation_id, BytesIO(content)
        ).state == "abandoned"
    else:
        assert result.artifact is not None
        journal = recovered._store.project_reference_import(project_id, operation_id)
        assert journal["state"] == "committed"
        assert journal["artifact_id"] == result.artifact.artifact_id
        assert result.artifact.sha256 == sha256(content).hexdigest()
        assert recovered._store.project_reference_artifacts(project_id) == [result.artifact]
        assert recovered._store.artifacts() == [result.artifact]
        assert len(list(recovered.output_directory.glob("*.png"))) == 1
        retry = recovered.import_project_reference(
            project_id, operation_id, BytesIO(content)
        )
        assert retry == result
        assert recovered._store.artifacts() == [result.artifact]


def test_media_snapshot_requires_project_membership_and_returns_verified_bytes(
    tmp_path: Path,
) -> None:
    service = _service(tmp_path)
    project_id = "proj_0123456789abcdef0123456789abcdef"
    result = service.import_project_reference(
        project_id,
        "123e4567-e89b-42d3-a456-426614174003",
        BytesIO(_png_bytes((140, 150, 160))),
    )

    snapshot = service.get_project_reference_image(project_id, result.artifact.artifact_id)

    assert snapshot.data == _png_bytes((140, 150, 160))
    assert snapshot.media_type == "image/png"
    assert snapshot.sha256 == result.artifact.sha256
    other = Project(
        "proj_1123456789abcdef0123456789abcdef",
        "Other project",
        "2026-12-03T12:00:00+00:00",
    )
    service._store.create_project(other)
    with pytest.raises(RecordNotFoundError):
        service.get_project_reference_image(other.project_id, result.artifact.artifact_id)


def test_media_snapshot_rejects_replaced_symlink(tmp_path: Path) -> None:
    service = _service(tmp_path)
    result = service.import_project_reference(
        "proj_0123456789abcdef0123456789abcdef",
        "123e4567-e89b-42d3-a456-426614174004",
        BytesIO(_png_bytes((170, 180, 190))),
    )
    image_path = Path(result.artifact.path)
    image_path.unlink()
    image_path.symlink_to(tmp_path / "outside.png")
    (tmp_path / "outside.png").write_bytes(_png_bytes((1, 2, 3)))

    with pytest.raises((OSError, PublicationError)):
        service.get_project_reference_image(
            "proj_0123456789abcdef0123456789abcdef", result.artifact.artifact_id
        )


@pytest.mark.parametrize(
    ("damage", "expected_error"),
    [
        ("missing", FileNotFoundError),
        ("corrupt", InputValidationError),
        ("replaced", PublicationError),
    ],
)
def test_media_snapshot_rejects_missing_corrupt_or_replaced_file(
    tmp_path: Path,
    damage: str,
    expected_error: type[Exception],
) -> None:
    service = _service(tmp_path)
    project_id = "proj_0123456789abcdef0123456789abcdef"
    result = service.import_project_reference(
        project_id,
        "123e4567-e89b-42d3-a456-426614174009",
        BytesIO(_png_bytes((180, 190, 200))),
    )
    image_path = Path(result.artifact.path)

    if damage == "missing":
        image_path.unlink()
    elif damage == "corrupt":
        image_path.write_bytes(b"corrupt replacement content")
    else:
        preserved = image_path.with_suffix(".preserved")
        image_path.rename(preserved)
        image_path.write_bytes(_png_bytes((180, 190, 200)))

    with pytest.raises(expected_error):
        service.get_project_reference_image(project_id, result.artifact.artifact_id)
