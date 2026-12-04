"""CLI setup keeps web passwords off arguments and binds the server locally."""

from pathlib import Path

from media_generation.cli import build_parser, main


def _protected_args(root: Path) -> list[str]:
    return [
        "--protected-qualification-db",
        str(root / "qualified.sqlite3"),
        "--protected-qualification-media-dir",
        str(root / "qualification-media"),
        "--protected-qualification-evidence-dir",
        str(root / "qualification-evidence"),
    ]


def test_password_command_has_no_password_argument() -> None:
    options = build_parser().parse_args(
        ["web-password", "--db", "studio.sqlite3", *_protected_args(Path("/tmp/qualification"))]
    )

    assert options.command == "web-password"
    assert not hasattr(options, "password")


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
            "--host",
            "0.0.0.0",
        ]
    )

    assert result == 2
    assert not database.parent.exists()
    assert '"validation_error"' in capsys.readouterr().err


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
            "--public-origin",
            "https://studio.example.test",
        ]
    )

    assert result == 2
    assert not (tmp_path / "application").exists()
    assert "--trusted-proxy-ip" in capsys.readouterr().err
