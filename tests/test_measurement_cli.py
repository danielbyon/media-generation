from __future__ import annotations

from media_generation.cli import build_parser


def test_measurement_commands_are_explicit_opt_in_surfaces() -> None:
    parser = build_parser()
    common = [
        "--run-data-dir",
        "/tmp/runs",
        "--db",
        "/tmp/jobs.sqlite",
        "--output-dir",
        "/tmp/artifacts",
        "--inventory-report",
        "/tmp/inventory.json",
        "--admission-policy",
        "/tmp/policy.json",
        "--engine-candidate",
        "/tmp/candidate.json",
    ]

    run = parser.parse_args(["measure", "run", "--plan", "/tmp/plan.json", *common])
    resume = parser.parse_args(["measure", "resume", "--run-id", "run-a", *common])
    continued_resume = parser.parse_args(
        [
            "measure",
            "resume",
            "--run-id",
            "run-a",
            "--continue-after-pilot",
            *common,
        ]
    )
    report = parser.parse_args(
        [
            "measure",
            "report",
            "--run-id",
            "run-a",
            "--run-data-dir",
            "/tmp/runs",
            "--db",
            "/tmp/jobs.sqlite",
            "--output-dir",
            "/tmp/artifacts",
        ]
    )
    submit = parser.parse_args(
        [
            "submit",
            "--db",
            "/tmp/jobs.sqlite",
            "--output-dir",
            "/tmp/artifacts",
            "--idempotency-key",
            "ordinary-job",
            "--request-json",
            '{"prompt":"test","seed":1,"width":512,"height":512}',
        ]
    )

    assert (run.command, run.measure_command) == ("measure", "run")
    assert (resume.command, resume.measure_command) == ("measure", "resume")
    assert resume.continue_after_pilot is False
    assert continued_resume.continue_after_pilot is True
    assert (report.command, report.measure_command) == ("measure", "report")
    assert not hasattr(submit, "attempt_budget_seconds")
    assert not hasattr(submit, "run_budget_seconds")
