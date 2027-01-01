"""Errors raised at the local generation service boundary."""


class GenerationError(Exception):
    """Base class for expected request and execution failures."""

    def __init__(self, message: str, *, safe_message: str | None = None) -> None:
        """Retain a local diagnostic while exposing a separate CLI-safe message."""
        super().__init__(message)
        self.safe_message = message if safe_message is None else safe_message


class InputValidationError(GenerationError):
    """The submitted request or idempotency key is malformed."""


class ScenePreviewStaleError(GenerationError):
    """The selected Scene ancestry changed after its preview was produced."""

    code = "scene_preview_stale"


class ScenePromptReviewStaleError(ScenePreviewStaleError):
    """The current Metal prompt no longer matches its reviewed binding."""

    code = "scene_prompt_review_stale"


class UnsupportedCapabilityError(GenerationError):
    """The selected adapter cannot provide a requested capability."""


class PrivacyComplianceError(GenerationError):
    """An adapter's effective configuration cannot be admitted for execution.

    A failure identifies a known prohibited setting. Strict admission also
    rejects unverified configuration because missing evidence is not a privacy
    pass. The attached result contains the versioned, redacted evidence operators
    need to diagnose the decision.
    """

    def __init__(self, result: object) -> None:
        status = getattr(result, "status", "unknown")
        status_value = getattr(status, "value", str(status))
        self.result = result
        super().__init__(
            f"adapter privacy configuration is {status_value}; "
            "configuration-only compliance did not admit this execution"
        )


class UnknownReferenceError(GenerationError):
    """A reference ID does not identify a persisted logical artifact."""


class IdempotencyConflictError(GenerationError):
    """An idempotency key is already bound to different request intent."""

    code = "scene_operation_conflict"


class BatchOperationDiscardedError(GenerationError):
    """A project-scoped batch key was fenced before its admission committed."""

    code = "generation_operation_discarded"


class ReferenceImportConflictError(GenerationError):
    """A Project reference operation ID was reused for different upload bytes."""

    def __init__(
        self,
        message: str = "reference import operation conflicts with stored content",
    ) -> None:
        super().__init__(message, safe_message="reference_import_conflict")


class ResourceBusyError(GenerationError):
    """The single local heavyweight resource is occupied by another attempt.

    The job identified by ``job_id`` remains durably admitted and can be
    inspected or executed later. Resource contention never grants a second
    execution authority.
    """

    def __init__(self, job_id: str, message: str = "local generation resource is busy") -> None:
        super().__init__(message)
        self.job_id = job_id


class RetryableGenerationError(GenerationError):
    """An adapter has identified a known, process-contained transient failure."""


class RecordNotFoundError(GenerationError):
    """A requested persisted record does not exist."""


class PublicationError(GenerationError):
    """Publication needs inspection or reconciliation before it can complete."""


class PublicationIncompleteError(PublicationError):
    """A generated publication is recoverable and its job is still running.

    The job ID identifies the durable execution to inspect. Recovery guidance
    applies to that execution without creating a new request or attempt.
    """

    def __init__(
        self, job_id: str, message: str, *, safe_message: str | None = None
    ) -> None:
        super().__init__(message, safe_message=safe_message)
        self.job_id = job_id
        self.recovery = (
            "Run reconcile with the same database and output directory, then "
            "resubmit the same request and idempotency key."
        )


class ArtifactIntegrityError(GenerationError):
    """Authoritative image content is missing, corrupt, or unsafe to read."""


class GenerationExecutionError(GenerationError):
    """An adapter failed after a job and attempt were durably created."""

    def __init__(
        self, job_id: str, message: str, *, safe_message: str | None = None
    ) -> None:
        super().__init__(message, safe_message=safe_message)
        self.job_id = job_id


BACKEND_PREPARATION_CODES = frozenset(
    {
        "bundle_missing",
        "bundle_corrupt",
        "bundle_incompatible",
        "bundle_unverified",
        "runtime_platform_mismatch",
        "runtime_evidence_incomplete",
        "engine_launch_failed",
        "recipe_invalid",
        "operation_unsupported",
        "resolved_execution_mismatch",
        "admission_mismatch",
        "canceled",
        "authority_lost",
        "deadline",
        "resource_pressure",
        "pressure_unavailable",
    }
)


class BackendPreparationError(GenerationError):
    """A declared backend refused execution before any process was started.

    The stable code identifies the refused preparation stage. These failures
    are terminal preparation outcomes; they never mean that an inference
    process ran and produced an uncertain result.
    """

    def __init__(self, code: str, message: str | None = None) -> None:
        if code not in BACKEND_PREPARATION_CODES:
            raise ValueError(f"unsupported backend preparation code: {code}")
        super().__init__(message or code, safe_message=code)
        self.code = code


class BackendEvidenceError(GenerationError):
    """Durable backend execution evidence is missing, malformed, or unwritable.

    The service treats this as a fail-closed condition: an attempt whose
    process termination or evidence persistence cannot be proven must never
    release the singleton heavyweight resource.
    """


class MalformedStoredPrivacyEvidenceError(BackendEvidenceError):
    """Persisted privacy evidence cannot be decoded or trusted."""


class AmbiguousBackendOutcome(BackendEvidenceError):
    """A backend accepted or may have accepted work whose outcome is unknown."""
