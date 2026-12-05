# ADR 0009: Character profiles use immutable revisions

Character identity can be shared across Projects, and an edit must not rewrite a
queued request's intent. The model keeps one stable Character identity with a
shared current head and append-only revisions. Each revision freezes ordered
artifact membership, role, label, preprocessing intent, attributes, locks, and
verified publication provenance. A bound generation request pins a Project,
Character, revision, and digest. Admission checks its ordered artifact IDs,
roles, and content digests against that revision. Because the existing request
contract allows one source image at most, a revision also allows at most one
`source` role. Unbound requests and batch manifests keep their current
serialization.

Character revision creation verifies image bytes outside SQLite write
transactions, then rechecks the operation receipt, Project association, artifact
membership, digest, and expected head before committing. Cross-Project image
access requires membership in the requested revision and verification through
the original publication Project.

Schema version 14 is current-schema-only. Startup rejects incompatible databases
without changing them. An operator must explicitly select or provision a
compatible database after deciding how to preserve older data. Attribute locks
and preprocessing remain recorded intent and do not change inference behavior.
