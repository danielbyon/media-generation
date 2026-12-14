# ADR 0009: Character profiles use immutable revisions

Character identity can be shared across Projects, and an edit must not rewrite a
queued request's intent. The model keeps one stable Character identity with a
shared current head and append-only revisions. Each revision freezes ordered
artifact membership, role, label, preprocessing intent, attributes, locks, and
verified publication provenance. A bound generation request pins a Project,
Character, revision, and digest. Admission checks its ordered artifact IDs,
roles, and content digests against that revision. Character creation and
revision inputs accept only the `reference` role, while labels remain
descriptive text. This matches the Character-bound generation contract.
Unbound requests retain the `source` role used for editing, and batch manifests
keep their current serialization. Schema 14 may contain older immutable
revisions with a `source` role, so readers preserve those snapshots and their
digests. Editing one of those snapshots records the selected artifact as a
`reference` in the new revision without changing the older revision.

Character revision creation verifies image bytes outside SQLite write
transactions, then rechecks the operation receipt, Project association, artifact
membership, digest, and expected head before committing. Cross-Project image
access requires membership in the requested revision and verification through
the original publication Project.

## Character analysis

Character analysis uses a separate, versioned VISION response contract. It
returns structured trait suggestions with an observation, uncertainty, and
reference provenance for each supported value. Existing TEXT and default
VISION contracts keep their current schemas and qualification identities.
Production uses the `character-analysis-prompt/v2` template. Qualification binds
the contract's schema, template version, and validator identity so a changed
prompt cannot reuse incompatible response-stream evidence.

The analysis reference set is separate from the ordered references saved on a
CharacterRevision. Each explicit start operation binds its complete reference
intent, Character revision, content digests, and applicable configuration. A
later start in the same analysis session may add or replace that intent.
Reused results are eligible only while their reference content and
configuration still match. Aggregation keeps reference-specific provenance and
handles conflicts deterministically; it does not choose a conflicting value
for the creator.

Only an explicit creator action applies suggestions to a new immutable
CharacterRevision. Failed references contribute no observations. The creator
may accept available suggestions or discard the analysis, while retaining
valid saved references and the option to save attributes manually.

Character analysis uses the existing inference request records, admission
checks, execution resource, and qualification mechanisms. It adds no database
migration, separate analysis table, or persistent inference cache.

Schema version 16 is current-schema-only. Startup rejects incompatible databases
without changing them. An operator must explicitly select or provision a
compatible database after deciding how to preserve older data. Preprocessing
remains recorded intent and does not change inference behavior.

## Inherited Scenes

Each `SceneRevision` records an optional parent by stable `scene_id` and an
explicit state for each structured field: `inherit`, `replace`, or `clear`. An
omitted state defaults to `inherit` when the field value is null and `replace`
when it has a value. `inherit` resolves the nearest ancestor value, `replace`
uses the revision's value, and `clear` stops inheritance with no value.

Scene mutations validate the proposed current hierarchy inside the existing
SQLite mutation transaction. Cycle detection uses stable Scene identities.
Preview and new generation admission resolve the selected revision through its
actual ancestry, using current heads for ancestor Scenes, and reject a cycle in
that chain. Historical revisions are not exhaustively revalidated after every
hierarchy edit. If a historical revision's selected ancestry now contains a
cycle, a new preview or admission fails. An accepted effective snapshot remains
valid for replay after later hierarchy changes.

The preview digest binds the selected revision to its resolved values and
ancestry provenance. Generation admission resolves that ancestry again, checks
any submitted digest, and stores an immutable effective snapshot with the
resolved fields, CharacterRevision binding, contributing revision identities
and digests, and the source revision for each field. Replays use this stored
snapshot without resolving current ancestry.

## D01 structured lock checks

The approved D01 decision is recorded in [Issue #26, comment 7537366478](https://github.com/danielbyon/media-generation/issues/26#issuecomment-7537366478).
It follows the [approved assurance contract](https://github.com/danielbyon/media-generation/issues/26#issuecomment-7536186283).
At Scene preview and generation admission, the application compares locked
`CharacterAttribute` values with the effective structured Scene fields
`activity`, `location`, `camera`, `lighting`, and `mood`. It matches attribute
keys to those canonical field names by case-insensitive exact equality.

A matching value passes. Unlocked attributes and noncanonical keys are ignored.
A Scene field may be cleared while its corresponding locked
`CharacterAttribute` remains present. A different nonempty effective value
conflicts. Relaxing or removing a lock requires a new `CharacterRevision`.

These checks validate structured intent at the application level before
queueing. They do not inspect arbitrary prompt text. The inference backend
receives no lock-enforcement contract, and generated pixels may still differ
from a locked attribute. A prompt override is preserved exactly and replaces
the compiled prompt for that request; the application does not parse it for
lock values.
