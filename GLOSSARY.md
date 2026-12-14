# Local AI Creative Studio

Language for character-centered image creation, structured scenes, generation, and evaluation. Product decisions live in GitHub issue #1 and its review addenda; the rationale for the resolved scene and acceptance terms is in `docs/research/2026-10-20-spec-research-review.md`, section 3.

## Language

**Character**:
A reusable creative identity linked to one or more Projects. Its revision history is shared across those Projects.
_Avoid_: current profile as the contents of a historical request.

**CharacterRevision**:
An immutable snapshot of a Character's attributes, lock states, ordered reference images, roles, and preprocessing intent. A later save creates a new revision and leaves earlier snapshots intact.
_Avoid_: latest revision as the identity of a historical request.

**Character analysis**:
A review step that suggests visible traits from selected Project references. Suggestions change a Character only when the creator explicitly saves a new CharacterRevision.
_Avoid_: automatic character update.

**Trait observation**:
A note that ties a suggested value to visible evidence in one reference and records uncertainty. The observation retains the identity of the reference that supports it.
_Avoid_: an unsupported model assertion.

**Trait conflict**:
A case where references support different values for the same trait. The creator chooses or corrects the value before applying that suggestion.
_Avoid_: a model-selected winner.

**Character reference**:
An image included in a CharacterRevision with an ordered position, role, label, and preprocessing settings. The saved membership grants access through that revision; an artifact ID by itself does not.
_Avoid_: artifact ID as authorization.

**Reference role**:
`reference` marks an image supplied for conditioning; `source` marks the image being edited. The role belongs to the saved Character reference.
_Avoid_: lineage role as a substitute.

**Reference preprocessing**:
Revision-specific crop, rotation, and flip settings for a Character reference. They record intended treatment and leave the original image bytes unchanged.
_Avoid_: transformed artifact.

**Identity lock**:
A per-attribute setting that records whether the value should remain fixed as creative intent. It does not guarantee that generated pixels will match the attribute.
_Avoid_: guarantee of visual fidelity.

**Character-bound request**:
A generation request that names one explicit CharacterRevision and uses that revision's ordered reference images. Later profile edits do not change the request's recorded intent.
_Avoid_: current Character head as historical request identity.

**Scene**:
A Project-owned unit of structured creative intent, including a CharacterRevision binding and the fields activity, location, camera, lighting, and mood. Each saved revision can name a parent Scene by its stable identity.
_Avoid_: prompt, artifact, video shot as substitutes for a scene.

**Scene hierarchy**:
The parent-child relationship through which Scenes inherit structured defaults. Preview and new admission resolve the selected revision with the current heads of ancestor Scenes. Cycle checks use stable Scene identities. The hierarchy is distinct from the artifact derivation DAG and from future video timelines.
_Avoid_: folder tree, artifact lineage as substitutes for scene inheritance.

**SceneRevision**:
An immutable saved version of a Scene's structured fields, field states, optional parent Scene identity, and pinned CharacterRevision. Later edits create a new revision and leave earlier intent intact. Saving records creative intent; it does not accept the generated image.
_Avoid_: latest scene as the identity of a historical revision.

**Scene draft**:
Unsaved edits to a Scene's parent and structured fields. Each field can inherit, replace, or clear its value. A draft must be saved as a SceneRevision or discarded before generation.
_Avoid_: a draft snapshot as generation lineage.

**Scene-bound request**:
A generation request that names one saved SceneRevision and uses the CharacterRevision pinned by it. Admission stores the resolved effective Scene and its ancestry provenance with the request, so later hierarchy edits do not change accepted intent.
_Avoid_: current scene head as historical request identity.

**Prompt override**:
Exact free-text prompt text stored on one immutable GenerationRequest. It replaces the compiled prompt for that request without changing structured scene intent or creating a SceneRevision.
_Avoid_: scene edit as a synonym.

**Scene override**:
An explicit child-field value or clear state that replaces or suppresses an inherited structured default. It is distinct from a free-text prompt override.
_Avoid_: prompt override as a synonym.

**Scene field state**:
The saved resolution rule for one structured Scene field. `inherit` uses the nearest ancestor value, `replace` uses the value on that revision, and `clear` stops inheritance and resolves to no value. When omitted, state defaults to `inherit` for a null field and `replace` for a field with a value.
_Avoid_: empty field as an implicit clear.

**Scene preview digest**:
A digest of the selected SceneRevision's resolved field values and current ancestry provenance at preview time. A client sends it with generation intent to detect a changed hierarchy. It identifies the preview state; the GenerationRequest digest identifies the complete accepted request.
_Avoid_: request digest as a synonym.

**Effective scene**:
The complete structured intent resolved from the selected SceneRevision and its current ancestry for a particular preview or new admission. The resolved fields are used for prompt compilation and structured lock validation.
_Avoid_: current parent values as a substitute for a historical effective scene.

**Effective scene snapshot**:
The immutable effective Scene stored with an accepted GenerationRequest. It records resolved field values, the selected SceneRevision and CharacterRevision binding, ancestry revision identities and digests, and the source revision for each field. Replays use this snapshot even if the hierarchy later changes.
_Avoid_: a fresh ancestry resolution as a substitute for accepted request intent.

**ModelVariant**:
An explicitly selected identity for an exact model/component bundle and its provenance, distinct from its model family or stock release. Different weight hashes can be valid variants of the same family; a variant's own approved pins determine its integrity.
_Avoid_: stock model, model family, publisher release hash as substitutes for selected variant identity.

**Benchmark profile**:
Explicit, versioned test conditions used to collect comparable execution and quality evidence. A benchmark profile is not an owner-approved product target.
_Avoid_: accepted preset, product SLO as synonyms.

**Preview/final acceptance envelope**:
The owner's selected useful dimensions/aspects, acceptable end-to-end latency, and visual quality trade-offs for preview and final output. Under the approved measurement-first process, its values are selected after measured finalist review.
_Avoid_: weighted score, fastest configuration as substitutes for acceptance.

**Generation batch**:
An immutable ordered collection of generation requests coordinated in one SQLite database. Each request runs through the existing single-output `GenerationService` and keeps that service's admission, execution, resource, and publication records.
_Avoid_: job queue, distributed scheduler, or multi-output GenerationJob as substitutes.

**Batch slot**:
A durable identity for one request in a generation batch. It pins the request, ordinal, idempotency key, attempt budget, and applicable admission evidence to the matching T04 GenerationJob.
_Avoid_: output filename as a substitute for slot identity.

**Batch coordinator claim**:
An owner and fencing epoch that permit one coordinator to update a batch at a time. Claim expiry permits another coordinator to take over; the GenerationJob's resource and attempt evidence still determine whether execution can continue.
_Avoid_: proof of process termination or service-attempt completion.

**Publication state**:
The T04 journal's recorded progress toward committing an artifact and its lineage in SQLite.
_Avoid_: adapter success or the presence of a file as proof of committed publication.

**Artifact integrity**:
A read-time check that current artifact bytes and their publication location match immutable metadata. Batch reports run this check without storing an integrity observation.
_Avoid_: execution status or historical success as a current file check.
