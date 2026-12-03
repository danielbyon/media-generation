# ADR 0008: Mac-first image inference

Status: Accepted for the first V1 Mac image path. The installed runtime and
physical workload require separate qualification.

The M5 Max MacBook Pro is the primary development and inference host for V1.
The existing generation service owns requests, admission, process supervision,
publication, and lineage on both platforms. The selected candidate declares
the accelerator. Stable-diffusion.cpp uses a transient local CLI on Mac and
Linux, with its recipe and output contracts shared across both backends.

## Initial workload

The Mac lane starts with the unquantized BF16 Qwen Image Edit 2511
transformer, vision-language encoder, and VAE. Each 512 × 512 request uses
one 512 × 512 conditioning image. A reference starts a new generation. A
source selects editing. Both operations pass the input with `-r` and set
`qwen_image_zero_cond_t=true`. The exact build and recipe must satisfy the
conditioning-token bound before physical dispatch.

Admission charges the provisional 112 GiB demand to one unified system
memory pool. An 8 GiB configurable reserve gives a 120 GiB policy ceiling
when the host reports 128 GiB. The ceiling expresses the application's
reservation policy. The runtime may enforce lower allocation limits. Each
workstation runs one active heavyweight application database at a time.

## Release and recovery

The service checks pressure at launch and samples it while the child runs.
A deadline or pressure stop prevents publication even if the child writes a
valid image. The service requires the usual process-group evidence before
releasing a stopped attempt. When that evidence is uncertain, the
reservation stays quarantined.

For a held Mac attempt, an operator can request recovery after a verified
host restart. Recovery compares the host and boot-session digests captured
before spawn, settles publication, and records the release on the original
attempt. The prior termination observation retains its original meaning.
Restart recovery grants no retry or publication authority.

Publication records keep the original root and stage device/inode values as
historical evidence. Darwin can report a new device number after restart, so
recovery matches the recorded inode and ownership token and checks owned files
against the destination's current filesystem. Linux still requires the recorded
device and inode. Live descriptor and path checks compare current identities on
both platforms; recovery does not rewrite journal history. The private-storage
threat model does not cover a cloned volume with copied ownership tokens and
matching inode numbers. Device values remain in the journal for historical
evidence and for platforms that treat them as stable.

## Qualification

The first reference-conditioned artifact establishes feasibility. Functional
exit additionally requires normal generation and source editing, effective
local-only settings, bounded stop and recovery behavior, and workstation
resource observations. Functional exit permits dependent UI work. Comparative
screening, repeated performance measurement, and the owner's preview and
final acceptance envelope belong to later release qualification.

The BF16 SD-C++ path reuses the local adapter and avoids introducing a second
runtime during enablement. A different precision or engine requires evidence
that the selected path is impractical and a reviewed candidate proposal.
Persistent caches, distributed workers, and a workstation-wide scheduler are
deferred. The Linux/ROCm path and its historical evidence retain their
original scope.

[V1 platform amendment](https://github.com/danielbyon/media-generation/issues/1)
· [Mac enablement](https://github.com/danielbyon/media-generation/issues/61)
· [Direct supervision](0007-direct-native-supervision.md)
