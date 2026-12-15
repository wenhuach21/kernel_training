# CUDA kernel SFT research release

| Split | Train | Validation | Terms |
| --- | ---: | ---: | --- |
| [`permissive`](permissive) | 2,055 | 235 | See the applicable upstream license files for each row. |
| [`noncommercial`](noncommercial) | 6 | 0 | NVIDIA instant-ngp license: noncommercial research or evaluation only. |

This release selects 2,296 of the 5,345 rows in the local verified kernel-only SFT splits without altering their chat messages or reassigning them between train and validation. Each included CUDA answer matched an excerpt from its pinned upstream source file. Each row points to its source, bundled upstream license or notice files, and source-file attribution where present. These paths are relative to this directory. The repository's Apache-2.0 license does not replace the row-level terms. Do not mix the noncommercial split into a dataset intended for commercial use.

[`source-audit.json`](source-audit.json) counts inclusions and exclusions by repository. Rows with unverified adaptations, ambiguous source notices, or vendored or mixed-license paths that need separate review were omitted. An exclusion does not mean research use is prohibited. `recorded_runtime` describes the original project checks with their harness on the listed GPU architecture; no new tests or full receipts are included here. The earlier WeNet subset overlaps with this release, so do not concatenate the two without deduplicating by `instance_id`. The published format experiment used different splits.
