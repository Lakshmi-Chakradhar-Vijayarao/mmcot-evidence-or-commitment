# Redactions in this release

Ten text files differ from the author's working copies. Nothing else was changed: every other file is byte-identical to the version committed in the working repository.

**What was removed**
- References to private correspondence with the authors of the paper under study (who asked what, and what they replied). Each is replaced by `[redacted: private correspondence]` or the sentence is reworded without the reference. No method, rule, threshold or result was changed.
- The names of the compute accounts used to run each notebook, replaced by `<account-1>` … `<account-5>`. The mapping is consistent across files.

**Effect on the pre-registration check.** None. The pre-registrations record SHA-256 hashes of the code, notebooks and inputs they froze, not of themselves, and `python3 verify_preregistration.py` verifies all 144 frozen files in this release with 0 mismatches. The redacted files are the plans themselves and two notes.

**Hashes.** For each redacted file, the SHA-256 (first 16 hex digits) of the original working copy and of the released copy:

| file | edits | original | released |
|---|---|---|---|
| `docs/FINDINGS_REGISTER.md` | 1 | `c0a14cfae943e118` | `fd698c0ef489eff3` |
| `docs/preregistration/PLAN_v10.md` | 4 | `9de33f30295e9e3a` | `e2bbb17dc433629e` |
| `docs/preregistration/PLAN_v11.md` | 2 | `0816d7f1cce2a025` | `3f43686600e31b93` |
| `docs/preregistration/PLAN_v12.md` | 3 | `3ddc0ac782fe30e7` | `3fa2705e3a0d6149` |
| `docs/preregistration/PLAN_v13.md` | 5 | `276fdd1316d97885` | `6b53bcbbf63a8092` |
| `docs/preregistration/PLAN_v14.md` | 2 | `143e278cd14fa6dd` | `75860d1902981ebb` |
| `docs/preregistration/PLAN_v15.md` | 7 | `d3dc57b620a2d00a` | `210e25af2a0a6992` |
| `docs/preregistration/PLAN_v17.md` | 20 | `1a5ee2db62b3013d` | `78444ff8767f320a` |
| `docs/preregistration/PLAN_v18.md` | 10 | `23faa0fa01e12143` | `119d192f7ac729ad` |
| `results/MISREAD_RESULT_14Dec.md` | 1 | `364d6fef99103a9c` | `20f6ce30ed7f79d9` |
