# Migration plan: 15-variant registry → four active algorithms (+11 planned, retained)

| Step | Status |
|---|---|
| `variants.py`: `status`, `requirements`, `ACTIVE_ALGOS`, `PLANNED_ALGOS`, `available_algos()`, `planned_error()` | DONE (untested) |
| `config.py`: planned algorithms rejected with a clear error; planned YAML read from `configs/planned/algos/` | DONE (untested) |
| Move 11 variant YAMLs + `pilot_ablation`/`formal_ablation` specs to `configs/planned/` (nothing deleted) | DONE |
| `docs/PLANNED_VARIANTS.md` | DONE |
| CLI/runner/param-count/demo-model scripts: choices = active only | TODO |
| API (`/api/algorithms` = 4), training manager, selftest | TODO |
| Dashboard registry/types = 4 (planned blurbs kept unrendered) | TODO |
| Tests: `planned` marker (excluded by default), new `test_registry_four.py`, rewrite 15-way parametrisations to 4 | TODO |
| Docs: README, methodology (4 algorithms), limitations | TODO |
Compatibility: config hashes of the 16 primary combinations are unchanged; no run data exists for any planned variant; existing demo checkpoint is a core-algorithm model.
Shared techniques (dueling, PER, n-step, Double target) remain internal components used by Rainbow; HQDQN keeps dev-only non-canonical options.
