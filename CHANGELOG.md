# Changelog

## [v0.1.0] - 2025-09-15
### Added
- Tests: API smoke, datasets, metrics, seed, ckpt (≥70% core libs)
- Policy bypass in mock mode; /health degraded networking
- Legacy `/v1/segment` mock endpoint (demo/test compat)
- Repro & demo scripts; model/dataset cards; risk register; handoff notes

### Changed
- Centralized seeding (`drshym.utils.seed`)

### Known limitations
- Heavy training/infer paths are covered minimally in tests (Week-2 item).
