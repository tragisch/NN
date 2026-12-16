# Changelog

## 0.1.0 (2026-12-16)

First tagged release of `nm_lib` and its user API, `nm_api.h`.

### Changed

- `NM_LOSS_NONE` now follows the output layer: cross-entropy after Softmax,
  mean squared error otherwise. Regression with default options used to train
  and report cross-entropy (negative loss values). `nm_network_evaluate`
  accepts `NM_LOSS_NONE` too.
- A non-zero `NmBuildOptions.seed` belongs to the network: the initial
  weights depend only on that seed, no longer on the process-wide mMatrix
  random state, so parallel builds are reproducible. Seeded networks get
  different initial weights than before.
- `nm_api.h` no longer pulls in mMatrix headers (`sm.h`); a program that
  links `libnm_api_static.a` needs only `app/nm_lib/include`.

### Added

- `nm_status_string`, `nm_set_num_threads`, `nm_set_log_level` (`NmLogLevel`).
- CI: API tests under ASan/UBSan and a link check against the static archive
  without Bazel.
