# Changelog

## Unreleased

### Added

- `bench_nm_graph_interp` in `share/benchmark_google`: a transformer
  feed-forward block through the GraphIR interpreter.
- `nm_network_train_step`: one optimizer update on one batch, for training
  loops of your own.
- `nm_network_input_gradient`: gradient of the output with respect to the
  input (vector-Jacobian product), for layer chains.
- `nm_network_get_weights` / `nm_network_set_weights`: all trainable values as
  one flat vector.
- `NmFitOptions.loss_fn` / `loss_user` (`NmLossFn`): a loss of your own; the
  targets may have any width.
- `NmFitOptions.weight_decay` (decoupled, weights only) and `clip_norm`
  (per-tensor gradient norm); the same fields in `NmOptimizerConfig`.
- Data helpers: `nm_data_load_csv`, `nm_data_columns`, `nm_data_one_hot`,
  `nm_data_standardize`, `nm_data_standardize_with`, `nm_data_shuffle`.

### Changed

- `NmOptimizerConfig` (`nm.h`, `nm_types.h`) gained `weight_decay` and
  `clip_norm`, so its size changed: rebuild code that uses it and start from
  `nm_optimizer_defaults()` instead of filling the struct field by field.
  Legacy `.nmb` model files do not store the two fields; they are 0 after
  loading.
- Training and the input gradient reject a Softmax that is not the last layer
  (`NM_STATUS_UNSUPPORTED_TYPE`): its derivative was ignored there.
- `nm_data_load_csv` reads numbers in the C locale and reports a first line
  that looks numeric but does not parse instead of skipping it as a header.
- The GraphIR interpreter runs on mMatrix kernels (`st_interp`, `sm_apply_*`,
  `st_conv2d_nchw`, `st_maxpool2d_nchw`) instead of its own copies; nm_lib
  needs mMatrix 0.4.3. Activations use vForce on Apple. Visible effects:
  ReLU and ReduceMax keep NaN (ReLU used to turn it into 0, ReduceMax used to
  skip it), Conv2D/MaxPool2D shapes that mMatrix rejects fail with
  `NM_STATUS_INTERNAL_ERROR` instead of falling back to a scalar loop, and a
  MaxPool2D kernel of size 0 is rejected on import
  (`NM_STATUS_UNSUPPORTED_TYPE`).
- Softmax backward and bias gradients in training use mMatrix's
  `sm_softmax_backward` and `sm_sum_rows_into`.

### Fixed

- Training with mean squared error (or any non-cross-entropy loss) on a
  Softmax output ignored the Softmax derivative; it is applied now.
- Training with a built-in loss now rejects targets whose width differs from
  the output instead of reading past them.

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
