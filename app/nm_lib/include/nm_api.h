/*
 * Copyright (c) 2026 @tragisch <https://github.com/tragisch>
 * SPDX-License-Identifier: MIT
 *
 * This file is part of a project licensed under the MIT License.
 * See the LICENSE file in the root directory for details.
 */

/* Public user API of nm_lib: describe a model, build it, train it, run it and
 * save it. One header, opaque handles, plain C types (importable from Swift
 * through include/module.modulemap).
 *
 * Threading: calls on one network take turns (an internal lock), so it may be
 * shared between threads, but predict calls do not run in parallel; use one
 * network per thread for that (build the same spec, or load the saved model).
 * Different networks are independent.
 * Errors: every function reports an NmStatus (or NULL) and leaves a readable
 * message for the calling thread in nm_last_error(). */
#ifndef NM_API_H
#define NM_API_H

#include "nm_types.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__clang__)
#define NM_NONNULL _Nonnull
#define NM_NULLABLE _Nullable
#else
#define NM_NONNULL
#define NM_NULLABLE
#endif

/* ---- Data ------------------------------------------------------------- */

/* A borrowed, row-major float32 array. dims[0] is the batch (number of
 * examples); the other dims are the example's shape, so a 28x28 image batch is
 * {4, {n, 1, 28, 28}} and an MLP batch {2, {n, features}}. Tensors passed in
 * are never copied or freed. A tensor filled by nm_lib owns its data until
 * nm_tensor_free. */
typedef struct {
  float *NM_NULLABLE data;
  size_t ndim; /* 2..4 */
  size_t dims[4];
} NmTensor;

NmTensor nm_tensor_2d(float *NM_NULLABLE data, size_t rows, size_t cols);
size_t nm_tensor_numel(const NmTensor *NM_NONNULL tensor);
void nm_tensor_free(NmTensor *NM_NONNULL tensor); /* only for nm_lib-owned data */

/* ---- Preparing data ----------------------------------------------------- */

/* Reads a CSV file of numbers into *out (free with nm_tensor_free), one row
 * per line: shape {2, {rows, columns}}. `delimiter` 0 picks ',', ';' or tab
 * from the first line. A first line that is not all numbers is taken as the
 * header and skipped; blank lines and lines starting with '#' are skipped.
 * Errors name the line and column. */
NmStatus nm_data_load_csv(const char *NM_NONNULL path, char delimiter,
                          NmTensor *NM_NONNULL out);

/* Copies `count` columns starting at `first` of a table (rows x values) into
 * *out (nm_lib-owned), e.g. the features and the label column of a CSV. */
NmStatus nm_data_columns(const NmTensor *NM_NONNULL table, size_t first,
                         size_t count, NmTensor *NM_NONNULL out);

/* Class indices (one value per row: 0, 1, 2, ...) as one-hot rows in *out
 * (nm_lib-owned), shape {2, {rows, classes}}. classes == 0: largest label
 * + 1. */
NmStatus nm_data_one_hot(const NmTensor *NM_NONNULL labels, size_t classes,
                         NmTensor *NM_NONNULL out);

/* Standardizes every column in place to mean 0 and standard deviation 1 and
 * stores the column means and standard deviations (one float per column,
 * either may be NULL) so that test data can get the same transform with
 * nm_data_standardize_with. Constant columns keep std 1. */
NmStatus nm_data_standardize(NmTensor *NM_NONNULL data, float *NM_NULLABLE mean,
                             float *NM_NULLABLE std);
NmStatus nm_data_standardize_with(NmTensor *NM_NONNULL data,
                                  const float *NM_NONNULL mean,
                                  const float *NM_NONNULL std);

/* Shuffles the rows of x, and of y in the same order (y may be NULL); the
 * same seed gives the same order. Do it before fit when the file is sorted,
 * because validation_split takes the last rows. */
NmStatus nm_data_shuffle(NmTensor *NM_NONNULL x, NmTensor *NM_NULLABLE y,
                         uint64_t seed);

/* ---- Describing a model ----------------------------------------------- */

typedef struct NmSpec NmSpec;

/* input: shape of one example, e.g. {1, {784}} or {3, {1, 28, 28}}. */
NmSpec *NM_NULLABLE nm_spec_new(NmShape input);
void nm_spec_free(NmSpec *NM_NULLABLE spec);

NmStatus nm_spec_dense(NmSpec *NM_NONNULL spec, size_t units,
                       NmActivation activation);
NmStatus nm_spec_conv2d(NmSpec *NM_NONNULL spec, size_t filters, size_t kernel,
                        size_t stride, size_t padding, NmActivation activation);
NmStatus nm_spec_maxpool2d(NmSpec *NM_NONNULL spec, size_t kernel,
                           size_t stride);
NmStatus nm_spec_flatten(NmSpec *NM_NONNULL spec);

/* ---- Building ---------------------------------------------------------- */

typedef struct {
  uint64_t seed;      /* initial weights depend only on this seed (per
                         network, safe for parallel builds); 0 draws them
                         from the process-wide random state */
  bool deterministic; /* same seed and data give the same weights */
  NmBackendType backend;
} NmBuildOptions;

NmBuildOptions nm_build_options_default(void);

typedef struct NmNetwork NmNetwork;

/* Validates the spec, draws the initial weights and prepares the engine. A spec
 * can be built many times (ensembles, hyper-parameter runs). NULL on error. */
NmNetwork *NM_NULLABLE nm_network_build(const NmSpec *NM_NONNULL spec,
                                    const NmBuildOptions *NM_NULLABLE options);
void nm_network_free(NmNetwork *NM_NULLABLE model);

/* ---- Training ---------------------------------------------------------- */

/* A loss of your own (NmFitOptions.loss_fn). Called once per batch with the
 * network's predictions and the targets you passed (the inputs when you
 * passed none), one row per example; the targets may have any number of
 * columns. It is also called to report losses: on the training and the
 * validation rows after each epoch when fit has a progress callback, and
 * once more in train_step when its `loss` is wanted. Return the loss of the
 * batch as the MEAN over its rows and write its gradient with respect to the
 * predictions into `grad` (same shape as the predictions, zeroed before the
 * call). A non-finite loss or gradient stops training with
 * NM_STATUS_INVALID_ARGUMENT. The call runs on the training thread while the
 * network is locked: do not call nm_network_* on the same network from it. */
typedef float (*NmLossFn)(const NmTensor *NM_NONNULL predictions,
                          const NmTensor *NM_NONNULL targets,
                          NmTensor *NM_NONNULL grad, void *NM_NULLABLE user);

typedef struct {
  NmLoss loss;           /* NM_LOSS_NONE: cross-entropy if the network
                            ends in Softmax, else mean squared error (also
                            for autoencoders) */
  NmOptimizerType optimizer;
  float learning_rate;
  size_t batch_size;
  size_t epochs;
  bool shuffle;          /* reshuffle the training rows every epoch */
  float validation_split; /* fraction of the last rows held out, 0 .. <1 */
  float weight_decay;    /* decoupled (AdamW style), weights only; 0: off */
  float clip_norm;       /* scale each weight or bias gradient down to this
                            L2 norm (per tensor, like Keras clipnorm); 0: off */
  NmLossFn NM_NULLABLE loss_fn; /* your own loss; replaces `loss` */
  void *NM_NULLABLE loss_user;  /* passed to loss_fn */
} NmFitOptions;

NmFitOptions nm_fit_options_default(void);

typedef struct {
  size_t epoch;   /* 1-based */
  size_t epochs;
  float loss;     /* on the training rows after this epoch */
  float val_loss; /* on the held-out rows, NAN without validation_split */
} NmProgress;

/* Called after every epoch in the training thread. Return non-zero to stop
 * training early (fit then returns NM_STATUS_OK). */
typedef int (*NmProgressFn)(const NmProgress *NM_NONNULL progress,
                            void *NM_NULLABLE user);

/* targets == NULL trains an autoencoder: the target is the input. */
NmStatus nm_network_fit(NmNetwork *NM_NONNULL model, NmTensor inputs,
                      const NmTensor *NM_NULLABLE targets,
                      const NmFitOptions *NM_NULLABLE options,
                      NmProgressFn NM_NULLABLE progress,
                      void *NM_NULLABLE user);

/* One optimizer update on `inputs` as a single batch, for training loops of
 * your own (online learning, data from a simulation, schedules). Uses loss,
 * optimizer, learning_rate, weight_decay, clip_norm and loss_fn of `options`
 * (NULL: defaults) and ignores the rest. The optimizer state carries over
 * between steps and fits as long as loss and optimizer stay the same.
 * `loss` (optional) receives the batch loss before the update, which costs
 * one extra forward pass. */
NmStatus nm_network_train_step(NmNetwork *NM_NONNULL network, NmTensor inputs,
                               const NmTensor *NM_NULLABLE targets,
                               const NmFitOptions *NM_NULLABLE options,
                               float *NM_NULLABLE loss);

/* ---- Gradients and weights --------------------------------------------- */

/* Gradient with respect to the inputs: for every example,
 * out = (d output / d input)^T * output_grad, where output_grad has one row
 * per example and one column per output (NULL: all ones, the gradient of the
 * summed outputs). For one output that is simply d output / d input. Use it
 * for sensitivity analysis or to optimize the input of a trained surrogate.
 * Allocates *out (free with nm_tensor_free) with the shape of `inputs`.
 * Changes nothing in the network. Layer chains only (Dense, Conv2D,
 * MaxPool2D, Flatten), not imported graphs that run on the interpreter. */
NmStatus nm_network_input_gradient(const NmNetwork *NM_NONNULL network,
                                   NmTensor inputs,
                                   const NmTensor *NM_NULLABLE output_grad,
                                   NmTensor *NM_NONNULL out);

/* All trainable values as one flat vector of nm_network_parameter_count()
 * floats, in the order the network stores them: for networks built with
 * nm_network_build layer by layer, each layer's weights (row-major) and then
 * its biases; for imported ones the order of the document's constants.
 * `count` must equal that number. Use them with optimizers of your own (CMA-ES, Nelder-Mead,
 * evolution), for warm starts or to average networks. */
NmStatus nm_network_get_weights(const NmNetwork *NM_NONNULL network,
                                float *NM_NONNULL values, size_t count);
/* Replaces all trainable values. The optimizer state (momentum, Adam
 * moments) starts fresh. Rejected for weights bound read-only. */
NmStatus nm_network_set_weights(NmNetwork *NM_NONNULL network,
                                const float *NM_NONNULL values, size_t count);

/* ---- Using ------------------------------------------------------------- */

/* Allocates *out (free with nm_tensor_free), shape {2, {batch, outputs}}. */
NmStatus nm_network_predict(const NmNetwork *NM_NONNULL model, NmTensor inputs,
                          NmTensor *NM_NONNULL out);

/* Models with several inputs or with integer and boolean inputs (token ids
 * and a padding mask, say) take NmInput values (nm_types.h): one per model
 * input, matched by name or, where the name is NULL, by position. Shapes must
 * be the declared ones; a model with a single input also accepts any batch
 * size. Allocates *out (free with nm_tensor_free): float32, shape
 * {2, {rows, values per row}} where rows is the output's first dimension.
 * Integer and boolean outputs are converted to float. */
NmStatus nm_network_predict_inputs(const NmNetwork *NM_NONNULL model,
                                   const NmInput *NM_NULLABLE inputs,
                                   size_t count, NmTensor *NM_NONNULL out);

/* Like nm_network_predict_inputs for any number of examples, for models whose
 * declared shapes fix the batch (several inputs, say): the examples run in
 * chunks of the declared batch, the last chunk padded, and the output rows
 * are joined, one row group per example as for the declared batch. Use it
 * only for models whose examples do not interact (true for per-sequence
 * encoders such as a transformer with a padding mask); the model cannot state
 * that itself. */
NmStatus nm_network_predict_batches(const NmNetwork *NM_NONNULL model,
                                    const NmInput *NM_NULLABLE inputs,
                                    size_t count, NmTensor *NM_NONNULL out);

/* Number of model inputs, and the name, type and declared shape of one of
 * them (dims[0] == 0: any batch size). `out->data` is NULL; `out->name`
 * stays valid as long as the network. */
size_t nm_network_input_count(const NmNetwork *NM_NONNULL model);
NmStatus nm_network_input_info(const NmNetwork *NM_NONNULL model, size_t index,
                               NmInput *NM_NONNULL out);

typedef struct {
  float loss;
  float accuracy; /* classification (cross-entropy) only, else -1 */
} NmMetrics;

NmStatus nm_network_evaluate(const NmNetwork *NM_NONNULL model, NmTensor inputs,
                           NmTensor targets, NmLoss loss,
                           NmMetrics *NM_NONNULL out);

/* ---- Inspecting -------------------------------------------------------- */

/* Number of trainable values (weights and biases). */
size_t nm_network_parameter_count(const NmNetwork *NM_NONNULL network);

/* Writes a table of the layers, their output shapes (without the batch
 * dimension) and parameter counts, ending with the total. Like snprintf it
 * returns the length the full text needs, so a too small buffer is detected;
 * `buffer` may be NULL to ask for the size. */
size_t nm_network_summary(const NmNetwork *NM_NONNULL network,
                          char *NM_NULLABLE buffer, size_t size);

/* ---- Saving ------------------------------------------------------------ */

/* Writes dir/model.graphir.json (GraphIR v4) and dir/weights.girw (checksummed
 * weight package). Creates dir. */
NmStatus nm_network_save(const NmNetwork *NM_NONNULL model,
                       const char *NM_NONNULL dir);
NmNetwork *NM_NULLABLE nm_network_load(const char *NM_NONNULL dir);
/* Loads any GraphIR v3/v4 document, inline or with external `.girw` weights
 * (resolved relative to the document's directory). The model must use the
 * operations in nm_capabilities.h. */
NmNetwork *NM_NULLABLE nm_network_import_graphir(const char *NM_NONNULL path);
/* One self-contained GraphIR document with inline weights at any path. */
NmStatus nm_network_export_graphir(const NmNetwork *NM_NONNULL model,
                                 const char *NM_NONNULL path);

/* Message of the last failed call on this thread ("" if none). */
const char *NM_NONNULL nm_last_error(void);

/* Short English name of a status code, e.g. "invalid argument". */
const char *NM_NONNULL nm_status_string(NmStatus status);

/* ---- Runtime settings (process-wide) ----------------------------------- */

/* Worker threads for the parallel kernels started from the calling thread
 * (OpenMP). Small networks often run faster with 1. 0 restores the default
 * (one per core). */
void nm_set_num_threads(size_t count);

typedef enum {
  NM_LOG_TRACE = 0, /* default: every message */
  NM_LOG_DEBUG = 1,
  NM_LOG_INFO = 2,
  NM_LOG_WARN = 3,
  NM_LOG_ERROR = 4,
  NM_LOG_FATAL = 5,
  NM_LOG_OFF = 6,   /* the library writes nothing to stderr */
} NmLogLevel;

/* Which library messages reach stderr. Errors are always also reported
 * through NmStatus and nm_last_error(), so NM_LOG_OFF loses nothing. The
 * setting is shared with log.c (third_party/log.c) if the program uses it
 * too. */
void nm_set_log_level(NmLogLevel level);

#ifdef __cplusplus
}
#endif

#endif /* NM_API_H */
