/*
 * Copyright (c) 2026 @tragisch <https://github.com/tragisch>
 * SPDX-License-Identifier: MIT
 *
 * This file is part of a project licensed under the MIT License.
 * See the LICENSE file in the root directory for details.
 */

/* Engine hooks used by nm_api: caller-defined losses, regularization and
 * gradients with respect to the input. Not part of the public engine API. */
#ifndef NM_ENGINE_C_INTERNAL_H
#define NM_ENGINE_C_INTERNAL_H

#include "nm_engine_c.h"
#include "nm_model_types_internal.h"

/* Loss used by the next fits instead of the configured one (NULL: back to
 * the configured loss). Kept across prepare. */
void nm_engine_c_set_loss_fn(NmEngineC *engine, NmOutputGradFn fn, void *user);

/* Weight decay and per-tensor gradient clipping for the next fits (see
 * NmOptimizerConfig). Leaves the optimizer state alone. */
NmStatus nm_engine_c_set_regularization(NmEngineC *engine, float weight_decay,
                                        float clip_norm);

/* Gradient of the output with respect to the input for the prepared graph
 * (see nm_train_input_gradient). Layer chains only, not interpreted graphs.
 * Allowed on bound read-only weights, since nothing is written. */
NmStatus nm_engine_c_input_gradient(const NmEngineC *engine,
                                    const FloatMatrix *inputs,
                                    const FloatMatrix *output_grad,
                                    FloatMatrix *out);

#endif /* NM_ENGINE_C_INTERNAL_H */
