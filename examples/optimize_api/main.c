/*
 * Copyright (c) 2026 @tragisch <https://github.com/tragisch>
 * SPDX-License-Identifier: MIT
 *
 * This file is part of a project licensed under the MIT License.
 * See the LICENSE file in the root directory for details.
 */

/* Surrogate optimization with nm_api.h:
 *   1. a training loop of our own with nm_network_train_step (Adam, a decaying
 *      learning rate, weight decay, early stopping with the best weights),
 *   2. minimizing the trained surrogate over its input with
 *      nm_network_input_gradient, from several starting points in one batch.
 * The "expensive" function is f(a, b) = (a - 0.5)^2 + 2 (b + 0.3)^2
 * + 0.3 sin(3a): two valleys along b = -0.3, the lower one at a = -0.06
 * (f = 0.26) and a second one at a = 0.94 (f = 0.29), which is why several
 * starts help. */
#include "nm_api.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float f(float a, float b) {
  return (a - 0.5f) * (a - 0.5f) + 2.0f * (b + 0.3f) * (b + 0.3f) +
         0.3f * sinf(3.0f * a);
}

static float uniform(uint64_t *s) {
  *s ^= *s << 13;
  *s ^= *s >> 7;
  *s ^= *s << 17;
  return (float)(*s >> 40) / (float)(1 << 24);
}

int main(void) {
  enum { TRAIN = 512, VAL = 128, BATCH = 64, STEPS = 3000 };
  static float x[(TRAIN + VAL) * 2], y[TRAIN + VAL];
  uint64_t rng = 7;
  for (int i = 0; i < TRAIN + VAL; ++i) {
    x[2 * i] = 4.0f * uniform(&rng) - 2.0f;
    x[2 * i + 1] = 4.0f * uniform(&rng) - 2.0f;
    y[i] = f(x[2 * i], x[2 * i + 1]);
  }
  NmTensor xv = nm_tensor_2d(x + TRAIN * 2, VAL, 2);
  NmTensor yv = nm_tensor_2d(y + TRAIN, VAL, 1);

  NmSpec *spec = nm_spec_new((NmShape){.ndim = 1, .dims = {2}});
  nm_spec_dense(spec, 32, NM_ACT_TANH);
  nm_spec_dense(spec, 32, NM_ACT_TANH);
  nm_spec_dense(spec, 1, NM_ACT_NONE);
  NmBuildOptions build = nm_build_options_default();
  build.seed = 3;
  NmNetwork *net = nm_network_build(spec, &build);
  nm_spec_free(spec);
  if (!net) {
    fprintf(stderr, "build: %s\n", nm_last_error());
    return 1;
  }

  /* 1. Our own training loop. */
  size_t n = nm_network_parameter_count(net);
  float *best = malloc(n * sizeof(float));
  float best_val = INFINITY;
  NmFitOptions opt = nm_fit_options_default();
  opt.optimizer = NM_OPT_ADAM;
  opt.weight_decay = 1e-4f;
  for (int step = 0; step < STEPS; ++step) {
    int first = (step * BATCH) % TRAIN;
    opt.learning_rate = 0.01f / (1.0f + (float)step / 1000.0f);
    NmTensor yb = nm_tensor_2d(y + first, BATCH, 1);
    if (nm_network_train_step(net, nm_tensor_2d(x + first * 2, BATCH, 2), &yb,
                              &opt, NULL) != NM_STATUS_OK) {
      fprintf(stderr, "train_step: %s\n", nm_last_error());
      return 1;
    }
    if (step % 100 == 99) {
      NmMetrics m;
      nm_network_evaluate(net, xv, yv, NM_LOSS_MSE, &m);
      if (m.loss < best_val) {
        best_val = m.loss;
        nm_network_get_weights(net, best, n);
      }
    }
  }
  nm_network_set_weights(net, best, n);
  printf("surrogate: validation MSE %.5f\n", best_val);

  /* 2. Gradient descent on the input, four starts in one batch. */
  float starts[8] = {-1.5f, -1.5f, 1.5f, 1.5f, -1.5f, 1.5f, 1.5f, -1.5f};
  for (int it = 0; it < 200; ++it) {
    NmTensor grad;
    if (nm_network_input_gradient(net, nm_tensor_2d(starts, 4, 2), NULL,
                                  &grad) != NM_STATUS_OK) {
      fprintf(stderr, "input_gradient: %s\n", nm_last_error());
      return 1;
    }
    for (int i = 0; i < 8; ++i) {
      starts[i] -= 0.05f * grad.data[i];
      starts[i] = fminf(2.0f, fmaxf(-2.0f, starts[i]));
    }
    nm_tensor_free(&grad);
  }
  for (int s = 0; s < 4; ++s)
    printf("start %d: a = %6.3f  b = %6.3f  f = %.4f\n", s, starts[2 * s],
           starts[2 * s + 1], f(starts[2 * s], starts[2 * s + 1]));
  free(best);
  nm_network_free(net);
  return 0;
}
