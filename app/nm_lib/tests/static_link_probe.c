/*
 * Copyright (c) 2026 @tragisch <https://github.com/tragisch>
 * SPDX-License-Identifier: MIT
 *
 * This file is part of a project licensed under the MIT License.
 * See the LICENSE file in the root directory for details.
 */

/* Built by CI outside Bazel: compiles with nm_lib's include directory only
 * (no mMatrix headers) and links libnm_api_static.a, as a user would.
 * Trains a small regression with the default options and checks the loss. */
#include "nm_api.h"
#include <stdio.h>

static int lowest(const NmProgress *p, void *user) {
  float *min = user;
  if (p->loss < *min)
    *min = p->loss;
  return 0;
}

int main(void) {
  nm_set_log_level(NM_LOG_OFF);
  nm_set_num_threads(1);
  enum { N = 200 };
  float x[N], y[N];
  for (int i = 0; i < N; ++i) {
    x[i] = -2.0f + 4.0f * (float)i / (N - 1);
    y[i] = 0.25f * x[i] * x[i];
  }
  NmSpec *spec = nm_spec_new((NmShape){.ndim = 1, .dims = {1}});
  if (!spec || nm_spec_dense(spec, 32, NM_ACT_TANH) != NM_STATUS_OK ||
      nm_spec_dense(spec, 1, NM_ACT_NONE) != NM_STATUS_OK) {
    fprintf(stderr, "spec: %s\n", nm_last_error());
    return 1;
  }
  NmBuildOptions build = nm_build_options_default();
  build.seed = 1;
  NmNetwork *net = nm_network_build(spec, &build);
  nm_spec_free(spec);
  if (!net) {
    fprintf(stderr, "build: %s\n", nm_last_error());
    return 1;
  }
  NmFitOptions fit = nm_fit_options_default();
  fit.epochs = 200;
  NmTensor targets = nm_tensor_2d(y, N, 1);
  float min_loss = 1e30f;
  NmStatus status = nm_network_fit(net, nm_tensor_2d(x, N, 1), &targets, &fit,
                                   lowest, &min_loss);
  NmMetrics metrics;
  if (status == NM_STATUS_OK)
    status = nm_network_evaluate(net, nm_tensor_2d(x, N, 1), targets,
                                 NM_LOSS_NONE, &metrics);
  nm_network_free(net);
  if (status != NM_STATUS_OK) {
    fprintf(stderr, "%s: %s\n", nm_status_string(status), nm_last_error());
    return 1;
  }
  printf("min loss %g, final mse %g\n", min_loss, metrics.loss);
  return (min_loss >= 0.0f && metrics.loss < 0.05f) ? 0 : 1;
}
