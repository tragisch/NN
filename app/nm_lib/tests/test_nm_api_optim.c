/*
 * Copyright (c) 2026 @tragisch <https://github.com/tragisch>
 * SPDX-License-Identifier: MIT
 *
 * This file is part of a project licensed under the MIT License.
 * See the LICENSE file in the root directory for details.
 */

/* User API for optimization and own data: flat weights, single training
 * steps, input gradients, caller-defined losses, weight decay, gradient
 * clipping, CSV loading and the data helpers. */
#include "nm_api.h"
#include <locale.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__clang__)
#pragma clang diagnostic ignored "-Wnonnull"
#endif

#define UNITY_INCLUDE_FLOAT
#define TEST_CASE(...)
#include "unity.h"

void setUp(void) {}
void tearDown(void) {}

static uint64_t g_state = 99;
static float frand(void) {
  g_state ^= g_state >> 12;
  g_state ^= g_state << 25;
  g_state ^= g_state >> 27;
  return (float)((g_state * 0x2545F4914F6CDD1DULL) >> 40) / (float)(1 << 24);
}

static NmNetwork *build(NmSpec *spec, uint64_t seed) {
  NmBuildOptions b = nm_build_options_default();
  b.seed = seed;
  NmNetwork *n = nm_network_build(spec, &b);
  TEST_ASSERT_NOT_NULL_MESSAGE(n, nm_last_error());
  return n;
}

static NmSpec *mlp(size_t in, size_t hidden, size_t out, NmActivation last) {
  NmSpec *s = nm_spec_new((NmShape){.ndim = 1, .dims = {in}});
  TEST_ASSERT_EQUAL(NM_STATUS_OK, nm_spec_dense(s, hidden, NM_ACT_TANH));
  TEST_ASSERT_EQUAL(NM_STATUS_OK, nm_spec_dense(s, out, last));
  return s;
}

static float *weights_of(const NmNetwork *n, size_t *count) {
  *count = nm_network_parameter_count(n);
  float *w = malloc(*count * sizeof(float));
  TEST_ASSERT_EQUAL_MESSAGE(NM_STATUS_OK, nm_network_get_weights(n, w, *count),
                            nm_last_error());
  return w;
}

static void predict_into(const NmNetwork *n, NmTensor x, float *out,
                         size_t count) {
  NmTensor p;
  TEST_ASSERT_EQUAL_MESSAGE(NM_STATUS_OK, nm_network_predict(n, x, &p),
                            nm_last_error());
  TEST_ASSERT_EQUAL_size_t(count, nm_tensor_numel(&p));
  memcpy(out, p.data, count * sizeof(float));
  nm_tensor_free(&p);
}

/* ---- Flat weights ------------------------------------------------------ */

void test_weights_move_between_networks(void) {
  NmSpec *spec = mlp(3, 5, 2, NM_ACT_NONE);
  NmNetwork *a = build(spec, 1);
  NmNetwork *b = build(spec, 2);
  size_t count;
  float *w = weights_of(a, &count);
  TEST_ASSERT_EQUAL_size_t(3 * 5 + 5 + 5 * 2 + 2, count);

  float x[6] = {0.1f, -0.2f, 0.3f, 1.0f, 0.5f, -1.0f};
  float pa[4], pb[4];
  predict_into(a, nm_tensor_2d(x, 2, 3), pa, 4);
  predict_into(b, nm_tensor_2d(x, 2, 3), pb, 4);
  TEST_ASSERT_TRUE(memcmp(pa, pb, sizeof(pa)) != 0);
  TEST_ASSERT_EQUAL_MESSAGE(NM_STATUS_OK, nm_network_set_weights(b, w, count),
                            nm_last_error());
  predict_into(b, nm_tensor_2d(x, 2, 3), pb, 4);
  TEST_ASSERT_EQUAL_FLOAT_ARRAY(pa, pb, 4);

  /* Layer order: weights of layer 1, its bias, then layer 2. Zero all but
   * the last bias: the output is that bias. */
  memset(w, 0, count * sizeof(float));
  w[count - 2] = 0.25f;
  w[count - 1] = -0.5f;
  TEST_ASSERT_EQUAL(NM_STATUS_OK, nm_network_set_weights(b, w, count));
  predict_into(b, nm_tensor_2d(x, 2, 3), pb, 4);
  TEST_ASSERT_EQUAL_FLOAT(0.25f, pb[0]);
  TEST_ASSERT_EQUAL_FLOAT(-0.5f, pb[1]);

  TEST_ASSERT_EQUAL(NM_STATUS_INVALID_ARGUMENT,
                    nm_network_set_weights(b, w, count - 1));
  TEST_ASSERT_NOT_NULL(strstr(nm_last_error(), "values"));
  free(w);
  nm_network_free(a);
  nm_network_free(b);
  nm_spec_free(spec);
}

/* ---- Input gradient ------------------------------------------------------ */

/* Compares nm_network_input_gradient with central differences of
 * sum(G * f(x)). */
static void check_input_gradient(NmNetwork *n, size_t rows, size_t in_cols,
                                 size_t out_cols, const size_t *in_dims,
                                 size_t in_ndim) {
  float *x = malloc(rows * in_cols * sizeof(float));
  float *g = malloc(rows * out_cols * sizeof(float));
  for (size_t i = 0; i < rows * in_cols; ++i)
    x[i] = 2.0f * frand() - 1.0f;
  for (size_t i = 0; i < rows * out_cols; ++i)
    g[i] = 2.0f * frand() - 1.0f;
  NmTensor xt = {.data = x, .ndim = in_ndim};
  memcpy(xt.dims, in_dims, in_ndim * sizeof(size_t));
  NmTensor gt = nm_tensor_2d(g, rows, out_cols);
  NmTensor grad;
  TEST_ASSERT_EQUAL_MESSAGE(NM_STATUS_OK,
                            nm_network_input_gradient(n, xt, &gt, &grad),
                            nm_last_error());
  TEST_ASSERT_EQUAL_size_t(in_ndim, grad.ndim);
  TEST_ASSERT_EQUAL_size_t(rows * in_cols, nm_tensor_numel(&grad));

  float *plus = malloc(rows * out_cols * sizeof(float));
  float *minus = malloc(rows * out_cols * sizeof(float));
  const float eps = 1e-3f;
  for (size_t j = 0; j < rows * in_cols; ++j) {
    float keep = x[j];
    x[j] = keep + eps;
    predict_into(n, xt, plus, rows * out_cols);
    x[j] = keep - eps;
    predict_into(n, xt, minus, rows * out_cols);
    x[j] = keep;
    double numeric = 0.0;
    for (size_t k = 0; k < rows * out_cols; ++k)
      numeric += (double)g[k] * ((double)plus[k] - (double)minus[k]);
    numeric /= 2.0 * eps;
    TEST_ASSERT_FLOAT_WITHIN(2e-3f + 2e-2f * fabsf((float)numeric),
                             (float)numeric, grad.data[j]);
  }
  free(plus);
  free(minus);
  nm_tensor_free(&grad);
  free(x);
  free(g);
}

void test_input_gradient_matches_finite_differences_dense(void) {
  NmSpec *spec = mlp(4, 6, 3, NM_ACT_NONE);
  NmNetwork *n = build(spec, 3);
  check_input_gradient(n, 5, 4, 3, (size_t[]){5, 4}, 2);
  nm_network_free(n);
  nm_spec_free(spec);
}

void test_input_gradient_through_softmax_and_sigmoid(void) {
  NmSpec *spec = mlp(3, 5, 4, NM_ACT_SOFTMAX);
  NmNetwork *n = build(spec, 4);
  check_input_gradient(n, 3, 3, 4, (size_t[]){3, 3}, 2);
  nm_network_free(n);
  nm_spec_free(spec);
  spec = mlp(3, 5, 2, NM_ACT_SIGMOID);
  n = build(spec, 5);
  check_input_gradient(n, 3, 3, 2, (size_t[]){3, 3}, 2);
  nm_network_free(n);
  nm_spec_free(spec);
}

void test_input_gradient_matches_finite_differences_cnn(void) {
  NmSpec *s = nm_spec_new((NmShape){.ndim = 3, .dims = {1, 6, 6}});
  TEST_ASSERT_EQUAL(NM_STATUS_OK, nm_spec_conv2d(s, 2, 3, 1, 1, NM_ACT_TANH));
  TEST_ASSERT_EQUAL(NM_STATUS_OK, nm_spec_maxpool2d(s, 2, 2));
  TEST_ASSERT_EQUAL(NM_STATUS_OK, nm_spec_flatten(s));
  TEST_ASSERT_EQUAL(NM_STATUS_OK, nm_spec_dense(s, 2, NM_ACT_NONE));
  NmNetwork *n = build(s, 6);
  check_input_gradient(n, 2, 36, 2, (size_t[]){2, 1, 6, 6}, 4);
  nm_network_free(n);
  nm_spec_free(s);
}

void test_input_gradient_changes_nothing_and_defaults_to_ones(void) {
  NmSpec *spec = mlp(2, 4, 1, NM_ACT_NONE);
  NmNetwork *n = build(spec, 7);
  size_t count;
  float *before = weights_of(n, &count);
  float x[2] = {0.3f, -0.7f};
  float ones[1] = {1.0f};
  NmTensor a, b;
  TEST_ASSERT_EQUAL(NM_STATUS_OK,
                    nm_network_input_gradient(n, nm_tensor_2d(x, 1, 2), NULL, &a));
  NmTensor gt = nm_tensor_2d(ones, 1, 1);
  TEST_ASSERT_EQUAL(NM_STATUS_OK,
                    nm_network_input_gradient(n, nm_tensor_2d(x, 1, 2), &gt, &b));
  TEST_ASSERT_EQUAL_FLOAT_ARRAY(b.data, a.data, 2);
  float *after = weights_of(n, &count);
  TEST_ASSERT_EQUAL_MEMORY(before, after, count * sizeof(float));
  /* Wrong gradient width. */
  float two[2] = {1.0f, 1.0f};
  NmTensor bad = nm_tensor_2d(two, 1, 2);
  NmTensor c;
  TEST_ASSERT_EQUAL(NM_STATUS_INVALID_ARGUMENT,
                    nm_network_input_gradient(n, nm_tensor_2d(x, 1, 2), &bad, &c));
  nm_tensor_free(&a);
  nm_tensor_free(&b);
  free(before);
  free(after);
  nm_network_free(n);
  nm_spec_free(spec);
}

/* ---- Training steps and losses ------------------------------------------ */

enum { N = 32 };
static float g_x[N * 2], g_y[N];

static void regression_data(void) {
  for (size_t i = 0; i < N; ++i) {
    g_x[i * 2] = 2.0f * frand() - 1.0f;
    g_x[i * 2 + 1] = 2.0f * frand() - 1.0f;
    g_y[i] = 0.5f * g_x[i * 2] - g_x[i * 2 + 1] * g_x[i * 2 + 1];
  }
}

void test_train_step_equals_one_full_batch_epoch(void) {
  regression_data();
  NmSpec *spec = mlp(2, 8, 1, NM_ACT_NONE);
  NmNetwork *a = build(spec, 11);
  NmNetwork *b = build(spec, 11);
  NmFitOptions f = nm_fit_options_default();
  f.optimizer = NM_OPT_ADAM;
  f.learning_rate = 0.01f;
  f.epochs = 1;
  f.batch_size = N;
  f.shuffle = false;
  NmTensor yt = nm_tensor_2d(g_y, N, 1);
  for (int step = 0; step < 5; ++step) {
    TEST_ASSERT_EQUAL(NM_STATUS_OK,
                      nm_network_fit(a, nm_tensor_2d(g_x, N, 2), &yt, &f, NULL, NULL));
    float loss = -1.0f;
    TEST_ASSERT_EQUAL_MESSAGE(
        NM_STATUS_OK,
        nm_network_train_step(b, nm_tensor_2d(g_x, N, 2), &yt, &f, &loss),
        nm_last_error());
    TEST_ASSERT_TRUE(loss >= 0.0f);
  }
  float pa[N], pb[N];
  predict_into(a, nm_tensor_2d(g_x, N, 2), pa, N);
  predict_into(b, nm_tensor_2d(g_x, N, 2), pb, N);
  TEST_ASSERT_EQUAL_FLOAT_ARRAY(pa, pb, N);

  /* The reported loss is the one before the update. */
  NmMetrics m;
  TEST_ASSERT_EQUAL(NM_STATUS_OK, nm_network_evaluate(b, nm_tensor_2d(g_x, N, 2),
                                                      yt, NM_LOSS_MSE, &m));
  float loss = 0.0f;
  TEST_ASSERT_EQUAL(NM_STATUS_OK,
                    nm_network_train_step(b, nm_tensor_2d(g_x, N, 2), &yt, &f, &loss));
  TEST_ASSERT_EQUAL_FLOAT(m.loss, loss);
  nm_network_free(a);
  nm_network_free(b);
  nm_spec_free(spec);
}

/* Half the squared error per row, averaged over rows: the gradient the
 * built-in MSE training uses. */
static float half_mse(const NmTensor *p, const NmTensor *t, NmTensor *g,
                      void *user) {
  int *calls = user;
  if (calls)
    (*calls)++;
  size_t rows = p->dims[0], cols = p->dims[1];
  double loss = 0.0;
  for (size_t i = 0; i < rows * cols; ++i) {
    float d = p->data[i] - t->data[i];
    loss += 0.5 * d * d;
    g->data[i] = d / (float)rows;
  }
  return (float)(loss / (double)rows);
}

void test_own_loss_trains_like_the_built_in_gradient(void) {
  regression_data();
  NmSpec *spec = mlp(2, 8, 1, NM_ACT_NONE);
  NmNetwork *a = build(spec, 12);
  NmNetwork *b = build(spec, 12);
  NmFitOptions f = nm_fit_options_default();
  f.loss = NM_LOSS_MSE;
  f.epochs = 3;
  f.batch_size = 8;
  f.shuffle = false;
  NmTensor yt = nm_tensor_2d(g_y, N, 1);
  TEST_ASSERT_EQUAL(NM_STATUS_OK,
                    nm_network_fit(a, nm_tensor_2d(g_x, N, 2), &yt, &f, NULL, NULL));
  int calls = 0;
  f.loss_fn = half_mse;
  f.loss_user = &calls;
  TEST_ASSERT_EQUAL_MESSAGE(
      NM_STATUS_OK, nm_network_fit(b, nm_tensor_2d(g_x, N, 2), &yt, &f, NULL, NULL),
      nm_last_error());
  TEST_ASSERT_EQUAL_INT(3 * N / 8, calls);
  float pa[N], pb[N];
  predict_into(a, nm_tensor_2d(g_x, N, 2), pa, N);
  predict_into(b, nm_tensor_2d(g_x, N, 2), pb, N);
  for (size_t i = 0; i < N; ++i)
    TEST_ASSERT_FLOAT_WITHIN(1e-5f, pa[i], pb[i]);
  nm_network_free(a);
  nm_network_free(b);
  nm_spec_free(spec);
}

/* Targets with two columns: the value and a weight for the row. */
static float weighted_mse(const NmTensor *p, const NmTensor *t, NmTensor *g,
                          void *user) {
  (void)user;
  size_t rows = p->dims[0];
  double loss = 0.0;
  for (size_t i = 0; i < rows; ++i) {
    float d = p->data[i] - t->data[2 * i];
    float w = t->data[2 * i + 1];
    loss += w * d * d;
    g->data[i] = 2.0f * w * d / (float)rows;
  }
  return (float)(loss / (double)rows);
}

static int lowest(const NmProgress *p, void *user) {
  float *v = user;
  if (p->epoch == 1)
    v[0] = p->loss;
  v[1] = p->loss;
  return 0;
}

void test_own_loss_takes_targets_of_any_width(void) {
  regression_data();
  float t[N * 2];
  for (size_t i = 0; i < N; ++i) {
    t[2 * i] = g_y[i];
    t[2 * i + 1] = i % 2 ? 2.0f : 0.5f;
  }
  NmSpec *spec = mlp(2, 8, 1, NM_ACT_NONE);
  NmNetwork *n = build(spec, 13);
  NmFitOptions f = nm_fit_options_default();
  f.optimizer = NM_OPT_ADAM;
  f.learning_rate = 0.02f;
  f.epochs = 150;
  f.loss_fn = weighted_mse;
  NmTensor tt = nm_tensor_2d(t, N, 2);
  float trace[2] = {0};
  TEST_ASSERT_EQUAL_MESSAGE(
      NM_STATUS_OK,
      nm_network_fit(n, nm_tensor_2d(g_x, N, 2), &tt, &f, lowest, trace),
      nm_last_error());
  TEST_ASSERT_TRUE(trace[1] < 0.2f * trace[0]);
  nm_network_free(n);
  nm_spec_free(spec);
}

static float broken(const NmTensor *p, const NmTensor *t, NmTensor *g,
                    void *user) {
  (void)p;
  (void)t;
  (void)g;
  (void)user;
  return NAN;
}

void test_own_loss_can_stop_training(void) {
  regression_data();
  NmSpec *spec = mlp(2, 4, 1, NM_ACT_NONE);
  NmNetwork *n = build(spec, 14);
  NmFitOptions f = nm_fit_options_default();
  f.loss_fn = broken;
  NmTensor yt = nm_tensor_2d(g_y, N, 1);
  TEST_ASSERT_EQUAL(NM_STATUS_INVALID_ARGUMENT,
                    nm_network_fit(n, nm_tensor_2d(g_x, N, 2), &yt, &f, NULL, NULL));
  TEST_ASSERT_NOT_NULL(strstr(nm_last_error(), "non-finite"));
  TEST_ASSERT_EQUAL(NM_STATUS_INVALID_ARGUMENT,
                    nm_network_train_step(n, nm_tensor_2d(g_x, N, 2), &yt, &f, NULL));
  TEST_ASSERT_NOT_NULL(strstr(nm_last_error(), "non-finite"));
  /* The next plain fit uses the built-in loss again. */
  f.loss_fn = NULL;
  TEST_ASSERT_EQUAL(NM_STATUS_OK,
                    nm_network_fit(n, nm_tensor_2d(g_x, N, 2), &yt, &f, NULL, NULL));
  nm_network_free(n);
  nm_spec_free(spec);
}

/* ---- Weight decay and clipping ----------------------------------------- */

static float zero_grad(const NmTensor *p, const NmTensor *t, NmTensor *g,
                       void *user) {
  (void)p;
  (void)t;
  (void)g;
  (void)user;
  return 0.0f;
}

static float huge_grad(const NmTensor *p, const NmTensor *t, NmTensor *g,
                       void *user) {
  (void)t;
  (void)user;
  for (size_t i = 0; i < nm_tensor_numel(p); ++i)
    g->data[i] = 1e4f;
  return 1.0f;
}

void test_weight_decay_shrinks_weights_not_biases(void) {
  NmSpec *spec = mlp(2, 3, 1, NM_ACT_NONE);
  NmNetwork *n = build(spec, 15);
  size_t count;
  float *w = weights_of(n, &count);
  for (size_t i = 0; i < count; ++i)
    w[i] = 1.0f; /* biases too, to see that they stay */
  TEST_ASSERT_EQUAL(NM_STATUS_OK, nm_network_set_weights(n, w, count));
  NmFitOptions f = nm_fit_options_default();
  f.optimizer = NM_OPT_SGD;
  f.learning_rate = 0.1f;
  f.weight_decay = 0.5f;
  f.loss_fn = zero_grad;
  float x[2] = {1.0f, 2.0f};
  TEST_ASSERT_EQUAL_MESSAGE(
      NM_STATUS_OK, nm_network_train_step(n, nm_tensor_2d(x, 1, 2), NULL, &f, NULL),
      nm_last_error());
  float *after = weights_of(n, &count);
  /* Layout: W1 (2x3), b1 (3), W2 (3x1), b2 (1). */
  for (size_t i = 0; i < count; ++i) {
    bool bias = (i >= 6 && i < 9) || i == count - 1;
    TEST_ASSERT_EQUAL_FLOAT(bias ? 1.0f : 0.95f, after[i]);
  }
  free(w);
  free(after);
  nm_network_free(n);
  nm_spec_free(spec);
}

void test_clip_norm_limits_every_tensor_update(void) {
  NmSpec *spec = mlp(2, 3, 1, NM_ACT_NONE);
  NmNetwork *n = build(spec, 16);
  size_t count;
  float *before = weights_of(n, &count);
  NmFitOptions f = nm_fit_options_default();
  f.optimizer = NM_OPT_SGD;
  f.learning_rate = 1.0f;
  f.clip_norm = 0.01f;
  f.loss_fn = huge_grad;
  float x[4] = {1.0f, 2.0f, -1.0f, 0.5f};
  TEST_ASSERT_EQUAL(NM_STATUS_OK,
                    nm_network_train_step(n, nm_tensor_2d(x, 2, 2), NULL, &f, NULL));
  float *after = weights_of(n, &count);
  const size_t sizes[4] = {6, 3, 3, 1};
  size_t at = 0;
  for (size_t t = 0; t < 4; ++t) {
    double sq = 0.0;
    for (size_t i = 0; i < sizes[t]; ++i, ++at)
      sq += (double)(after[at] - before[at]) * (after[at] - before[at]);
    TEST_ASSERT_TRUE(sqrt(sq) <= 0.01 * 1.001);
    TEST_ASSERT_TRUE(sqrt(sq) > 0.005);
  }
  free(before);
  free(after);
  nm_network_free(n);
  nm_spec_free(spec);
}

void test_regularization_rejects_negative_values(void) {
  NmSpec *spec = mlp(2, 3, 1, NM_ACT_NONE);
  NmNetwork *n = build(spec, 17);
  NmFitOptions f = nm_fit_options_default();
  f.weight_decay = -1.0f;
  float x[2] = {1.0f, 2.0f};
  TEST_ASSERT_EQUAL(NM_STATUS_INVALID_ARGUMENT,
                    nm_network_train_step(n, nm_tensor_2d(x, 1, 2), NULL, &f, NULL));
  TEST_ASSERT_NOT_NULL(strstr(nm_last_error(), "weight_decay"));
  nm_network_free(n);
  nm_spec_free(spec);
}

/* MSE on a Softmax output used to skip the Softmax derivative. */
void test_mse_on_softmax_output_learns(void) {
  enum { M = 40 };
  float x[M * 2], y[M * 2];
  for (size_t i = 0; i < M; ++i) {
    size_t c = i % 2;
    x[2 * i] = (c ? 1.0f : -1.0f) + 0.2f * frand();
    x[2 * i + 1] = (c ? -1.0f : 1.0f) + 0.2f * frand();
    y[2 * i] = c == 0;
    y[2 * i + 1] = c == 1;
  }
  NmSpec *spec = mlp(2, 6, 2, NM_ACT_SOFTMAX);
  NmNetwork *n = build(spec, 18);
  NmFitOptions f = nm_fit_options_default();
  f.loss = NM_LOSS_MSE;
  f.learning_rate = 0.5f;
  f.epochs = 60;
  NmTensor yt = nm_tensor_2d(y, M, 2);
  NmMetrics before, after;
  TEST_ASSERT_EQUAL(NM_STATUS_OK, nm_network_evaluate(n, nm_tensor_2d(x, M, 2), yt,
                                                      NM_LOSS_MSE, &before));
  TEST_ASSERT_EQUAL(NM_STATUS_OK,
                    nm_network_fit(n, nm_tensor_2d(x, M, 2), &yt, &f, NULL, NULL));
  TEST_ASSERT_EQUAL(NM_STATUS_OK, nm_network_evaluate(n, nm_tensor_2d(x, M, 2), yt,
                                                      NM_LOSS_MSE, &after));
  TEST_ASSERT_TRUE(after.loss < 0.5f * before.loss);
  nm_network_free(n);
  nm_spec_free(spec);
}

/* ---- Data -------------------------------------------------------------- */

static const char *temp_path(const char *name) {
  static char path[512];
  const char *dir = getenv("TEST_TMPDIR");
  snprintf(path, sizeof(path), "%s/%s", dir ? dir : "/tmp", name);
  return path;
}

static void write_text(const char *path, const char *text) {
  FILE *f = fopen(path, "wb");
  TEST_ASSERT_NOT_NULL(f);
  fputs(text, f);
  fclose(f);
}

void test_csv_with_header_semicolons_and_comments(void) {
  const char *path = temp_path("a.csv");
  write_text(path, "x1; x2 ;label\r\n"
                   "# a comment\n"
                   "1.5;-2;0\n"
                   "\n"
                   "3e-1; \"4\" ;2\n"
                   "0;0;1");
  NmTensor t;
  TEST_ASSERT_EQUAL_MESSAGE(NM_STATUS_OK, nm_data_load_csv(path, 0, &t),
                            nm_last_error());
  TEST_ASSERT_EQUAL_size_t(2, t.ndim);
  TEST_ASSERT_EQUAL_size_t(3, t.dims[0]);
  TEST_ASSERT_EQUAL_size_t(3, t.dims[1]);
  const float want[9] = {1.5f, -2.0f, 0.0f, 0.3f, 4.0f, 2.0f, 0.0f, 0.0f, 1.0f};
  TEST_ASSERT_EQUAL_FLOAT_ARRAY(want, t.data, 9);

  NmTensor x, labels, y;
  TEST_ASSERT_EQUAL(NM_STATUS_OK, nm_data_columns(&t, 0, 2, &x));
  TEST_ASSERT_EQUAL(NM_STATUS_OK, nm_data_columns(&t, 2, 1, &labels));
  TEST_ASSERT_EQUAL_size_t(2, x.dims[1]);
  TEST_ASSERT_EQUAL_FLOAT(4.0f, x.data[3]);
  TEST_ASSERT_EQUAL(NM_STATUS_OK, nm_data_one_hot(&labels, 0, &y));
  TEST_ASSERT_EQUAL_size_t(3, y.dims[1]);
  const float hot[9] = {1, 0, 0, 0, 0, 1, 0, 1, 0};
  TEST_ASSERT_EQUAL_FLOAT_ARRAY(hot, y.data, 9);
  NmTensor bad;
  TEST_ASSERT_EQUAL(NM_STATUS_INVALID_ARGUMENT, nm_data_one_hot(&labels, 2, &bad));
  TEST_ASSERT_EQUAL(NM_STATUS_INVALID_ARGUMENT, nm_data_columns(&t, 2, 2, &bad));
  nm_tensor_free(&t);
  nm_tensor_free(&x);
  nm_tensor_free(&labels);
  nm_tensor_free(&y);
}

void test_csv_errors_name_the_line(void) {
  const char *path = temp_path("b.csv");
  NmTensor t;
  write_text(path, "1,2\n3,x\n");
  TEST_ASSERT_EQUAL(NM_STATUS_FORMAT_ERROR, nm_data_load_csv(path, ',', &t));
  TEST_ASSERT_NOT_NULL(strstr(nm_last_error(), "line 2 column 2"));
  write_text(path, "1,2\n3,4,5\n");
  TEST_ASSERT_EQUAL(NM_STATUS_FORMAT_ERROR, nm_data_load_csv(path, ',', &t));
  TEST_ASSERT_NOT_NULL(strstr(nm_last_error(), "line 2 has 3 values"));
  write_text(path, "a,b\n");
  TEST_ASSERT_EQUAL(NM_STATUS_FORMAT_ERROR, nm_data_load_csv(path, ',', &t));
  TEST_ASSERT_EQUAL(NM_STATUS_IO_ERROR,
                    nm_data_load_csv(temp_path("missing.csv"), ',', &t));
}

void test_standardize_and_apply_to_test_data(void) {
  float train[6] = {1, 10, 3, 10, 5, 10}; /* second column constant */
  NmTensor t = nm_tensor_2d(train, 3, 2);
  float mean[2], std[2];
  TEST_ASSERT_EQUAL(NM_STATUS_OK, nm_data_standardize(&t, mean, std));
  TEST_ASSERT_EQUAL_FLOAT(3.0f, mean[0]);
  TEST_ASSERT_EQUAL_FLOAT(sqrtf(8.0f / 3.0f), std[0]);
  TEST_ASSERT_EQUAL_FLOAT(1.0f, std[1]);
  TEST_ASSERT_FLOAT_WITHIN(1e-6f, 0.0f, train[2]);
  TEST_ASSERT_FLOAT_WITHIN(1e-6f, 0.0f, train[1]);
  float test[2] = {3, 12};
  NmTensor u = nm_tensor_2d(test, 1, 2);
  TEST_ASSERT_EQUAL(NM_STATUS_OK, nm_data_standardize_with(&u, mean, std));
  TEST_ASSERT_FLOAT_WITHIN(1e-6f, 0.0f, test[0]);
  TEST_ASSERT_EQUAL_FLOAT(2.0f, test[1]);
}

void test_shuffle_keeps_pairs_and_is_reproducible(void) {
  enum { R = 20 };
  float x[R * 2], y[R], x2[R * 2], y2[R];
  for (size_t i = 0; i < R; ++i) {
    x[2 * i] = (float)i;
    x[2 * i + 1] = (float)i + 0.5f;
    y[i] = (float)i * 10.0f;
  }
  memcpy(x2, x, sizeof(x));
  memcpy(y2, y, sizeof(y));
  NmTensor xt = nm_tensor_2d(x, R, 2), yt = nm_tensor_2d(y, R, 1);
  NmTensor xt2 = nm_tensor_2d(x2, R, 2), yt2 = nm_tensor_2d(y2, R, 1);
  TEST_ASSERT_EQUAL(NM_STATUS_OK, nm_data_shuffle(&xt, &yt, 5));
  TEST_ASSERT_EQUAL(NM_STATUS_OK, nm_data_shuffle(&xt2, &yt2, 5));
  TEST_ASSERT_EQUAL_FLOAT_ARRAY(x, x2, R * 2);
  bool moved = false;
  float sum = 0.0f;
  for (size_t i = 0; i < R; ++i) {
    TEST_ASSERT_EQUAL_FLOAT(x[2 * i] + 0.5f, x[2 * i + 1]);
    TEST_ASSERT_EQUAL_FLOAT(x[2 * i] * 10.0f, y[i]);
    moved |= x[2 * i] != (float)i;
    sum += x[2 * i];
  }
  TEST_ASSERT_TRUE(moved);
  TEST_ASSERT_EQUAL_FLOAT(190.0f, sum);
  float short_y[3] = {0};
  NmTensor bad = nm_tensor_2d(short_y, 3, 1);
  TEST_ASSERT_EQUAL(NM_STATUS_INVALID_ARGUMENT, nm_data_shuffle(&xt, &bad, 1));
}

/* The convolutional training path takes the caller's loss too. */
void test_own_loss_on_a_cnn(void) {
  enum { R = 6 };
  float x[R * 16], y[R * 2];
  for (size_t i = 0; i < R * 16; ++i)
    x[i] = 2.0f * frand() - 1.0f;
  for (size_t i = 0; i < R * 2; ++i)
    y[i] = frand();
  NmSpec *s = nm_spec_new((NmShape){.ndim = 3, .dims = {1, 4, 4}});
  TEST_ASSERT_EQUAL(NM_STATUS_OK, nm_spec_conv2d(s, 2, 3, 1, 1, NM_ACT_TANH));
  TEST_ASSERT_EQUAL(NM_STATUS_OK, nm_spec_flatten(s));
  TEST_ASSERT_EQUAL(NM_STATUS_OK, nm_spec_dense(s, 2, NM_ACT_NONE));
  NmNetwork *a = build(s, 19);
  NmNetwork *b = build(s, 19);
  NmTensor xt = {.data = x, .ndim = 4, .dims = {R, 1, 4, 4}};
  NmTensor yt = nm_tensor_2d(y, R, 2);
  NmFitOptions f = nm_fit_options_default();
  f.loss = NM_LOSS_MSE;
  for (int i = 0; i < 3; ++i)
    TEST_ASSERT_EQUAL(NM_STATUS_OK, nm_network_train_step(a, xt, &yt, &f, NULL));
  f.loss_fn = half_mse;
  for (int i = 0; i < 3; ++i)
    TEST_ASSERT_EQUAL_MESSAGE(NM_STATUS_OK,
                              nm_network_train_step(b, xt, &yt, &f, NULL),
                              nm_last_error());
  float pa[R * 2], pb[R * 2];
  predict_into(a, xt, pa, R * 2);
  predict_into(b, xt, pb, R * 2);
  for (size_t i = 0; i < R * 2; ++i)
    TEST_ASSERT_FLOAT_WITHIN(1e-5f, pa[i], pb[i]);
  nm_network_free(a);
  nm_network_free(b);
  nm_spec_free(s);
}

void test_built_in_loss_rejects_targets_of_the_wrong_width(void) {
  regression_data();
  float wide[N * 3] = {0};
  NmSpec *spec = mlp(2, 4, 1, NM_ACT_NONE);
  NmNetwork *n = build(spec, 20);
  NmTensor yt = nm_tensor_2d(wide, N, 3);
  NmFitOptions f = nm_fit_options_default();
  f.epochs = 1;
  TEST_ASSERT_EQUAL(NM_STATUS_INVALID_ARGUMENT,
                    nm_network_fit(n, nm_tensor_2d(g_x, N, 2), &yt, &f, NULL, NULL));
  TEST_ASSERT_EQUAL(NM_STATUS_INVALID_ARGUMENT,
                    nm_network_train_step(n, nm_tensor_2d(g_x, N, 2), &yt, &f, NULL));
  nm_network_free(n);
  nm_spec_free(spec);
}

/* ---- Review follow-ups -------------------------------------------------- */

void test_csv_first_line_is_data_or_error_not_silently_header(void) {
  const char *path = temp_path("c.csv");
  NmTensor t;
  /* A UTF-8 byte order mark is not part of the first number. */
  write_text(path, "\xEF\xBB\xBF" "1,2\n3,4\n");
  TEST_ASSERT_EQUAL_MESSAGE(NM_STATUS_OK, nm_data_load_csv(path, 0, &t),
                            nm_last_error());
  TEST_ASSERT_EQUAL_size_t(2, t.dims[0]);
  TEST_ASSERT_EQUAL_FLOAT(1.0f, t.data[0]);
  nm_tensor_free(&t);
  /* A typo in the first row is an error, not a header. */
  write_text(path, "1,2x\n3,4\n");
  TEST_ASSERT_EQUAL(NM_STATUS_FORMAT_ERROR, nm_data_load_csv(path, 0, &t));
  TEST_ASSERT_NOT_NULL(strstr(nm_last_error(), "line 1 column 2"));
  /* Underflow reads as a tiny number; nan, inf and hex are rejected. */
  write_text(path, "1e-40,2\n");
  TEST_ASSERT_EQUAL_MESSAGE(NM_STATUS_OK, nm_data_load_csv(path, 0, &t),
                            nm_last_error());
  TEST_ASSERT_EQUAL_size_t(1, t.dims[0]);
  TEST_ASSERT_TRUE(t.data[0] >= 0.0f && t.data[0] < 1e-30f);
  nm_tensor_free(&t);
  write_text(path, "1,2\nnan,4\n");
  TEST_ASSERT_EQUAL(NM_STATUS_FORMAT_ERROR, nm_data_load_csv(path, 0, &t));
  write_text(path, "1,2\n3,inf\n");
  TEST_ASSERT_EQUAL(NM_STATUS_FORMAT_ERROR, nm_data_load_csv(path, 0, &t));
  write_text(path, "1,2\n0x10,4\n");
  TEST_ASSERT_EQUAL(NM_STATUS_FORMAT_ERROR, nm_data_load_csv(path, 0, &t));
}

void test_csv_ignores_the_program_locale(void) {
  const char *path = temp_path("d.csv");
  write_text(path, "1.5,2\n3,4\n");
  const char *names[] = {"de_DE.UTF-8", "de_DE", "fr_FR.UTF-8"};
  bool switched = false;
  for (size_t i = 0; i < 3 && !switched; ++i)
    switched = setlocale(LC_NUMERIC, names[i]) != NULL;
  NmTensor t;
  NmStatus status = nm_data_load_csv(path, 0, &t);
  setlocale(LC_NUMERIC, "C");
  if (!switched)
    TEST_IGNORE_MESSAGE("no comma-decimal locale installed");
  TEST_ASSERT_EQUAL_MESSAGE(NM_STATUS_OK, status, nm_last_error());
  TEST_ASSERT_EQUAL_size_t(2, t.dims[0]);
  TEST_ASSERT_EQUAL_FLOAT(1.5f, t.data[0]);
  nm_tensor_free(&t);
}

void test_hidden_softmax_is_rejected(void) {
  NmSpec *s = nm_spec_new((NmShape){.ndim = 1, .dims = {3}});
  TEST_ASSERT_EQUAL(NM_STATUS_OK, nm_spec_dense(s, 4, NM_ACT_SOFTMAX));
  TEST_ASSERT_EQUAL(NM_STATUS_OK, nm_spec_dense(s, 2, NM_ACT_NONE));
  NmNetwork *n = build(s, 21);
  float x[3] = {0.1f, -0.2f, 0.3f}, y[2] = {0.0f, 1.0f}, g[3];
  NmTensor yt = nm_tensor_2d(y, 1, 2);
  NmTensor gt = nm_tensor_2d(g, 1, 3);
  NmFitOptions f = nm_fit_options_default();
  TEST_ASSERT_EQUAL(NM_STATUS_UNSUPPORTED_TYPE,
                    nm_network_input_gradient(n, nm_tensor_2d(x, 1, 3), NULL, &gt));
  TEST_ASSERT_EQUAL(NM_STATUS_UNSUPPORTED_TYPE,
                    nm_network_train_step(n, nm_tensor_2d(x, 1, 3), &yt, &f, NULL));
  nm_network_free(n);
  nm_spec_free(s);
}

void test_infinite_weight_decay_is_rejected(void) {
  NmSpec *spec = mlp(2, 3, 1, NM_ACT_NONE);
  NmNetwork *n = build(spec, 22);
  NmFitOptions f = nm_fit_options_default();
  f.weight_decay = INFINITY;
  float x[2] = {1.0f, 2.0f};
  TEST_ASSERT_EQUAL(NM_STATUS_INVALID_ARGUMENT,
                    nm_network_train_step(n, nm_tensor_2d(x, 1, 2), NULL, &f, NULL));
  TEST_ASSERT_NOT_NULL(strstr(nm_last_error(), "weight_decay"));
  nm_network_free(n);
  nm_spec_free(spec);
}

static float nan_grad(const NmTensor *p, const NmTensor *t, NmTensor *g,
                      void *user) {
  (void)t;
  (void)user;
  g->data[nm_tensor_numel(p) - 1] = NAN;
  return 1.0f;
}

void test_own_loss_with_non_finite_gradient_stops_training(void) {
  regression_data();
  NmSpec *spec = mlp(2, 4, 1, NM_ACT_NONE);
  NmNetwork *n = build(spec, 23);
  size_t count;
  float *before = weights_of(n, &count);
  NmFitOptions f = nm_fit_options_default();
  f.loss_fn = nan_grad;
  NmTensor yt = nm_tensor_2d(g_y, N, 1);
  TEST_ASSERT_EQUAL(NM_STATUS_INVALID_ARGUMENT,
                    nm_network_train_step(n, nm_tensor_2d(g_x, N, 2), &yt, &f, NULL));
  TEST_ASSERT_NOT_NULL(strstr(nm_last_error(), "gradient"));
  float *after = weights_of(n, &count);
  for (size_t i = 0; i < count; ++i)
    TEST_ASSERT_TRUE(isfinite(after[i]));
  free(before);
  free(after);
  nm_network_free(n);
  nm_spec_free(spec);
}
