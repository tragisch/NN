/*
 * Copyright (c) 2026 @tragisch <https://github.com/tragisch>
 * SPDX-License-Identifier: MIT
 *
 * This file is part of a project licensed under the MIT License.
 * See the LICENSE file in the root directory for details.
 */

/* A convolution graph that is not a layer chain runs on the interpreter, which
 * hands Conv2D and MaxPool2D to the mMatrix kernels. The graph is the
 * conformance case conv_relu_pool_dense followed by a multiplication with 1.0,
 * so its input and expected output are the conformance ones. */
#include "nm_engine_c.h"
#include "nm_import_graphir.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

#define UNITY_INCLUDE_FLOAT
#define TEST_CASE(...)
#include "unity.h"

void setUp(void) {}
void tearDown(void) {}

static float *read_floats(const char *path, size_t *count) {
  FILE *f = fopen(path, "rb");
  TEST_ASSERT_NOT_NULL_MESSAGE(f, path);
  fseek(f, 0, SEEK_END);
  long n = ftell(f);
  fseek(f, 0, SEEK_SET);
  float *values = malloc((size_t)n);
  TEST_ASSERT_EQUAL_size_t((size_t)n, fread(values, 1, (size_t)n, f));
  fclose(f);
  *count = (size_t)n / sizeof(float);
  return values;
}

void test_conv_graph_beyond_a_chain_matches_the_reference_output(void) {
  const char *dir = "app/nm_lib/tests/fixtures/";
  NmGraphModel *graph = NULL;
  TEST_ASSERT_EQUAL(NM_STATUS_OK,
                    nm_import_graphir_json("app/nm_lib/tests/fixtures/interp/"
                                           "conv_relu_pool_dense_scaled.graphir.json",
                                           &graph));
  NmEngineC *engine = nm_engine_c_create(NULL);
  TEST_ASSERT_EQUAL(NM_STATUS_OK, nm_engine_c_prepare_graph(engine, graph));

  char path[256];
  size_t in_count = 0, out_count = 0;
  snprintf(path, sizeof(path), "%sconformance/conv_relu_pool_dense.input.f32", dir);
  float *input = read_floats(path, &in_count);
  snprintf(path, sizeof(path), "%sconformance/conv_relu_pool_dense.expected.f32", dir);
  float *expected = read_floats(path, &out_count);

  /* two examples of 1 x 6 x 6 values */
  FloatMatrix x = {.rows = 2, .cols = in_count / 2, .capacity = in_count,
                   .values = input};
  FloatMatrix *y = NULL;
  TEST_ASSERT_EQUAL(NM_STATUS_OK, nm_engine_c_predict_graph(engine, graph, &x, &y));
  TEST_ASSERT_EQUAL_size_t(out_count, y->rows * y->cols);
  for (size_t i = 0; i < out_count; ++i)
    TEST_ASSERT_FLOAT_WITHIN(1e-4f, expected[i], y->values[i]);

  /* Only the interpreter refuses training, so this proves which path ran. */
  NmTrainConfig train = {.batch_size = 2, .learning_rate = 0.01f, .epochs = 1};
  TEST_ASSERT_NOT_EQUAL(NM_STATUS_OK,
                        nm_engine_c_fit_graph(engine, graph, &x, y, &train));

  sm_destroy(y);
  free(input);
  free(expected);
  nm_engine_c_free(engine);
  nm_graph_model_free(graph);
}

/* Writes `n` deterministic values in [-scale, scale] as a JSON array. */
static void write_values(FILE *f, size_t n, float scale, size_t seed) {
  fputc('[', f);
  for (size_t i = 0; i < n; ++i) {
    const float v = scale * ((float)(((i + seed) * 2654435761u) % 2001u) / 1000.0f - 1.0f);
    fprintf(f, i ? ",%.6g" : "%.6g", (double)v);
  }
  fputc(']', f);
}

static float value_at(size_t i, float scale, size_t seed) {
  return scale * ((float)(((i + seed) * 2654435761u) % 2001u) / 1000.0f - 1.0f);
}

/* A Conv2D large enough for mMatrix's GEMM path (64 -> 64 channels, 3x3 on
 * 16x16, about 9.4M multiply-adds): the GEMM path packs the weight into the
 * tensor's `extra` slot, which the interpreter must release after each call
 * (run under `leaks --atExit` or LSan to see a leak). The result must match a
 * direct convolution. */
void test_gemm_sized_conv_matches_direct_convolution_on_repeated_calls(void) {
  enum { N = 2, C = 64, H = 16, W = 16, F = 64, K = 3 };
  char path[] = "/tmp/nm_interp_conv_XXXXXX";
  int fd = mkstemp(path);
  TEST_ASSERT_TRUE(fd >= 0);
  FILE *f = fdopen(fd, "w");
  TEST_ASSERT_NOT_NULL(f);
  fprintf(f,
          "{\"format_version\":4,\"opset_version\":2,\"name\":\"big_conv\","
          "\"metadata\":{},\"inputs\":[0],\"outputs\":[4],\"values\":["
          "{\"id\":0,\"name\":\"input\",\"producer\":0,\"tensor\":{\"dtype\":"
          "\"float32\",\"shape\":[%d,%d,%d,%d],\"layout\":null,\"quantization\":"
          "null,\"name\":\"input\"},\"data\":null},",
          N, C, H, W);
  fprintf(f,
          "{\"id\":1,\"name\":\"w\",\"producer\":1,\"tensor\":{\"dtype\":"
          "\"float32\",\"shape\":[%d,%d,%d,%d],\"layout\":null,\"quantization\":"
          "null,\"name\":\"w\"},\"data\":{\"kind\":\"inline\","
          "\"storage_dtype\":\"float32\",\"values\":",
          F, C, K, K);
  write_values(f, (size_t)F * C * K * K, 0.05f, 7);
  fprintf(f,
          "}},{\"id\":2,\"name\":\"b\",\"producer\":2,\"tensor\":{\"dtype\":"
          "\"float32\",\"shape\":[%d],\"layout\":null,\"quantization\":null,"
          "\"name\":\"b\"},\"data\":{\"kind\":\"inline\",\"storage_dtype\":"
          "\"float32\",\"values\":",
          F);
  write_values(f, F, 0.1f, 3);
  fprintf(f,
          "}},{\"id\":3,\"name\":\"conv\",\"producer\":3,\"tensor\":{\"dtype\":"
          "\"float32\",\"shape\":[%d,%d,%d,%d],\"layout\":null,\"quantization\":"
          "null,\"name\":\"conv\"},\"data\":null},"
          "{\"id\":4,\"name\":\"scaled\",\"producer\":5,\"tensor\":{\"dtype\":"
          "\"float32\",\"shape\":[%d,%d,%d,%d],\"layout\":null,\"quantization\":"
          "null,\"name\":\"scaled\"},\"data\":null},"
          "{\"id\":5,\"name\":\"one\",\"producer\":4,\"tensor\":{\"dtype\":"
          "\"float32\",\"shape\":[1],\"layout\":null,\"quantization\":null,"
          "\"name\":\"one\"},\"data\":{\"kind\":\"inline\",\"storage_dtype\":"
          "\"float32\",\"values\":[1.0]}}],",
          N, F, H, W, N, F, H, W);
  fprintf(f,
          "\"nodes\":[{\"id\":0,\"name\":\"input\",\"operation\":\"Input\","
          "\"inputs\":[],\"outputs\":[0],\"attributes\":{},\"metadata\":{}},"
          "{\"id\":1,\"name\":\"w\",\"operation\":\"Constant\",\"inputs\":[],"
          "\"outputs\":[1],\"attributes\":{},\"metadata\":{}},"
          "{\"id\":2,\"name\":\"b\",\"operation\":\"Constant\",\"inputs\":[],"
          "\"outputs\":[2],\"attributes\":{},\"metadata\":{}},"
          "{\"id\":3,\"name\":\"conv\",\"operation\":\"Conv2D\",\"inputs\":"
          "[0,1,2],\"outputs\":[3],\"attributes\":{\"strides\":[1,1],\"pads\":"
          "[1,1,1,1],\"dilations\":[1,1],\"groups\":1},\"metadata\":{}},"
          "{\"id\":4,\"name\":\"one\",\"operation\":\"Constant\",\"inputs\":[],"
          "\"outputs\":[5],\"attributes\":{},\"metadata\":{}},"
          "{\"id\":5,\"name\":\"scaled\",\"operation\":\"Mul\",\"inputs\":"
          "[3,5],\"outputs\":[4],\"attributes\":{},\"metadata\":{}}]}");
  fclose(f);

  NmGraphModel *graph = NULL;
  NmStatus status = nm_import_graphir_json(path, &graph);
  unlink(path);
  TEST_ASSERT_EQUAL(NM_STATUS_OK, status);
  NmEngineC *engine = nm_engine_c_create(NULL);
  TEST_ASSERT_EQUAL(NM_STATUS_OK, nm_engine_c_prepare_graph(engine, graph));

  FloatMatrix *x = sm_create(N, C * H * W);
  TEST_ASSERT_NOT_NULL(x);
  for (size_t i = 0; i < (size_t)N * C * H * W; ++i)
    x->values[i] = value_at(i, 1.0f, 11);

  for (int call = 0; call < 3; ++call) {
    FloatMatrix *y = NULL;
    TEST_ASSERT_EQUAL(NM_STATUS_OK, nm_engine_c_predict_graph(engine, graph, x, &y));
    TEST_ASSERT_EQUAL_size_t((size_t)N * F * H * W, y->rows * y->cols);
    for (size_t n = 0; n < N; ++n)
      for (size_t o = 0; o < F; o += 13)
        for (size_t r = 0; r < H; r += 5)
          for (size_t c = 0; c < W; c += 3) {
            double sum = value_at(o, 0.1f, 3);
            for (size_t ci = 0; ci < C; ++ci)
              for (size_t kh = 0; kh < K; ++kh)
                for (size_t kw = 0; kw < K; ++kw) {
                  const long ih = (long)r + (long)kh - 1, iw = (long)c + (long)kw - 1;
                  if (ih < 0 || iw < 0 || ih >= H || iw >= W)
                    continue;
                  sum += (double)value_at(((n * C + ci) * H + (size_t)ih) * W + (size_t)iw, 1.0f, 11) *
                         (double)value_at(((o * C + ci) * K + kh) * K + kw, 0.05f, 7);
                }
            TEST_ASSERT_FLOAT_WITHIN(1e-3f, (float)sum,
                                     y->values[((n * F + o) * H + r) * W + c]);
          }
    sm_destroy(y);
  }

  sm_destroy(x);
  nm_engine_c_free(engine);
  nm_graph_model_free(graph);
}

/* A MaxPool2D window of size 0 has no maximum; the importer rejects it
 * instead of failing at run time. */
void test_maxpool_with_empty_kernel_is_rejected_on_import(void) {
  char path[] = "/tmp/nm_interp_pool_XXXXXX";
  int fd = mkstemp(path);
  TEST_ASSERT_TRUE(fd >= 0);
  FILE *f = fdopen(fd, "w");
  TEST_ASSERT_NOT_NULL(f);
  fputs("{\"format_version\":4,\"opset_version\":2,\"name\":\"pool0\","
        "\"metadata\":{},\"inputs\":[0],\"outputs\":[1],\"values\":["
        "{\"id\":0,\"name\":\"input\",\"producer\":0,\"tensor\":{\"dtype\":"
        "\"float32\",\"shape\":[1,1,4,4],\"layout\":null,\"quantization\":null,"
        "\"name\":\"input\"},\"data\":null},"
        "{\"id\":1,\"name\":\"pool\",\"producer\":1,\"tensor\":{\"dtype\":"
        "\"float32\",\"shape\":[1,1,4,4],\"layout\":null,\"quantization\":null,"
        "\"name\":\"pool\"},\"data\":null}],"
        "\"nodes\":[{\"id\":0,\"name\":\"input\",\"operation\":\"Input\","
        "\"inputs\":[],\"outputs\":[0],\"attributes\":{},\"metadata\":{}},"
        "{\"id\":1,\"name\":\"pool\",\"operation\":\"MaxPool2D\",\"inputs\":[0],"
        "\"outputs\":[1],\"attributes\":{\"kernel\":[0,0],\"strides\":[1,1],"
        "\"pads\":[0,0,0,0]},\"metadata\":{}}]}",
        f);
  fclose(f);
  NmGraphModel *graph = NULL;
  NmStatus status = nm_import_graphir_json(path, &graph);
  unlink(path);
  TEST_ASSERT_EQUAL(NM_STATUS_UNSUPPORTED_TYPE, status);
  nm_graph_model_free(graph);
}
