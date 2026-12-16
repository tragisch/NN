// Benchmark for the GraphIR interpreter (nm_graph_interp.c): a transformer
// feed-forward block that the dense fast path cannot plan, so every node runs
// through the interpreter kernels.
//
//   x[T,D] -> LayerNorm -> MatMul W1[D,H] -> Add b1 -> GELU
//          -> MatMul W2[H,D] -> Add b2 -> Add x -> Softmax
//
// The graph is written as a GraphIR v4 document with inline weights into a
// temporary file at setup, then imported and prepared once.

extern "C" {
#include "sm.h"
#include "nm_engine_c.h"
#include "nm_import_graphir.h"
}

#include <benchmark/benchmark.h>

#include <cstdio>
#include <cstdlib>
#include <string>
#include <unistd.h>

namespace {

struct Doc {
  std::string values;
  std::string nodes;
  int next = 0;
};

static std::string shape_json(std::initializer_list<size_t> dims) {
  std::string s = "[";
  bool first = true;
  for (size_t d : dims) {
    if (!first)
      s += ",";
    s += std::to_string(d);
    first = false;
  }
  return s + "]";
}

static int add_value(Doc &doc, const std::string &name, const std::string &shape,
                     const std::string &data) {
  const int id = doc.next++;
  if (!doc.values.empty())
    doc.values += ",";
  doc.values += "{\"id\":" + std::to_string(id) + ",\"name\":\"" + name +
                "\",\"producer\":" + std::to_string(id) +
                ",\"tensor\":{\"dtype\":\"float32\",\"shape\":" + shape +
                ",\"layout\":null,\"quantization\":null,\"name\":\"" + name +
                "\"},\"data\":" + data + "}";
  return id;
}

static void add_node(Doc &doc, int id, const std::string &name, const char *op,
                     std::initializer_list<int> inputs, const std::string &attrs) {
  if (!doc.nodes.empty())
    doc.nodes += ",";
  std::string in = "[";
  bool first = true;
  for (int i : inputs) {
    if (!first)
      in += ",";
    in += std::to_string(i);
    first = false;
  }
  in += "]";
  doc.nodes += "{\"id\":" + std::to_string(id) + ",\"name\":\"" + name +
               "\",\"operation\":\"" + op + "\",\"inputs\":" + in +
               ",\"outputs\":[" + std::to_string(id) + "],\"attributes\":" + attrs +
               ",\"metadata\":{}}";
}

static int constant(Doc &doc, const std::string &name, std::initializer_list<size_t> dims,
                    float scale) {
  size_t n = 1;
  for (size_t d : dims)
    n *= d;
  std::string data = "{\"kind\":\"inline\",\"storage_dtype\":\"float32\",\"values\":[";
  char buf[32];
  for (size_t i = 0; i < n; ++i) {
    // Deterministic values in [-scale, scale].
    const float v = scale * (static_cast<float>((i * 2654435761u) % 2001u) / 1000.0f - 1.0f);
    std::snprintf(buf, sizeof(buf), i ? ",%.4g" : "%.4g", v);
    data += buf;
  }
  data += "]}";
  const int id = add_value(doc, name, shape_json(dims), data);
  add_node(doc, id, name, "Constant", {}, "{}");
  return id;
}

static int op(Doc &doc, const std::string &name, const char *operation,
              std::initializer_list<int> inputs, std::initializer_list<size_t> dims,
              const std::string &attrs = "{}") {
  const int id = add_value(doc, name, shape_json(dims), "null");
  add_node(doc, id, name, operation, inputs, attrs);
  return id;
}

static std::string ffn_graph(size_t t, size_t d, size_t h, bool exact_gelu) {
  Doc doc;
  const int x = add_value(doc, "input", shape_json({t, d}), "null");
  add_node(doc, x, "input", "Input", {}, "{}");
  const int g = constant(doc, "ln.weight", {d}, 1.0f);
  const int b = constant(doc, "ln.bias", {d}, 0.1f);
  const int ln = op(doc, "ln", "LayerNorm", {x, g, b}, {t, d},
                    "{\"epsilon\":0.00001,\"normalized_shape\":[" + std::to_string(d) + "]}");
  const int w1 = constant(doc, "up.weight", {d, h}, 0.05f);
  const int b1 = constant(doc, "up.bias", {h}, 0.1f);
  const int up = op(doc, "up.linear", "MatMul", {ln, w1}, {t, h});
  const int upb = op(doc, "up.biased", "Add", {up, b1}, {t, h});
  const int act = op(doc, "up.gelu", "GELU", {upb}, {t, h},
                     exact_gelu ? "{\"approximate\":\"none\"}" : "{\"approximate\":\"tanh\"}");
  const int w2 = constant(doc, "down.weight", {h, d}, 0.05f);
  const int b2 = constant(doc, "down.bias", {d}, 0.1f);
  const int down = op(doc, "down.linear", "MatMul", {act, w2}, {t, d});
  const int downb = op(doc, "down.biased", "Add", {down, b2}, {t, d});
  const int res = op(doc, "residual", "Add", {x, downb}, {t, d});
  const int out = op(doc, "softmax", "Softmax", {res}, {t, d});
  return "{\"format_version\":4,\"opset_version\":2,\"name\":\"bench_ffn\",\"metadata\":{},"
         "\"inputs\":[" + std::to_string(x) + "],\"outputs\":[" + std::to_string(out) +
         "],\"values\":[" + doc.values + "],\"nodes\":[" + doc.nodes + "]}";
}

static void BM_nm_graph_interp_ffn(benchmark::State &state) {
  const size_t t = static_cast<size_t>(state.range(0));
  const size_t d = static_cast<size_t>(state.range(1));
  const size_t h = static_cast<size_t>(state.range(2));
  const bool exact = state.range(3) != 0;

  char path[] = "/tmp/nm_bench_ffn_XXXXXX";
  const int fd = mkstemp(path);
  if (fd < 0) {
    state.SkipWithError("mkstemp failed");
    return;
  }
  const std::string json = ffn_graph(t, d, h, exact);
  FILE *f = fdopen(fd, "wb");
  std::fwrite(json.data(), 1, json.size(), f);
  std::fclose(f);

  NmGraphModel *graph = nullptr;
  NmEngineC *engine = nm_engine_c_create(nullptr);
  NmStatus st = nm_import_graphir_json(path, &graph);
  if (st == NM_STATUS_OK)
    st = nm_engine_c_prepare_graph(engine, graph);
  unlink(path);
  if (st != NM_STATUS_OK) {
    state.SkipWithError("GraphIR import/prepare failed");
    nm_graph_model_free(graph);
    nm_engine_c_free(engine);
    return;
  }

  FloatMatrix *x = sm_create(t, d);
  for (size_t i = 0; i < t * d; ++i)
    x->values[i] = static_cast<float>((i % 97u) * 0.02f - 1.0f);

  for (auto _ : state) {
    FloatMatrix *y = nullptr;
    if (nm_engine_c_predict_graph(engine, graph, x, &y) != NM_STATUS_OK) {
      state.SkipWithError("predict failed");
      break;
    }
    benchmark::DoNotOptimize(y->values);
    sm_destroy(y);
  }

  state.SetItemsProcessed(state.iterations() * static_cast<int64_t>(t));
  state.SetLabel(std::string(exact ? "gelu=erf" : "gelu=tanh"));
  sm_destroy(x);
  nm_graph_model_free(graph);
  nm_engine_c_free(engine);
}

}  // namespace

// tokens, model dim, hidden dim, exact GELU
BENCHMARK(BM_nm_graph_interp_ffn)->Args({64, 128, 512, 1});
BENCHMARK(BM_nm_graph_interp_ffn)->Args({128, 256, 1024, 1});
BENCHMARK(BM_nm_graph_interp_ffn)->Args({128, 256, 1024, 0});
BENCHMARK(BM_nm_graph_interp_ffn)->Args({512, 256, 1024, 1});

BENCHMARK_MAIN();
