# Optimization with a Trained Network

`nm_lib` trains and runs networks; it is not an optimizer toolkit, but it has
the pieces that optimization around a network needs.

## What the API gives you

| Need | Function |
| --- | --- |
| Evaluate many points at once | `nm_network_predict` on a batch |
| Gradient of the output with respect to the **input** | `nm_network_input_gradient` |
| Your own objective while training (weighted MSE, Huber, physics residuals) | `NmFitOptions.loss_fn` |
| One update on one batch, your own loop and schedule | `nm_network_train_step` |
| The weights as a vector, for CMA-ES, Nelder-Mead, evolution, warm starts | `nm_network_get_weights`, `nm_network_set_weights` |
| Weight decay, gradient clipping | `NmFitOptions.weight_decay`, `clip_norm` |
| Loading and scaling data | `nm_data_load_csv`, `nm_data_standardize` ([Data](data.md)) |

Still missing: the gradient with respect to the **weights** as a vector (for
L-BFGS on the weights), learning-rate schedules inside `fit` (use
`train_step`), and regression metrics such as MAE or R² (compute them from
`predict`).

## Example: minimize a learned curve

Train on samples of `f(x) = sin(3x) + 0.5x`, scan a grid in one batch, then
refine with the gradient with respect to the input:

```c
#include "nm_api.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

/* Surrogate f(x) = sin(3x) + 0.5x on [-2, 2]; find its minimum. */
static float surrogate(const NmNetwork *net, float x) {
  NmTensor out;
  float in[1] = {x};
  if (nm_network_predict(net, nm_tensor_2d(in, 1, 1), &out) != NM_STATUS_OK)
    return NAN;
  float v = out.data[0];
  nm_tensor_free(&out);
  return v;
}

int main(void) {
  enum { N = 256 };
  static float x[N], y[N];
  for (int i = 0; i < N; ++i) {
    x[i] = -2.0f + 4.0f * (float)i / (N - 1);
    y[i] = sinf(3.0f * x[i]) + 0.5f * x[i];
  }
  NmSpec *spec = nm_spec_new((NmShape){.ndim = 1, .dims = {1}});
  nm_spec_dense(spec, 32, NM_ACT_TANH);
  nm_spec_dense(spec, 32, NM_ACT_TANH);
  nm_spec_dense(spec, 1, NM_ACT_NONE);
  NmBuildOptions b = nm_build_options_default();
  b.seed = 42;
  NmNetwork *net = nm_network_build(spec, &b);
  nm_spec_free(spec);
  if (!net) return 1;
  NmTensor xt = nm_tensor_2d(x, N, 1), yt = nm_tensor_2d(y, N, 1);
  NmFitOptions fit = nm_fit_options_default();
  fit.loss = NM_LOSS_MSE;
  fit.optimizer = NM_OPT_ADAM;
  fit.learning_rate = 0.01f;
  fit.epochs = 200;
  if (nm_network_fit(net, xt, &yt, &fit, NULL, NULL) != NM_STATUS_OK) return 1;

  /* 1. Coarse grid in ONE predict call (batch), pick the best start. */
  enum { G = 401 };
  static float grid[G];
  for (int i = 0; i < G; ++i) grid[i] = -2.0f + 0.01f * (float)i;
  NmTensor out;
  if (nm_network_predict(net, nm_tensor_2d(grid, G, 1), &out) != NM_STATUS_OK) return 1;
  int best = 0;
  for (int i = 1; i < G; ++i)
    if (out.data[i] < out.data[best]) best = i;
  float xm = grid[best];
  nm_tensor_free(&out);
  printf("grid:   x = %.3f  f = %.3f\n", xm, surrogate(net, xm));

  /* 2. Refine with the exact input gradient and plain gradient descent. */
  const float step = 0.05f;
  for (int it = 0; it < 100; ++it) {
    NmTensor grad;
    if (nm_network_input_gradient(net, nm_tensor_2d(&xm, 1, 1), NULL, &grad) !=
        NM_STATUS_OK) return 1;
    xm -= step * grad.data[0];
    nm_tensor_free(&grad);
    if (xm < -2.0f) xm = -2.0f;
    if (xm > 2.0f) xm = 2.0f;
  }
  printf("refined: x = %.3f  f = %.3f  (true f = %.3f)\n", xm,
         surrogate(net, xm), sinf(3.0f * xm) + 0.5f * xm);
  nm_network_free(net);
  return 0;
}
```

Output:

```text
grid:   x = -0.580  f = -1.259
refined: x = -0.577  f = -1.259  (true f = -1.276)
```

## Practical notes

- **Normalize inputs and targets** to a similar range before training. Raw
  values with very different scales make small networks train badly.
- **A surrogate is only trustworthy where it saw data.** Clamp the search to
  the training range, as above, or add a margin check.
- **One input gradient call covers all dimensions** and a whole batch of
  starting points: pass several rows to descend from several starts at once.
- **Use `tanh` for smooth functions.** ReLU networks produce piecewise-linear
  surrogates with many flat or kinked regions, so their gradients jump.

## Weights for an outside optimizer

Gradient-free optimizers work on the weights as one vector:

```c
size_t n = nm_network_parameter_count(net);
float *w = malloc(n * sizeof(float));
nm_network_get_weights(net, w, n);          /* start point */
/* ... the optimizer proposes w ... */
nm_network_set_weights(net, w, n);
NmMetrics m;
nm_network_evaluate(net, x, y, NM_LOSS_NONE, &m);   /* fitness: m.loss */
```

`set_weights` restarts the optimizer state of later `fit` calls.
- For `predict` in a tight loop, keep one network per thread
  ([Library Usage](../getting-started/library-usage.md#threads)).
