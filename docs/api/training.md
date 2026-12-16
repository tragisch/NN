# API: Training & Inference

## Fit

```c
NmStatus nm_network_fit(NmNetwork *model, NmTensor inputs,
                        const NmTensor *targets, const NmFitOptions *options,
                        NmProgressFn progress, void *user);
```

- `targets == NULL` trains an autoencoder (the target is the input).
- `options == NULL` uses `nm_fit_options_default()`.
- `progress` may be `NULL`.

```c
typedef struct {
  NmLoss loss;
  NmOptimizerType optimizer;
  float learning_rate;
  size_t batch_size;
  size_t epochs;
  bool shuffle;
  float validation_split;
  float weight_decay;   /* decoupled (AdamW style), weights only; 0: off */
  float clip_norm;      /* per-tensor gradient norm limit; 0: off */
  NmLossFn loss_fn;     /* your own loss, replaces `loss`; NULL: off */
  void *loss_user;      /* passed to loss_fn */
} NmFitOptions;
```

Defaults: `NM_LOSS_NONE`, `NM_OPT_SGD`, `0.1`, `32`, `10`, `true`, `0`, `0`,
`0`, `NULL`, `NULL`. See the table in
[Library Usage](../getting-started/library-usage.md#training).

### Loss selection

| `loss` | output layer | used loss |
| --- | --- | --- |
| `NM_LOSS_MSE` | any | mean squared error |
| `NM_LOSS_CROSS_ENTROPY` | any | cross-entropy |
| `NM_LOSS_NONE` | Softmax | cross-entropy |
| `NM_LOSS_NONE` | anything else | mean squared error |

With `loss_fn` set, `loss` is ignored.

### Your own loss

```c
typedef float (*NmLossFn)(const NmTensor *predictions, const NmTensor *targets,
                          NmTensor *grad, void *user);
```

Called once per batch, and also once on the training rows and once on the
validation rows after every epoch when `fit` has a progress callback, and
once more in `train_step` when you ask for its loss: keep no per-call state
that assumes one call per batch. Return the loss of the batch as the **mean over its
rows** and write its gradient with respect to the predictions into `grad`
(zeroed before the call, same shape as `predictions`). `targets` are the rows
you passed to `fit` or `train_step` (the inputs when you passed none) and may
have any number of columns, so they can carry weights, masks or extra data
for physics residuals. A non-finite return value stops training with
`NM_STATUS_INVALID_ARGUMENT`; so does a non-finite value in `grad`. Like the
progress callback it runs on the training thread while the network is
locked: calling any `nm_network_*` function on the same network from inside
it deadlocks.

```c
/* Mean squared error with a weight per row: targets are {value, weight}. */
static float weighted_mse(const NmTensor *p, const NmTensor *t, NmTensor *g,
                          void *user) {
  size_t rows = p->dims[0];
  double loss = 0.0;
  for (size_t i = 0; i < rows; ++i) {
    float d = p->data[i] - t->data[2 * i], w = t->data[2 * i + 1];
    loss += w * d * d;
    g->data[i] = 2.0f * w * d / (float)rows;
  }
  return (float)(loss / (double)rows);
}
```

### Weight decay and clipping

- `weight_decay` shrinks weights (not biases) by `learning_rate *
  weight_decay` of their value every step, independent of the gradient
  (decoupled, as in AdamW). Typical values: `1e-4` to `1e-2`.
- `clip_norm` scales each weight or bias gradient down to this L2 norm when
  it is longer, separately per tensor (Keras `clipnorm`, not a global norm).

### Validation checks

`fit` returns `NM_STATUS_INVALID_ARGUMENT` with a message for: a missing
model, `epochs`, `batch_size` or `learning_rate` not positive,
`validation_split` outside `[0, 1)`, input and target row counts that differ,
no training rows left after the split, and weights that are bound read-only
by a connector.

### Progress callback

```c
typedef struct {
  size_t epoch;    /* 1-based */
  size_t epochs;
  float loss;      /* on the training rows after this epoch */
  float val_loss;  /* on the held-out rows, NAN without validation_split */
} NmProgress;

typedef int (*NmProgressFn)(const NmProgress *progress, void *user);
```

Called after every epoch on the calling thread, while the network's lock is
held: do not call other functions on the same network from inside it. A
non-zero return stops
training and `fit` returns `NM_STATUS_OK`. Computing the reported losses costs
one forward pass over the training rows (and the held-out rows) per epoch, so
pass `NULL` when you do not need them.

### What changes the engine

Changing `loss` or `optimizer` between two `fit` calls creates a fresh
engine for the network: the weights stay, the optimizer state restarts.
Calling `fit` repeatedly with the same settings continues training.
`weight_decay`, `clip_norm` and `loss_fn` apply per call and keep the state.

## One training step

```c
NmStatus nm_network_train_step(NmNetwork *network, NmTensor inputs,
                               const NmTensor *targets,
                               const NmFitOptions *options, float *loss);
```

One optimizer update with all rows of `inputs` as one batch, for loops of your
own: online learning, data that a simulation produces as you go, learning-rate
schedules (change `options->learning_rate` between steps), early stopping with
a snapshot of the best weights (`nm_network_get_weights`). It uses `loss`,
`optimizer`, `learning_rate`, `weight_decay`, `clip_norm` and `loss_fn` and
ignores `epochs`, `batch_size`, `shuffle` and `validation_split`. Steps and
fits share the optimizer state as described above. `loss`, when not `NULL`,
receives the batch loss before the update; that costs one forward pass.

```c
NmFitOptions opt = nm_fit_options_default();
opt.optimizer = NM_OPT_ADAM;
for (size_t step = 0; step < steps; ++step) {
  opt.learning_rate = 0.01f / (1.0f + 0.001f * (float)step);
  next_batch(&x, &y);                       /* your data source */
  float loss;
  if (nm_network_train_step(net, x, &y, &opt, &loss) != NM_STATUS_OK)
    break;
}
```

## Predict

```c
NmStatus nm_network_predict(const NmNetwork *model, NmTensor inputs,
                            NmTensor *out);
```

Allocates `*out` with shape `{2, {rows, outputs}}`; free it with
`nm_tensor_free`. Failure leaves `*out` zeroed. The error message names the
expected example size, or points to `nm_network_predict_inputs` when the model
has several inputs.

### Several or typed inputs

```c
typedef struct {
  const char *name;      /* GraphIR input name; NULL: match by position */
  NmDType dtype;         /* NM_DTYPE_FLOAT32, NM_DTYPE_INT64, NM_DTYPE_BOOL */
  const void *data;
  size_t ndim;
  size_t dims[NM_INPUT_MAX_DIMS];
} NmInput;

NmStatus nm_network_predict_inputs(const NmNetwork *model, const NmInput *inputs,
                                   size_t count, NmTensor *out);
NmStatus nm_network_predict_batches(const NmNetwork *model, const NmInput *inputs,
                                    size_t count, NmTensor *out);
size_t   nm_network_input_count(const NmNetwork *model);
NmStatus nm_network_input_info(const NmNetwork *model, size_t index, NmInput *out);
```

- `nm_network_input_info` fills name, dtype and declared shape of one input
  (`dims[0] == 0`: any batch size); `out->data` is `NULL`.
- `predict_inputs` needs the declared shapes (a model with a single input also
  accepts any batch size). The output is converted to `float`.
- `predict_batches` takes any number of examples for models whose declared
  shapes fix the batch: it runs chunks of the declared batch and pads the last
  one. Use it only when the examples do not interact, which holds for
  per-sequence encoders such as a transformer with a padding mask. The library
  cannot check that for you.

## Evaluate

```c
typedef struct { float loss; float accuracy; } NmMetrics;

NmStatus nm_network_evaluate(const NmNetwork *model, NmTensor inputs,
                             NmTensor targets, NmLoss loss, NmMetrics *out);
```

`loss` is `NM_LOSS_MSE`, `NM_LOSS_CROSS_ENTROPY` or `NM_LOSS_NONE` (chosen
from the output layer as for `fit`). `accuracy` is the fraction of rows whose arg-max prediction equals the
arg-max of the target for cross-entropy, and `-1` for MSE.

## Gradients and weights

```c
NmStatus nm_network_input_gradient(const NmNetwork *network, NmTensor inputs,
                                   const NmTensor *output_grad, NmTensor *out);
NmStatus nm_network_get_weights(const NmNetwork *network, float *values,
                                size_t count);
NmStatus nm_network_set_weights(NmNetwork *network, const float *values,
                                size_t count);
```

- `input_gradient` returns, per example, `(d output / d input)^T *
  output_grad` with the shape of `inputs`. `output_grad` has one row per
  example and one column per output; `NULL` means all ones, which for a
  single output is plainly `d output / d input`. To minimize an objective
  `J(output)` over the input, pass `dJ/d output`. Nothing in the network
  changes. It works for layer chains (Dense, Conv2D, MaxPool2D, Flatten), not
  for imported graphs that run on the interpreter.
- `get_weights` and `set_weights` move all trainable values as one flat
  vector of `nm_network_parameter_count()` floats: for built networks layer by
  layer, weights (row-major) then biases. `set_weights` restarts the
  optimizer state and is rejected for weights bound read-only.

See [Optimization](optimization.md) for a worked example.

## Threading

Calls on one network take turns on an internal lock; parallel prediction needs
one network per thread. See [Library Usage](../getting-started/library-usage.md#threads).
