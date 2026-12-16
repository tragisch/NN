# Surrogate optimization

Trains a small network on samples of a two-dimensional function with a
training loop of its own (`nm_network_train_step`, Adam, a decaying learning
rate, weight decay, keeping the best weights with `nm_network_get_weights`),
then minimizes the trained network over its input with
`nm_network_input_gradient` from four starting points at once.

```text
bazel run //examples/optimize_api:optimize_api
```

The function has two valleys; the starts end in one or the other, and the
lower one is the global minimum near `a = -0.06, b = -0.3`.
