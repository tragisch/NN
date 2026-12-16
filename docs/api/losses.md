# API: Losses

`NmLoss` selects the training objective and the evaluation metric.

| Value | Use for | Pair with output activation |
| --- | --- | --- |
| `NM_LOSS_MSE` | regression, autoencoders | `NM_ACT_NONE`, or `SIGMOID`/`TANH` for bounded targets |
| `NM_LOSS_CROSS_ENTROPY` | classification with one-hot targets | `NM_ACT_SOFTMAX` |
| `NM_LOSS_NONE` | decide from the network: cross-entropy after Softmax, MSE otherwise | |

- Softmax with cross-entropy is trained through the fused gradient
  automatically; nothing to switch on.
- `NM_LOSS_NONE` works in `NmFitOptions` and in `nm_network_evaluate`.
- Cross-entropy expects probabilities in `[0, 1]` and one-hot targets. On
  continuous targets it gives meaningless (even negative) values, so use MSE
  for regression.
- A loss of your own goes in `NmFitOptions.loss_fn`
  ([Training](training.md#your-own-loss)).

The scalar helpers `nm_loss_mse` and `nm_loss_cross_entropy` on `FloatMatrix`
belong to the [legacy API](../legacy/losses.md).
