"""Pure NumPy merge algebra; no actual policy, simulator or Torch execution."""

import numpy as np
import pytest
from skateboard.caster_mount.residual_distill import merge_dense_layers

ENCODERS = tuple(range(33, 57))
OUTPUT_SCALE = 0.05 / 0.75


def _network(widths, seed):
  rng = np.random.default_rng(seed)
  layers = []
  for inputs, outputs in zip(widths[:-1], widths[1:], strict=True):
    weight = rng.normal(0, 0.2, size=(outputs, inputs))
    bias = rng.normal(-0.15, 0.1, size=outputs)
    layers.append((weight, bias))
  return layers


def _networks():
  return _network((69, 5, 4, 3, 12), 1201), _network((24, 2, 3, 2, 12), 1202)


def _forward(layers, observations):
  values = observations
  for index, (weight, bias) in enumerate(layers):
    values = values @ weight.T + bias
    if index < len(layers) - 1:
      values = np.maximum(values, 0) + np.expm1(np.minimum(values, 0))
  return values


def test_merge_reproduces_sum_with_negative_hidden_values_and_output_biases():
  base, residual = _networks()
  observations = np.linspace(-1.3, 0.7, 69 * 7).reshape(7, 69)
  assert np.any(observations @ base[0][0].T + base[0][1] < 0)
  assert np.any(observations[:, ENCODERS] @ residual[0][0].T + residual[0][1] < 0)
  assert np.any(base[-1][1] != 0) and np.any(residual[-1][1] != 0)
  merged = merge_dense_layers(
    base, residual, encoder_columns=ENCODERS, output_scale=OUTPUT_SCALE
  )
  expected = _forward(base, observations) + OUTPUT_SCALE * _forward(
    residual, observations[:, ENCODERS]
  )
  np.testing.assert_allclose(
    _forward(merged, observations), expected, rtol=1e-12, atol=1e-12
  )
  assert [weight.shape for weight, _ in merged] == [(7, 69), (7, 7), (5, 7), (12, 5)]


def test_compiled_correction_depends_only_on_encoder_columns():
  base, residual = _networks()
  observations = np.linspace(-0.9, 0.8, 69 * 4).reshape(4, 69)
  changed = observations.copy()
  other_columns = np.setdiff1d(np.arange(69), ENCODERS)
  changed[:, other_columns] += np.linspace(-1.0, 1.0, len(other_columns))
  merged = merge_dense_layers(
    base, residual, encoder_columns=ENCODERS, output_scale=OUTPUT_SCALE
  )
  correction = _forward(merged, observations) - _forward(base, observations)
  changed_correction = _forward(merged, changed) - _forward(base, changed)
  np.testing.assert_allclose(correction, changed_correction, rtol=1e-11, atol=1e-12)
  np.testing.assert_array_equal(merged[0][0][5:, other_columns], 0)
  np.testing.assert_array_equal(merged[1][0][:4, 5:], 0)
  np.testing.assert_array_equal(merged[1][0][4:, :5], 0)


def test_zero_residual_output_preserves_base_and_inputs_are_not_mutated():
  base, residual = _networks()
  residual[-1] = (np.zeros_like(residual[-1][0]), np.zeros_like(residual[-1][1]))
  before = [
    [(weight.copy(), bias.copy()) for weight, bias in layers]
    for layers in (base, residual)
  ]
  merged = merge_dense_layers(
    base, residual, encoder_columns=ENCODERS, output_scale=OUTPUT_SCALE
  )
  observations = np.linspace(-1, 1, 69 * 3).reshape(3, 69)
  np.testing.assert_allclose(
    _forward(merged, observations), _forward(base, observations), rtol=0, atol=1e-14
  )
  for original, snapshot in zip((base, residual), before, strict=True):
    for (weight, bias), (old_weight, old_bias) in zip(original, snapshot, strict=True):
      np.testing.assert_array_equal(weight, old_weight)
      np.testing.assert_array_equal(bias, old_bias)


@pytest.mark.parametrize("which", ("base", "residual"))
def test_merge_rejects_a_different_number_of_hidden_layers(which):
  base, residual = _networks()
  if which == "base":
    base = base[:-1]
  else:
    residual = residual[:-1]
  with pytest.raises(ValueError):
    merge_dense_layers(
      base, residual, encoder_columns=ENCODERS, output_scale=OUTPUT_SCALE
    )


@pytest.mark.parametrize(
  "bad_shape", ("bias", "middle_input", "encoder_width", "output_width")
)
def test_merge_rejects_incompatible_shapes(bad_shape):
  base, residual = _networks()
  if bad_shape == "bias":
    base[0] = (base[0][0], base[0][1][:-1])
  elif bad_shape == "middle_input":
    residual[1] = (residual[1][0][:, :-1], residual[1][1])
  elif bad_shape == "encoder_width":
    residual[0] = (residual[0][0][:, :-1], residual[0][1])
  else:
    residual[-1] = (residual[-1][0][:-1], residual[-1][1][:-1])
  with pytest.raises(ValueError):
    merge_dense_layers(
      base, residual, encoder_columns=ENCODERS, output_scale=OUTPUT_SCALE
    )


@pytest.mark.parametrize(
  "columns", (tuple(range(23)), (33,) * 24, tuple(range(56, 80)))
)
def test_merge_rejects_wrong_or_ambiguous_encoder_mapping(columns):
  base, residual = _networks()
  with pytest.raises(ValueError):
    merge_dense_layers(
      base, residual, encoder_columns=columns, output_scale=OUTPUT_SCALE
    )
