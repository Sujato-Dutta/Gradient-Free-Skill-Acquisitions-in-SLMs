"""Check inactive-channel coupling, finite-precision cancellation, and variance bounds."""

import argparse
import json
from pathlib import Path

import numpy as np


def normalizer(x, epsilon=1e-5):
    mean = x.mean(axis=1, keepdims=True)
    return mean, np.sqrt(np.square(x-mean).mean(axis=1, keepdims=True)+epsilon)


def run():
    rng = np.random.default_rng(48179)
    width, channels, outputs, tokens = 1280, 74, 64, 64
    native = rng.normal(.35, 1.5, size=(tokens, width))
    amended = native.copy()
    amended[:, :channels+1] = 0
    weights = rng.normal(0, .1, size=(outputs, width))
    # The deliberately poorly balanced installed columns make the leakage observable.
    new = rng.normal(.04, .05, size=(outputs, channels)).astype(np.float32).astype(np.float64)
    guard = (-new.sum(axis=1)).astype(np.float32).astype(np.float64)
    survivor = weights[:, channels+1:]
    b = native[:, channels+1:]
    old_mean, old_sigma = normalizer(native)
    mean, sigma = normalizer(amended)

    independent = ((b-mean)/sigma - (b-old_mean)/old_sigma) @ survivor.T
    reciprocal = 1/sigma-1/old_sigma
    mean_change = mean/sigma-old_mean/old_sigma
    decomposition = (b @ survivor.T)*reciprocal - mean_change*survivor.sum(axis=1)
    np.testing.assert_allclose(independent, decomposition, atol=1e-12, rtol=1e-11)
    spectral = np.linalg.norm(survivor, 2)
    survivor_bound = spectral * (np.linalg.norm(b, axis=1)*abs(reciprocal[:, 0])
                                  + np.sqrt(b.shape[1])*abs(mean_change[:, 0]))
    survivor_effect = np.linalg.norm(independent, axis=1)
    assert np.all(survivor_effect <= survivor_bound+1e-12)
    change = amended-native
    projection = change-change.mean(axis=1, keepdims=True)
    scale_bound = np.linalg.norm(projection, axis=1)/np.sqrt(width)
    assert np.all(abs((sigma-old_sigma)[:, 0]) <= scale_bound+1e-12)

    residue = new.sum(axis=1)+guard
    fp32 = 2**-24
    gamma = (channels-1)*2**-53 / (1-(channels-1)*2**-53)
    floating_bound = (fp32+(1+fp32)*gamma)*np.abs(new).sum(axis=1)
    assert np.all(np.abs(residue) <= floating_bound)
    before_mean = -(mean/sigma)*new.sum(axis=1)
    after_mean = -(mean/sigma)*residue
    # A shared scalar normalization cancels in the ratio for one source, irrespective of its original scale.
    payload = rng.normal(size=outputs)
    scale = rng.uniform(.02, 20, size=tokens)
    witness = rng.uniform(.2, 12, size=tokens)
    recovered = (scale[:, None]*witness[:, None]*payload)/(scale[:, None]*witness[:, None])
    np.testing.assert_allclose(recovered, np.broadcast_to(payload, recovered.shape), atol=1e-12)
    return {
        "seed": 48179, "tokens": tokens, "simulated_channels": width, "compiled_channels": channels,
        "max_survivor_decomposition_error": float(np.max(np.abs(independent-decomposition))),
        "max_survivor_effect": float(survivor_effect.max()),
        "max_survivor_bound_ratio": float(np.max(survivor_effect/survivor_bound)),
        "max_normalizer_bound_ratio": float(np.max(abs((sigma-old_sigma)[:, 0])/scale_bound)),
        "max_guard_one_coordinate_residual": float(abs(residue).max()),
        "max_guard_bound_ratio": float(np.max(abs(residue)/floating_bound)),
        "mean_term_rms_before": float(np.sqrt(np.square(before_mean).mean())),
        "mean_term_rms_after": float(np.sqrt(np.square(after_mean).mean())),
        "survivor_shift_rms_after_mean_cancellation": float(np.sqrt(np.square(independent).mean())),
        "one_source_payload_ratio_max_error": float(np.max(abs(recovered-payload))),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    path = cli.parse_args().output
    with path.open("x", encoding="utf-8") as handle:
        json.dump(run(), handle, indent=2, allow_nan=False)
        handle.write("\n")
