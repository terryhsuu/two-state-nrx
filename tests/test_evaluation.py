import dataclasses
from pathlib import Path

import numpy as np
import pytest
import torch
from conftest import simulate

import statefulnrx.train as training
from statefulnrx import StatefulNRX, load_receiver, save_receiver
from statefulnrx.classical import ClassicalReceiver, estimate_genie_lmmse, estimate_lmmse
from statefulnrx.coding import SlotDecoder, block_errors
from statefulnrx.evaluate import bit_errors, evaluate, neural_receiver, run_receiver
from statefulnrx.features import make_features, noise_variance, to_complex
from statefulnrx.metrics import ber, ber_gain, ber_gain_interval, bler, snr_at
from statefulnrx.testsets import test_set

CHECKPOINTS = Path(__file__).parent.parent / "checkpoints"


def test_decoder_segments_long_slots():
    two, one = SlotDecoder(11232, 0.9, device="cpu"), SlotDecoder(1000, 0.5, device="cpu")
    assert (two.blocks, one.blocks) == (2, 1)
    assert two.info_bits_per_slot == pytest.approx(0.9 * 11232, abs=2)


def test_block_errors(features):
    bits = features.bits[:1, :2]
    llr = (2 * bits - 1) * 10.0
    llr[0, 1] *= -1                                           # the second slot is all wrong
    assert block_errors(llr, bits, features.data_mask[:1, :2]).tolist() == [[False, True]]


def test_bit_errors_count_data_only(features):
    llr = 2 * features.bits - 1
    assert not bit_errors(llr, features).any()
    n = int(features.data_mask[0, 0].sum()) * 6
    assert (bit_errors(-llr, features) == n).all()


def test_genie_lmmse_beats_lmmse_beats_least_squares():
    batch = simulate(num_dmrs=2, snr=15.0, num_slots=4)
    truth = to_complex(make_features(batch).channel).permute(0, 1, 3, 4, 2)[0]
    noise = float(noise_variance(batch)[0])

    def nmse(h):
        return float((h - truth).abs().square().sum() / truth.abs().square().sum())

    least_squares = noise / float(truth.abs().square().mean())
    assert nmse(estimate_genie_lmmse(batch, 0, noise)) < nmse(estimate_lmmse(batch, 0, noise))
    assert nmse(estimate_lmmse(batch, 0, noise)) < least_squares


def test_classical_receiver_detects(batch, features):
    llr = ClassicalReceiver("lmmse", device="cpu")(batch, features)
    assert bit_errors(llr, features).sum() < 0.05 * features.bits.numel()


def test_checkpoint_round_trip(tmp_path, features):
    model = StatefulNRX(width=16).eval()
    save_receiver(tmp_path / "m.pt", model)
    assert torch.equal(load_receiver(tmp_path / "m.pt")(features.x)[0], model(features.x)[0])


@pytest.mark.parametrize("name", ["deeprx_s0", "statefulnrx_s0"])
def test_released_receivers(name, features):
    llr = run_receiver(load_receiver(CHECKPOINTS / f"{name}.pt"), features.x)
    assert bit_errors(llr, features).sum() < 0.01 * features.bits.numel()


def test_evaluate_and_metrics():
    small = test_set("1dmrs")
    small = dataclasses.replace(small, num_sessions=2,
                                config=dataclasses.replace(small.config, num_slots=2))
    receivers = {n: neural_receiver(StatefulNRX(width=16).eval())
                 for n in ("deeprx_s0", "statefulnrx_s0")}
    counts = evaluate(small, receivers, batch_size=1, device="cpu")
    assert counts["1dmrs/deeprx_s0/bit_errors"].shape == (2, 2)
    assert 0.3 < ber(counts, "1dmrs", "deeprx_s0") < 0.7
    assert bler(counts, "1dmrs", "deeprx_s0") == 1.0
    gain = ber_gain(counts, "1dmrs", seeds=[0]).mean()
    low, high = ber_gain_interval(counts, "1dmrs", seeds=[0], resamples=200)
    assert low <= gain <= high


def test_snr_at():
    assert snr_at([0, 2, 4], [1.0, 0.1, 0.001], 0.01) == pytest.approx(3.0)
    assert np.isnan(snr_at([0, 2], [0.5, 0.4], 0.1))


def test_training_step(monkeypatch, tmp_path):
    config = training.training_config
    monkeypatch.setattr(training, "training_config",
                        lambda q, device: dataclasses.replace(config(q, device), num_slots=8))
    monkeypatch.setitem(training.MODELS, "StatefulNRX",
                        lambda **kw: StatefulNRX(**{"width": 16, **kw}))
    save_receiver(tmp_path / "deeprx-64qam.pt", training.DeepRx(width=16))
    training.train("statefulnrx", 0, tmp_path, batches=2, batch_size=1, device="cpu", log_every=1)
    assert len((tmp_path / "statefulnrx.jsonl").read_text().splitlines()) == 2
    assert isinstance(load_receiver(tmp_path / "statefulnrx.pt"), StatefulNRX)
