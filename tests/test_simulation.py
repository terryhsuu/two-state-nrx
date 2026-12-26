import dataclasses

import pytest
import torch
from conftest import simulate

from statefulnrx.features import make_features, noise_variance, to_complex
from statefulnrx.models.statefulnrx import qam_constellation
from statefulnrx.simulation import SessionGenerator, SimulationConfig
from statefulnrx.testsets import TEST_SETS, match_test_sets, test_set
from statefulnrx.train import training_config

#: Session 0 of the paper's test set with one DMRS symbol.
PAPER = {"tdl_model": "C", "speed_kmh": 7.28807792370325, "delay_spread_ns": 278.9015257775868,
         "snr_db": 31.326257971437144, "path_loss_drift_db": 0.8060347245966479,
         "phase": -1.0825871491722534}


def transmitted_grid(batch, features):
    """QAM symbols from the bit labels and pilots, ``[B, L, S, K]``."""
    q = features.bits.shape[2]
    points, _ = qam_constellation(q)
    weights = 2 ** torch.arange(q - 1, -1, -1).reshape(1, 1, q, 1, 1)
    symbols = points[(features.bits.long() * weights).sum(2)]
    return torch.where(batch.data_mask, symbols, batch.pilots)


def test_received_signal_is_channel_times_symbols(batch, features):
    x = transmitted_grid(batch, features)
    h = to_complex(features.channel).permute(0, 1, 3, 4, 2)
    error = batch.y_noiseless - h * x.unsqueeze(-1)
    nmse = 10 * torch.log10(error.abs().square().mean() / batch.y_noiseless.abs().square().mean())
    assert nmse < -28                      # what is left: ISI and the change within a symbol


def test_noise_power_and_snr(batch):
    noise = (batch.y - batch.y_noiseless).abs().square().mean(dim=(1, 2, 3, 4))
    assert torch.allclose(noise, noise_variance(batch), rtol=0.03)
    signal = batch.y_noiseless.abs().square().mean(dim=(1, 2, 3, 4))
    assert torch.allclose(10 * torch.log10(signal / noise), torch.tensor(28.5), atol=0.2)


@pytest.mark.parametrize("num_dmrs, symbols, data", [(1, [2], 1944), (2, [2, 11], 1872)])
def test_pilot_positions(num_dmrs, symbols, data):
    b = simulate(num_dmrs=num_dmrs, num_slots=1)
    s, k = b.pilot_mask[0, 0].nonzero(as_tuple=True)
    assert s.unique().tolist() == symbols and set((k % 2).tolist()) == {1}
    assert int(b.data_mask[0, 0].sum()) == data == b.bits.shape[-1] // 6
    assert not (b.pilot_mask & b.data_mask).any()


def test_channel_is_continuous_across_slots():
    h = simulate(speed=30.0, num_slots=3).h[0]                          # [L, S, K, R]
    h = h.reshape(-1, *h.shape[2:])
    step = (h[1:] - h[:-1]).abs().square().mean(dim=(1, 2)).sqrt()
    # The step from symbol 13 to symbol 0 of the next slot is like any other step.
    assert step[13] < 1.5 * step.median() and step[27] < 1.5 * step.median()


def test_sessions_depend_on_the_index_only():
    config = SimulationConfig(num_slots=1, device="cpu")
    a = SessionGenerator(config).generate(7)
    generator = SessionGenerator(config)
    generator.generate(3)
    b = generator.generate(7)
    assert torch.equal(a.y, b.y) and torch.equal(a.bits, b.bits) and a.info == b.info
    other = SessionGenerator(config, split="test").generate(7)
    assert other.info["speed_kmh"] != a.info["speed_kmh"]


def test_first_sessions_are_those_of_the_paper():
    # These parameters do not depend on the device; bits, fading and noise do.
    config = dataclasses.replace(test_set("1dmrs").config, num_slots=1, device="cpu")
    info = SessionGenerator(config, split="test").generate(0).info
    assert info["tdl_model"] == PAPER["tdl_model"]
    for key in ("speed_kmh", "delay_spread_ns", "snr_db", "path_loss_drift_db", "phase"):
        assert info[key] == pytest.approx(PAPER[key], rel=1e-9), key


def test_training_sessions_mix_pilot_patterns():
    generator = SessionGenerator(dataclasses.replace(training_config(6, "cpu"), num_slots=2))
    sessions = [generator.generate(i) for i in range(12)]
    assert {s.info["num_dmrs_symbols"] for s in sessions} == {1, 2}
    assert len({s.info["comb"] for s in sessions}) > 2
    b = generator.batch(range(4))              # different numbers of bits in one batch
    assert make_features(b).bits.shape == (4, 2, 6, 14, 144)


def test_test_set_names():
    assert len(TEST_SETS) == 51
    assert len(match_test_sets(["1dmrs-snr*"])) == 16
    with pytest.raises(KeyError):
        test_set("3dmrs")
