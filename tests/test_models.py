import math

import pytest
import torch
from conftest import simulate

from statefulnrx import DeepRx, StatefulNRX
from statefulnrx.features import make_features, noise_variance
from statefulnrx.models.statefulnrx import ReceiverState, qam_constellation
from statefulnrx.train import warm_start

SMALL = dict(width=16)


def test_forward_shapes(features):
    model = StatefulNRX(**SMALL).eval()
    llr, state, aux = model(features.x, return_aux=True)
    B, L = features.x.shape[:2]
    assert llr.shape == (B, L, 6, 14, 144)
    assert aux["prior"].shape == (B, L, 8, 14, 144)
    assert aux["prior_log_variance"].shape == (B, L, 14, 144)
    assert aux["posterior"].shape == (B, L, 8, 144)
    assert aux["coefficients"].shape == (B, L, 14)
    assert aux["statistics"].shape == (B, L, 64)
    assert state.num_slots.tolist() == [L] * B


def test_state_has_1577_numbers_per_user():
    state = StatefulNRX().init_state(1)
    assert sum(t.numel() for t in vars(state).values()) == 1577


def test_slots_can_be_processed_one_at_a_time(features):
    model = StatefulNRX(**SMALL).eval()
    torch.nn.init.normal_(model.film[0].weight, std=0.1)
    together, _ = model(features.x)
    state, single = None, []
    for t in range(features.x.shape[1]):
        llr, state = model(features.x[:, t:t + 1], state)
        single.append(llr)
    assert torch.allclose(together, torch.cat(single, 1), atol=1e-5)


def test_warm_start_keeps_the_llrs(features):
    deeprx = DeepRx(**SMALL).eval()
    for p in deeprx.parameters():              # not at its initialisation, where blocks do nothing
        torch.nn.init.normal_(p, std=0.05)
    model = StatefulNRX(**SMALL)
    warm_start(model, deeprx)
    model.eval()
    assert torch.equal(model(features.x)[0], deeprx(features.x)[0])


def test_warm_start_to_a_higher_modulation():
    low, high = DeepRx(bits_per_symbol=4, **SMALL).eval(), DeepRx(bits_per_symbol=6, **SMALL).eval()
    torch.nn.init.normal_(low.llr_head[-1].weight)
    warm_start(high, low)
    x = torch.randn(1, 1, 22, 14, 144)
    a, b = low(x[:, :, :21])[0], high(x)[0]
    assert torch.equal(a, b[:, :, :4]) and not b[:, :, 4:].any()


def test_empty_state_gives_an_uninformative_prior():
    model = StatefulNRX(**SMALL).eval()
    state, power = model.init_state(2), torch.tensor([0.9, 0.5])
    prior, log_variance, _ = model.predict(state, torch.zeros(2, 64), power)
    assert not prior.any()
    assert torch.allclose(log_variance.exp(), power[:, None, None].expand(2, 14, 144))


def test_prediction_follows_the_first_order_model():
    model = StatefulNRX(**SMALL).eval()
    h, p, c = torch.randn(1, 8, 144), torch.full((1, 144), 0.01), torch.tensor([0.98])
    state = ReceiverState(h, p.log(), torch.zeros(1, 16), torch.ones(1))
    prior, log_variance, a = model.predict(state, torch.zeros(1, 64), c)
    assert torch.allclose(a, torch.full((1, 14), 0.9))        # initial coefficients
    assert torch.allclose(prior[0, :, 5], 0.9 * h[0])
    assert torch.allclose(log_variance.exp(), torch.tensor(0.81 * 0.01 + 0.19 * 0.98))


@pytest.mark.parametrize("q", [4, 6])
def test_soft_symbols(q):
    model = StatefulNRX(bits_per_symbol=q, **SMALL)
    points, labels = qam_constellation(q)
    assert points.abs().square().mean() == pytest.approx(1.0)
    certain = (2 * labels - 1).T.reshape(1, q, 1, -1) * 50
    mean, var = model.soft_symbols(certain)
    assert torch.allclose(mean[0, 0], points) and var.max() < 1e-5
    mean, var = model.soft_symbols(torch.zeros(1, q, 1, 1))
    assert mean.abs().item() < 1e-6 and var.item() == pytest.approx(1.0, rel=1e-5)


def test_update_estimates_the_channel():
    """With the true bits, the update is a least-squares estimate over 4 x 7 REs."""
    batch = simulate(num_dmrs=2, speed=1.0, num_slots=1)
    features = make_features(batch)
    model = StatefulNRX(**SMALL).eval()
    noise = noise_variance(batch)
    llr = (2 * features.bits[:, 0] - 1) * 50
    channel, log_variance = model.update(features.x[:, 0], llr, torch.zeros(1, 16, 14, 144), noise,
                                         1 - noise)
    truth = features.channel[:, 0, ..., -1, :]
    nmse = 10 * math.log10(((channel - truth) ** 2).sum() / (truth ** 2).sum())
    assert nmse < -25
    # The floor starts at -25 dB and dominates the variance from the weights.
    assert torch.allclose(log_variance, torch.tensor(math.log(10 ** -2.5)), atol=0.5)


def test_update_matches_the_equations(batch, features):
    """The vectorised update against the sums of the paper, at one antenna and subcarrier."""
    model = StatefulNRX(**SMALL).eval()
    x, llr = features.x[:1, 0], torch.randn(1, 6, 14, 144) * 5
    noise = noise_variance(batch)[:1]
    c = 1 - noise
    channel, _ = model.update(x, llr, torch.zeros(1, 16, 14, 144), noise, c)
    mean, var = model.soft_symbols(llr)
    r, k = 2, 100
    window = [(s, j) for s in range(10, 14) for j in range(k - 3, k + 4)]
    y = torch.complex(x[0, r], x[0, 4 + r])
    weights = [mean[0, s, j].abs() ** 2 / (c * var[0, s, j] + noise) for s, j in window]
    h = sum(w * y[s, j] / mean[0, s, j]
            for w, (s, j) in zip(weights, window, strict=True)) / sum(weights)
    expected = torch.stack([h.real, h.imag]).squeeze()
    assert torch.allclose(channel[0, [r, 4 + r], k], expected, rtol=1e-3)


def test_every_parameter_is_trained(features):
    from statefulnrx.train import bit_loss, channel_nll
    model = StatefulNRX(prior_dropout=0.0, **SMALL).train()
    llr, _, aux = model(features.x, return_aux=True)
    loss = (bit_loss(llr, features) + channel_nll(aux["prior"], aux["prior_log_variance"],
                                                  features.channel)
            + channel_nll(aux["posterior"], aux["posterior_log_variance"],
                          features.channel[..., -1, :])
            + model.statistics_readout(aux["statistics"]).square().mean())
    loss.backward()
    missing = [n for n, p in model.named_parameters()
               if p.grad is None and not n.startswith("channel_head")]
    assert not missing
