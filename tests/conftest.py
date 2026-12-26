import pytest
import torch

from statefulnrx.features import make_features
from statefulnrx.simulation import ChannelConfig, PilotConfig, SessionGenerator, SimulationConfig


def simulate(num_sessions=1, num_dmrs=1, noiseless=False, snr=28.5, speed=30.0, num_slots=4, **kw):
    """A few short sessions on the CPU."""
    config = SimulationConfig(
        num_slots=num_slots, snr_db=(snr, snr), device="cpu",
        channel=ChannelConfig(speed_grid_kmh=(speed,)),
        pilots=PilotConfig(num_dmrs_symbols=(num_dmrs,)), **kw)
    generator = SessionGenerator(config, split="tests", store_noiseless=noiseless)
    return generator.batch(range(num_sessions))


@pytest.fixture(scope="session")
def batch():
    return simulate(num_sessions=2, noiseless=True)


@pytest.fixture(scope="session")
def features(batch):
    return make_features(batch)


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)
