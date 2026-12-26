"""StatefulNRX: a neural receiver for the 5G NR uplink with an internal state.

    from statefulnrx import load_receiver
    receiver = load_receiver("checkpoints/statefulnrx_s0.pt")
    llr, state = receiver(x)              # x: [users, slots, 22, 14, 144]
    llr, state = receiver(next_x, state)

The simulation (:mod:`statefulnrx.simulation`) needs Sionna; the receivers need PyTorch only.
"""
from .checkpoint import load_receiver, save_receiver
from .models import DeepRx, ReceiverState, StatefulNRX

__version__ = "1.0.0"
__all__ = ["DeepRx", "ReceiverState", "StatefulNRX", "load_receiver", "save_receiver"]
