import os
import sys

# Tuned configuration uses LNC=1; must be set before torch (and so torch_neuronx) is imported.
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "1")

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

MODEL_DIR = os.environ.get("REAL_ESRGAN_MODEL_DIR", os.path.expanduser("~/models/real-esrgan"))
INPUT_DIR = os.environ.get("REAL_ESRGAN_INPUT_DIR", "/tmp/upstream/Real-ESRGAN/inputs")


def weights(name):
    p = os.path.join(MODEL_DIR, f"{name}.pth")
    if not os.path.isfile(p):
        pytest.skip(f"missing checkpoint {p}")
    return p


def image(name):
    p = os.path.join(INPUT_DIR, name)
    if not os.path.isfile(p):
        pytest.skip(f"missing input {p}")
    return p
