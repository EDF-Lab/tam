# SPDX-FileCopyrightText: 2025-2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later

import ast
import inspect
from pathlib import Path

import pytest
import torch
import tam
from tam.common.hardware import hw
from tam.model._memory import get_safe_chunk_size

def test_hardware_detection():
    """Ensures the Hardware Abstraction Layer selects a valid device."""
    device = hw.device
    assert isinstance(device, torch.device), "Hardware manager did not return a valid torch.device"

    # It should fallback to CPU if no GPU/MPS is available on the CI runner
    if not torch.cuda.is_available() and not torch.backends.mps.is_available():
        assert device.type == 'cpu'

def test_chunking_logic():
    """Ensures the anti-OOM chunk calculation returns valid batch sizes."""
    safe_batch = get_safe_chunk_size(
        total_samples=1000,
        total_d=500,
        device=hw.device
    )

    assert isinstance(safe_batch, int), "Batch size must be an integer."
    assert 1 <= safe_batch <= 1000, "Safe batch size is out of logical bounds."


def test_the_oom_handler_accepts_the_device_of_the_caller():
    cpu = torch.device("cpu")
    with pytest.warns(UserWarning, match="Reducing batch"):
        batch, device = hw.handle_oom(current_batch=8, device=cpu, context="test", allow_cpu_fallback=True)
    assert (batch, device) == (4, cpu)
    with pytest.raises(MemoryError):
        hw.handle_oom(current_batch=1, device=cpu, context="test", allow_cpu_fallback=True)


def test_every_call_of_the_oom_handler_matches_its_signature():
    signature = inspect.signature(hw.handle_oom)
    calls = 0
    for path in Path(tam.__file__).parent.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "handle_oom":
                signature.bind(*node.args, **{k.arg: None for k in node.keywords})
                calls += 1
    assert calls >= 12
