import importlib
import sys

import pytest
import torch

from citation_relevance.utils.device import get_device, gpu_info


def test_python_version():
    assert sys.version_info[:2] == (3, 11)


@pytest.mark.parametrize("module", ["torch", "torch_geometric", "pyalex", "sentence_transformers", "pandas",
                                    "pyarrow", "sklearn", "deap", "optuna", "matplotlib"])
def test_dependency_imports(module):
    importlib.import_module(module)


def test_graph_layers_available():
    from torch_geometric.nn import GATConv, HANConv  # noqa: F401


def test_device_detection_matches_torch():
    device = get_device("auto")
    assert device.type == ("cuda" if torch.cuda.is_available() else "cpu")
    assert get_device("cpu").type == "cpu"
    assert gpu_info()["available"] == torch.cuda.is_available()


def test_tensor_on_selected_device():
    device = get_device("auto")
    x = torch.ones(2, 2, device=device)
    assert float((x @ x).sum()) == 8.0


# ------------------------------------------------------------------ GPU memory check before a training
def test_training_stops_with_a_clear_message_when_gpu_memory_is_not_free(monkeypatch):
    from citation_relevance.utils import device

    gib = 2**30
    monkeypatch.setattr(device.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(device.torch.cuda, "mem_get_info", lambda *_: (int(11.4 * gib), 20 * gib))
    monkeypatch.setattr(device, "gpu_processes", lambda: "4242, python, 8500 MiB")
    with pytest.raises(SystemExit) as stop:
        device.prepare_gpu(16, "Entraînement du GAT")
    message = str(stop.value)
    assert "Entraînement du GAT" in message and "11.4 Gio" in message and "16 Gio requis" in message
    assert "4242, python, 8500 MiB" in message and "Rien n'a été lancé" in message


def test_enough_gpu_memory_sets_the_cap(monkeypatch):
    from citation_relevance.utils import device

    gib, fractions = 2**30, []
    monkeypatch.setattr(device.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(device.torch.cuda, "mem_get_info", lambda *_: (int(18.2 * gib), 20 * gib))
    monkeypatch.setattr(device.torch.cuda, "set_per_process_memory_fraction", fractions.append)
    assert round(device.prepare_gpu(16, "Entraînement"), 1) == 18.2
    assert fractions == [(16 - device.CUDA_CONTEXT_GIB) / 20]      # PyTorch never goes over the cap


def test_no_gpu_stops_too(monkeypatch):
    from citation_relevance.utils import device

    monkeypatch.setattr(device.torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit, match="aucun GPU"):
        device.require_gpu_memory(16, "Entraînement")
