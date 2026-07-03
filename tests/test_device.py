import torch

from src.device import device_name, get_device, seed_everything


def test_get_device_returns_supported_torch_device() -> None:
    device = get_device()

    assert isinstance(device, torch.device)
    assert device.type in {"cuda", "mps", "cpu"}
    assert isinstance(device_name(device), str)


def test_seed_everything_is_reproducible_for_torch() -> None:
    seed_everything(123)
    first = torch.rand(3)
    seed_everything(123)
    second = torch.rand(3)

    assert torch.allclose(first, second)
