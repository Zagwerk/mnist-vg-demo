"""Hårdvaruinformation fungerar även utan tillgång till GPU."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from app import environment_info


@pytest.fixture
def known_machine(monkeypatch):
    original_read = Path.read_text

    def read(path, *args, **kwargs):
        if str(path) == "/proc/cpuinfo":
            return "processor : 0\nmodel name : Example CPU\n"
        return original_read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read)
    monkeypatch.setattr(
        environment_info.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(total=64 * 1024**3),
    )


def test_cuda_environment_reports_device_and_memory(monkeypatch, known_machine):
    monkeypatch.setattr(environment_info.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        environment_info.torch.cuda,
        "get_device_properties",
        lambda index: SimpleNamespace(name="Example GPU", total_memory=24 * 1024**3),
    )
    details = environment_info.collect_environment_info()
    assert details["CPU"] == "Example CPU"
    assert details["RAM totalt"] == "64.00 GiB"
    assert details["CUDA tillgängligt"] == "Ja"
    assert details["GPU-modell"] == "Example GPU"
    assert details["VRAM totalt"] == "24.00 GiB"
    assert details["Python-version"]
    assert details["Streamlit-version"]
    assert details["Plattform"]


def test_cpu_only_environment_does_not_query_device(monkeypatch, known_machine):
    monkeypatch.setattr(environment_info.torch.cuda, "is_available", lambda: False)

    def forbidden(*args):
        raise AssertionError("Device properties must not be queried without CUDA.")

    monkeypatch.setattr(environment_info.torch.cuda, "get_device_properties", forbidden)
    details = environment_info.collect_environment_info()
    assert details["CUDA tillgängligt"] == "Nej"
    assert details["GPU-modell"] == "Ej tillgänglig"
    assert details["VRAM totalt"] == "—"


def test_device_query_failure_does_not_hide_other_environment_data(monkeypatch):
    monkeypatch.setattr(environment_info.torch.cuda, "is_available", lambda: True)

    def failed(*args):
        raise RuntimeError("GPU query unavailable")

    monkeypatch.setattr(environment_info.torch.cuda, "get_device_properties", failed)
    details = environment_info.collect_environment_info()
    assert details["CUDA tillgängligt"] == "Ja"
    assert details["GPU-modell"] == "Kunde inte läsas"
    assert details["VRAM totalt"] == "Kunde inte läsas"
    assert details["CPU"]


def test_cpu_name_falls_back_when_proc_is_unavailable(monkeypatch):
    monkeypatch.setattr(environment_info.platform, "processor", lambda: "Portable CPU")
    original_read = Path.read_text

    def read(path, *args, **kwargs):
        if str(path) == "/proc/cpuinfo":
            raise OSError("Not a Linux host")
        return original_read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read)
    monkeypatch.setattr(environment_info.torch.cuda, "is_available", lambda: False)
    assert environment_info.collect_environment_info()["CPU"] == "Portable CPU"
