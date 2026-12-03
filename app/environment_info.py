"""Läs uppgifter om körmiljö och hårdvara utan att ladda eller köra ML-modeller."""

import platform
from importlib.metadata import version
from pathlib import Path

import psutil
import torch


def collect_environment_info() -> dict[str, str]:
    """Beskriv Streamlit-servern och hantera att CUDA inte är tillgängligt."""
    cpu = platform.processor() or "Okänd"
    try:
        cpu = next(
            (
                line.partition(":")[2].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")
            ),
            cpu,
        )
    except OSError:
        pass

    cuda = "Nej"
    gpu = "Ej tillgänglig"
    vram = "—"
    try:
        if torch.cuda.is_available():
            cuda = "Ja"
            gpu = "Kunde inte läsas"
            vram = "Kunde inte läsas"
            properties = torch.cuda.get_device_properties(0)
            gpu = properties.name
            vram = f"{properties.total_memory / 1024**3:.2f} GiB"
    except (RuntimeError, AssertionError, OSError):
        if cuda != "Ja":
            cuda = "Kunde inte kontrolleras"

    return {
        "Python-version": platform.python_version(),
        "Streamlit-version": version("streamlit"),
        "Plattform": platform.platform(),
        "CPU": cpu,
        "RAM totalt": f"{psutil.virtual_memory().total / 1024**3:.2f} GiB",
        "CUDA tillgängligt": cuda,
        "GPU-modell": gpu,
        "VRAM totalt": vram,
    }
