"""Deterministiska bildförändringar för interaktiva experiment, inte prestandamätning."""

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from mnist_vg.preprocessing import preprocess_uploaded_image


@dataclass(frozen=True)
class Perturbation:
    """Rotation i grader, brus i råa pixelenheter och förskjutning i procent av bildmåtten."""

    angle: int = 0
    noise_std: int = 0
    stroke: int = 0
    shift_x: int = 0
    shift_y: int = 0
    seed: int = 42


def perturb_image(image: Image.Image, settings: Perturbation) -> Image.Image:
    """Rotera, ändra strecktjocklek, förskjut utan omslag och lägg sedan till brus.

    Arbeta internt med ljus förgrund så att ett positivt stroke-värde alltid gör
    siffran tjockare. Återställ därefter bakgrundens ursprungliga polaritet. Rotation
    och förskjutning bevarar ytans storlek; innehåll kan hamna utanför bilden.
    Strecktjockleken anges som filterradie i bildpixlar, inte en inlärd omvandling.
    """
    values = (
        settings.angle,
        settings.noise_std,
        settings.stroke,
        settings.shift_x,
        settings.shift_y,
        settings.seed,
    )
    if not all(isinstance(value, int) for value in values):
        raise ValueError("Perturbation settings must be integers.")
    if (
        abs(settings.angle) > 45
        or not 0 <= settings.noise_std <= 80
        or abs(settings.stroke) > 2
        or abs(settings.shift_x) > 40
        or abs(settings.shift_y) > 40
        or not 0 <= settings.seed <= 2**32 - 1
    ):
        raise ValueError("Perturbation settings are outside the supported range.")
    gray = image.convert("L")
    pixels = np.asarray(gray)
    border = np.concatenate((pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]))
    inverted = bool(np.median(border) > 127)
    working = ImageOps.invert(gray) if inverted else gray.copy()
    if settings.angle:
        working = working.rotate(
            settings.angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=0
        )
    if settings.stroke:
        filter_type = (
            ImageFilter.MaxFilter if settings.stroke > 0 else ImageFilter.MinFilter
        )
        working = working.filter(filter_type(2 * abs(settings.stroke) + 1))
    dx = round(settings.shift_x * working.width / 100)
    dy = round(settings.shift_y * working.height / 100)
    if dx or dy:
        shifted = Image.new("L", working.size, 0)
        shifted.paste(working, (dx, dy))
        working = shifted
    if settings.noise_std:
        rng = np.random.default_rng(settings.seed)
        noise = rng.standard_normal((working.height, working.width), dtype=np.float32)
        noisy = np.asarray(working, dtype=np.float32) + settings.noise_std * noise
        working = Image.fromarray(np.clip(np.rint(noisy), 0, 255).astype(np.uint8))
    return ImageOps.invert(working) if inverted else working


def prepare_experiment(
    image: Image.Image,
    settings: Perturbation,
    *,
    before_preprocessing: bool = False,
    invert: bool | None = None,
    preserve_mnist: bool = False,
) -> tuple[np.ndarray, Image.Image, np.ndarray]:
    """Returnera grundbild, förhandsvisning av valt förändringssteg och rå uint8-indata.

    Läget före förbehandling anpassar den ändrade uppladdningen med befintlig kod.
    Läget efter förbehandling ändrar 28×28-bilden direkt så att omcentrering inte
    döljer en förskjutning. Ingen normalisering görs här; de sparade modellerna gör det.
    """
    baseline = preprocess_uploaded_image(
        image, invert=invert, preserve_mnist=preserve_mnist
    )
    if before_preprocessing:
        preview = perturb_image(image, settings)
        altered = preprocess_uploaded_image(
            preview, invert=invert, preserve_mnist=preserve_mnist
        )
    else:
        preview = perturb_image(Image.fromarray(baseline), settings)
        altered = np.asarray(preview, dtype=np.uint8).copy()
    return baseline, preview, altered
