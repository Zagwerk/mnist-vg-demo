"""Gemensamma återanvändbara krav på råa MNIST-bilder för träning och inferens."""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


def normalize_images(images: np.ndarray) -> np.ndarray:
    """Omvandla råa heltalspixlar 0–255 till float32-batchar med formen (N, 28, 28).

    En enda bild med formen (28, 28) accepteras. Flyttal avvisas avsiktligt för
    att undvika att redan skalade bilder normaliseras två gånger. Funktionen ändrar
    inte storlek, centrering eller polaritet och anpassar inte godtyckliga uppladdningar.
    """
    images = np.asarray(images)
    if images.shape == (28, 28):
        images = images[np.newaxis, :, :]
    if images.ndim != 3 or images.shape[1:] != (28, 28) or len(images) == 0:
        raise ValueError("Expected one (28, 28) image or a nonempty (N, 28, 28) batch.")
    if images.dtype.kind not in "iu" or images.min() < 0 or images.max() > 255:
        raise ValueError("Expected integer raw pixels in [0, 255], not scaled floats.")
    return images.astype(np.float32) / np.float32(255.0)


def prepare_features(images: np.ndarray) -> np.ndarray:
    """Returnera fast skalade MNIST-egenskaper utplattade i C-ordning, med formen (N, 784)."""
    normalized = normalize_images(images)
    return normalized.reshape(len(normalized), 784)


class MNISTPreprocessor(TransformerMixin, BaseEstimator):
    """Tillståndslös skalning i en uttryckligen anpassad och serialiserbar sklearn-pipeline."""

    def fit(self, X: np.ndarray, y: np.ndarray | None = None):
        """Kontrollera bildkraven; ingen databeroende statistik lärs in."""
        prepare_features(X[:1])
        self.n_features_out_ = 784
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Tillämpa exakt samma omvandling under träning och inferens."""
        check_is_fitted(self, "n_features_out_")
        return prepare_features(X)


class ImageInputError(ValueError):
    """En ogiltig eller olämplig uppladdad bild, med ett svenskt användarmeddelande."""


MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_IMAGE_SIDE = 4096
MAX_IMAGE_PIXELS = 8_000_000


def _check_image_size(size: tuple[int, int]) -> None:
    width, height = size
    if min(size) < 2 or max(size) > MAX_IMAGE_SIDE or width * height > MAX_IMAGE_PIXELS:
        raise ImageInputError(
            "Bilden måste vara minst 2×2 pixlar, högst 4096 pixlar per sida "
            "och högst 8 miljoner pixlar totalt."
        )


def load_uploaded_image(source):
    """Avkoda enbart PNG/JPEG i minnet, begränsa minnesanvändningen och tillämpa EXIF.

    Acceptera bytes eller en binär ström. Transparens läggs på vit bakgrund.
    Filinnehållet avgör formatet; filändelsen betraktas inte som tillförlitlig.
    """
    import io
    import warnings

    from PIL import Image, ImageOps, UnidentifiedImageError

    if isinstance(source, bytes):
        payload = source
    else:
        payload = source.read(MAX_UPLOAD_BYTES + 1)
    if not payload or len(payload) > MAX_UPLOAD_BYTES:
        raise ImageInputError("Välj en bildfil som är högst 5 MiB stor.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(payload)) as image:
                if image.format not in {"PNG", "JPEG"}:
                    raise ImageInputError("Endast PNG-, JPG- och JPEG-bilder stöds.")
                _check_image_size(image.size)
                image.verify()
            with Image.open(io.BytesIO(payload)) as image:
                image = ImageOps.exif_transpose(image)
                _check_image_size(image.size)
                rgba = image.convert("RGBA")
                background = Image.new("RGBA", rgba.size, "white")
                return Image.alpha_composite(background, rgba).convert("RGB")
    except ImageInputError:
        raise
    except (
        UnidentifiedImageError,
        OSError,
        SyntaxError,
        ValueError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
    ) as error:
        raise ImageInputError(
            "Bilden kunde inte läsas. Filen kan vara skadad."
        ) from error


def preprocess_uploaded_image(
    image, *, invert: bool | None = None, preserve_mnist: bool = False
) -> np.ndarray:
    """Omvandla en avkodad Pillow-bild till rå MNIST i uint8, aldrig skalade egenskaper.

    Automatisk polaritet använder medianljusheten längs kanten. Ett manuellt
    booleskt värde åsidosätter detta. Beskär förgrunden, ändra proportionellt till
    högst 20×20, placera på svart 28×28 och flytta mot intensitetstyngdpunkten
    (13.5, 13.5). Förskjutningen begränsas så att inga pixlar med värde över noll
    förloras. Inga inlärda parametrar, skärpefilter eller automatisk kontraststräckning
    används.

    preserve_mnist hoppar över polaritet och geometri för en befintlig 28×28-bild
    med ljus siffra på mörk bakgrund. Detta bevarar träningsrepresentationen.
    """
    from PIL import Image

    _check_image_size(image.size)
    pixels = np.asarray(image.convert("L"), dtype=np.uint8).copy()
    if preserve_mnist:
        if pixels.shape != (28, 28):
            raise ImageInputError("MNIST-läget kräver en bild med exakt 28×28 pixlar.")
        if invert is not None:
            raise ImageInputError("Manuell invertering används inte i MNIST-läget.")
        if (
            int(pixels.max()) - int(pixels.min()) < 25
            or np.count_nonzero(pixels > 25) < 4
        ):
            raise ImageInputError(
                "Bilden är tom eller innehåller för lite tydlig handskrift."
            )
        return pixels

    border = np.concatenate([pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]])
    if invert is None:
        invert = bool(np.median(border) > 127)
    if invert:
        pixels = 255 - pixels
    border_level = float(np.median(255 - border if invert else border))
    pixels = np.clip(pixels.astype(np.float32) - border_level, 0, 255).astype(np.uint8)
    peak = int(pixels.max())
    mask = pixels >= max(20, peak * 0.15)
    if peak < 25 or np.count_nonzero(mask) < 4:
        raise ImageInputError(
            "Bilden är tom eller innehåller för lite tydlig handskrift."
        )
    rows, columns = np.nonzero(mask)
    cropped = pixels[rows.min() : rows.max() + 1, columns.min() : columns.max() + 1]
    height, width = cropped.shape
    ratio = 20 / max(height, width)
    size = (max(1, round(width * ratio)), max(1, round(height * ratio)))
    resized = Image.fromarray(cropped).resize(size, Image.Resampling.LANCZOS)
    canvas = np.zeros((28, 28), dtype=np.uint8)
    left, top = (28 - size[0]) // 2, (28 - size[1]) // 2
    canvas[top : top + size[1], left : left + size[0]] = np.asarray(resized)
    weights = canvas.astype(np.float64)
    total = weights.sum()
    if total == 0:
        raise ImageInputError(
            "Siffran försvann vid storleksändringen. Välj en tydligare bild."
        )
    yy, xx = np.indices(canvas.shape)
    dy = round(13.5 - float((yy * weights).sum() / total))
    dx = round(13.5 - float((xx * weights).sum() / total))
    active_y, active_x = np.nonzero(canvas)
    dy = int(np.clip(dy, -active_y.min(), 27 - active_y.max()))
    dx = int(np.clip(dx, -active_x.min(), 27 - active_x.max()))
    centered = np.zeros_like(canvas)
    source_y = slice(max(0, -dy), min(28, 28 - dy))
    source_x = slice(max(0, -dx), min(28, 28 - dx))
    centered[max(0, dy) : min(28, 28 + dy), max(0, dx) : min(28, 28 + dx)] = canvas[
        source_y, source_x
    ]
    return centered
