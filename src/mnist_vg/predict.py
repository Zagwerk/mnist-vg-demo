"""Läs in betrodda tränade pipelines och återanvänd dem för MNIST-prediktioner."""

from pathlib import Path

import joblib
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted


class ModelLoadError(ValueError):
    """En betrodd modellfil som saknas, är skadad, inkompatibel eller har oväntat format."""


class DigitPredictor:
    """Återanvändbar prediktor för råa MNIST-heltalsarrayer, även enskilda bilder.

    Läs bara betrodda joblib-filer: deserialisering kan köra Python-kod.
    Sannolikhetsestimat är inte automatiskt kalibrerade. SVC:s beslutspoäng är
    okalibrerade och får aldrig presenteras som sannolikheter.
    """

    def __init__(self, model_path: Path | str):
        try:
            self.pipeline = joblib.load(model_path)
            if not isinstance(self.pipeline, Pipeline):
                raise TypeError("Expected a complete fitted Scikit-learn pipeline.")
            check_is_fitted(self.pipeline)
            if not np.array_equal(self.pipeline.classes_, np.arange(10)):
                raise ValueError("Expected fitted digit classes 0–9.")
        except Exception as error:
            raise ModelLoadError(
                "Modellen kunde inte laddas. Kontrollera att projektets betrodda "
                "modellfil finns, är oskadad och använder rätt biblioteksversioner."
            ) from error

    def predict(self, images: np.ndarray) -> np.ndarray:
        """Returnera en sifferetikett per bild utan ny träning eller modellinläsning."""
        return self.pipeline.predict(images)

    def scores(self, images: np.ndarray) -> dict:
        """Märk sannolikhetsestimat och okalibrerade beslutspoäng tydligt."""
        result = {
            "classes": self.pipeline.classes_.copy(),
            "kind": None,
            "values": None,
            "calibrated": False,
        }
        if hasattr(self.pipeline, "predict_proba"):
            result.update(
                kind="probability_estimates", values=self.pipeline.predict_proba(images)
            )
        elif hasattr(self.pipeline, "decision_function"):
            result.update(
                kind="uncalibrated_decision_scores",
                values=self.pipeline.decision_function(images),
            )
        return result


def available_models(comparison_path: Path, model_dir: Path) -> list[dict]:
    """Läs betrodda projektmetadata och tillåt bara kända lokala modellfilnamn."""
    import json

    supported = {"logistic_regression", "random_forest", "svm_rbf"}
    records = json.loads(comparison_path.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise TypeError("Modelljämförelsen har fel format.")
    available = []
    seen = set()
    for record in records:
        if not isinstance(record, dict):
            raise TypeError("Modelljämförelsen innehåller en ogiltig rad.")
        name = record.get("model")
        if name not in supported or name in seen:
            raise ValueError(
                "Modelljämförelsen innehåller ett okänt eller dubblerat modellnamn."
            )
        seen.add(name)
        if (model_dir / f"{name}.joblib").is_file() and record.get(
            "serialization_verified"
        ):
            available.append(record)
    if len({r.get("training_indices_sha256") for r in available}) > 1:
        raise ValueError(
            "Modellerna har olika träningsurval och kan inte jämföras rättvist."
        )
    if (
        len({r.get("split", {}).get("validation_indices_sha256") for r in available})
        > 1
    ):
        raise ValueError("Modellerna har utvärderats på olika valideringsbilder.")
    return available


class CNNPredictor:
    """Återskapa betrodda sparade state_dict-vikter för återanvändbar CPU-/GPU-inferens."""

    def __init__(
        self, model_path: Path | str, metadata_path: Path | str, device: str = "cpu"
    ):
        import hashlib
        import json

        import torch

        from mnist_vg.cnn import ARCHITECTURE_ID, MNISTCNN, parameter_count

        try:
            self.metadata = json.loads(Path(metadata_path).read_text())
            if self.metadata["architecture_id"] != ARCHITECTURE_ID:
                raise ValueError("Unknown CNN architecture identifier.")
            expected_preprocessing = {
                "normalization": "divide_by_255",
                "dtype": "float32",
                "shape": [1, 28, 28],
                "input": "uint8_0_255",
            }
            if self.metadata["preprocessing"] != expected_preprocessing:
                raise ValueError("Unsupported CNN preprocessing specification.")
            if device == "auto":
                if torch.cuda.is_available():
                    device = "cuda"
                else:
                    device = "cpu"
            self.device = torch.device(device)
            self.model = MNISTCNN(**self.metadata["architecture_configuration"])
            with Path(model_path).open("rb") as stream:
                actual_digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual_digest != self.metadata["checkpoint_sha256"]:
                raise ValueError("CNN checkpoint checksum mismatch.")
            weights = torch.load(model_path, map_location="cpu", weights_only=True)
            self.model.load_state_dict(weights, strict=True)
            if parameter_count(self.model) != self.metadata["trainable_parameters"]:
                raise ValueError("CNN parameter count mismatch.")
            self.model.to(self.device).eval()
            self.classes_ = np.arange(10)
        except Exception as error:
            raise ModelLoadError(
                "CNN-modellen kunde inte laddas. Kontrollera vikter, metadata och vald enhet."
            ) from error

    def _logits(self, images: np.ndarray) -> np.ndarray:
        import torch

        from mnist_vg.cnn import image_tensor

        with torch.inference_mode():
            logits = self.model(image_tensor(images).to(self.device))
            # Kopiering till CPU synkroniserar CUDA innan ett tidmätt anrop avslutas.
            return logits.cpu().numpy()

    def predict(self, images: np.ndarray) -> np.ndarray:
        """Returnera sifferetiketter från logits utan att använda softmax."""
        return self._logits(images).argmax(axis=1)

    def scores(self, images: np.ndarray) -> dict:
        """Returnera softmax-estimat tydligt åtskilda från kalibrerad säkerhet."""
        import torch

        logits = torch.from_numpy(self._logits(images))
        return {
            "classes": self.classes_.copy(),
            "kind": "probability_estimates",
            "calibrated": False,
            "values": logits.softmax(dim=1).numpy(),
        }


def available_cnn(
    metadata_path: Path, checkpoint_path: Path, classical_records: list[dict]
) -> dict | None:
    """Tillåt bara en komplett CNN med verifierad kontrollsumma och samma datauppdelning."""
    import json

    if not metadata_path.is_file() or not checkpoint_path.is_file():
        return None
    try:
        metadata = json.loads(metadata_path.read_text())
        if metadata.get("fast") or metadata.get("status") != "complete":
            return None
        if not classical_records:
            return None
        for record in classical_records:
            if (
                metadata["training_indices_sha256"] != record["training_indices_sha256"]
                or metadata["split"]["validation_indices_sha256"]
                != record["split"]["validation_indices_sha256"]
            ):
                return None
        # Kontrollera både vikter och JSON så att trasiga modeller inte visas som val.
        CNNPredictor(checkpoint_path, metadata_path, device="cpu")
        return metadata
    except (OSError, ValueError, KeyError, TypeError):
        return None
