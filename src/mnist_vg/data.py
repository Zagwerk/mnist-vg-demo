"""Kontrollerade officiella MNIST-delar och reproducerbara stratifierade index."""

import gzip
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data" / "raw"


@dataclass(frozen=True)
class MNISTData:
    """Håll officiella tränings- och testarrayer åtskilda; slå aldrig ihop dem."""

    train_images: np.ndarray
    train_labels: np.ndarray
    test_images: np.ndarray
    test_labels: np.ndarray


@dataclass(frozen=True)
class SplitIndices:
    """Index som avser den officiella träningsdelen, inte det officiella testsetet."""

    train: np.ndarray
    validation: np.ndarray


def array_fingerprint(values: np.ndarray) -> str:
    """Beräkna kontrollsumma för form, datatyp och sammanhängande bytes för spårbarhet."""
    values = np.ascontiguousarray(values)
    digest = hashlib.sha256()
    digest.update(f"{values.shape}:{values.dtype.str}:".encode())
    digest.update(memoryview(values).cast("B"))
    return digest.hexdigest()


def validate_partition(
    images: np.ndarray, labels: np.ndarray, expected_size: int
) -> None:
    """Avvisa felaktiga dimensioner, pixlar av annan typ än uint8 och ogiltiga etiketter."""
    if images.shape != (expected_size, 28, 28):
        raise ValueError(f"Expected ({expected_size}, 28, 28), got {images.shape}.")
    if images.dtype != np.uint8:
        raise ValueError("MNIST pixels must use uint8 (0–255).")
    if labels.shape != (expected_size,) or labels.dtype.kind not in "iu":
        raise ValueError("MNIST labels must be a one-dimensional integer array.")
    if not np.array_equal(np.unique(labels), np.arange(10)):
        raise ValueError("MNIST labels must contain exactly the digits 0–9.")


def _verify_archives(raw_folder: Path, resources: list) -> None:
    """Kontrollera cachade arkiv mot officiella MD5-värden och deras uppackade innehåll."""
    for filename, expected_md5 in resources:
        archive = raw_folder / filename
        extracted = archive.with_suffix("")
        # Torchvision kan återanvända enbart råfiler. Strukturen kontrolleras ovan.
        if not archive.exists():
            continue
        with archive.open("rb") as stream:
            actual = hashlib.file_digest(stream, "md5").hexdigest()
        if actual != expected_md5:
            raise ValueError(f"Corrupted MNIST archive: {archive}.")
        with gzip.open(archive, "rb") as stream:
            archived_digest = hashlib.file_digest(stream, "sha256").hexdigest()
        with extracted.open("rb") as stream:
            raw_digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if archived_digest != raw_digest:
            raise ValueError(f"Corrupted extracted MNIST file: {extracted}.")


def load_mnist(data_root: Path | str = DEFAULT_DATA_ROOT) -> MNISTData:
    """Ladda ned en gång, återanvänd lokala filer och kontrollera båda officiella delarna.

    Testvärden kontrolleras bara för dataintegritet, aldrig för modellval eller
    rapportering av prestanda. Funktionen delar inte upp data och gör ingen utvärdering.
    """
    from torchvision.datasets import MNIST

    data_root = Path(data_root)
    try:
        training = MNIST(root=data_root, train=True, download=True)
        test = MNIST(root=data_root, train=False, download=True)
        data = MNISTData(
            training.data.numpy(),
            training.targets.numpy(),
            test.data.numpy(),
            test.targets.numpy(),
        )
        validate_partition(data.train_images, data.train_labels, 60_000)
        validate_partition(data.test_images, data.test_labels, 10_000)
        _verify_archives(data_root / "MNIST" / "raw", MNIST.resources)
    except Exception as error:
        raise RuntimeError(
            f"Could not load valid MNIST data from {data_root}. "
            "Check the network on first download and available disk space. "
            "For damaged cached data, move the affected MNIST/raw files aside "
            "and retry the download. Original error: " + str(error)
        ) from error
    return data


def make_split(
    labels: np.ndarray, seed: int = 42, validation_size: int = 10_000
) -> SplitIndices:
    """Stratifiera originalets träningsindex och bevara varje exempel exakt en gång."""
    labels = np.asarray(labels)
    if labels.ndim != 1 or not np.array_equal(np.unique(labels), np.arange(10)):
        raise ValueError("Split labels must be a vector containing all ten classes.")
    if not 10 <= validation_size <= len(labels) - 10:
        raise ValueError("Each split must have room for all ten classes.")
    indices = np.arange(len(labels), dtype=np.int64)
    train, validation = train_test_split(
        indices, test_size=validation_size, random_state=seed, stratify=labels
    )
    if np.intersect1d(train, validation).size:
        raise RuntimeError("Training and validation indices overlap.")
    if not np.array_equal(np.sort(np.concatenate([train, validation])), indices):
        raise RuntimeError("Split does not cover the original training partition.")
    for selected in (train, validation):
        if not np.array_equal(np.unique(labels[selected]), np.arange(10)):
            raise ValueError("A split lost at least one class.")
    return SplitIndices(train, validation)


def training_subset(
    indices: np.ndarray, labels: np.ndarray, size: int | None, seed: int = 42
) -> np.ndarray:
    """Välj vid behov ett gemensamt stratifierat urval av enbart träningsindex."""
    if size is None or size == len(indices):
        return indices.copy()
    if not 10 <= size < len(indices):
        raise ValueError(f"Training subset size must be 10–{len(indices)}.")
    selected, _ = train_test_split(
        indices, train_size=size, random_state=seed, stratify=labels[indices]
    )
    if not np.array_equal(np.unique(labels[selected]), np.arange(10)):
        raise ValueError("Training subset lost at least one class.")
    return selected


@dataclass(frozen=True)
class TrainingValidationData:
    """Enbart sparade tränings- och valideringsbilder; officiella testdata läses inte in."""

    train_images: np.ndarray
    train_labels: np.ndarray
    validation_images: np.ndarray
    validation_labels: np.ndarray
    indices: SplitIndices


def load_saved_training_validation(
    data_root: Path = DEFAULT_DATA_ROOT,
    results_dir: Path = PROJECT_ROOT / "results",
) -> TrainingValidationData:
    """Återanvänd exakt samma index som i milstolpe 2 och kontrollera datans ursprung.

    Ingen ny uppdelning eller officiell testtensor skapas. Saknade cachefiler ger
    ett tydligt fel i stället för att starta ett nytt experiment utan användarens vetskap.
    """
    import json

    from torchvision.datasets import MNIST

    try:
        with np.load(results_dir / "classical_split_indices.npz") as saved:
            train = saved["train"].copy()
            validation = saved["validation"].copy()
            selected = saved["selected_train"].copy()
        if (
            train.dtype.kind not in "iu"
            or validation.dtype.kind not in "iu"
            or train.shape != (50_000,)
            or validation.shape != (10_000,)
            or not np.array_equal(selected, train)
            or np.intersect1d(train, validation).size
            or not np.array_equal(np.sort(np.r_[train, validation]), np.arange(60_000))
        ):
            raise ValueError(
                "Expected the saved full 50000/10000 non-overlapping split."
            )
        dataset = MNIST(data_root, train=True, download=False)
        images, labels = dataset.data.numpy(), dataset.targets.numpy()
        validate_partition(images, labels, 60_000)
        _verify_archives(Path(data_root) / "MNIST/raw", MNIST.resources[:2])
        metadata = json.loads(
            (results_dir / "classical_experiment_metadata.json").read_text()
        )
        definition = metadata["split"]
        for key, array in [
            ("training_indices_sha256", train),
            ("validation_indices_sha256", validation),
            ("official_training_images_sha256", images),
            ("official_training_labels_sha256", labels),
        ]:
            if array_fingerprint(array) != definition[key]:
                raise ValueError(f"Saved data provenance mismatch: {key}.")
        for indices in (train, validation):
            if not np.array_equal(np.unique(labels[indices]), np.arange(10)):
                raise ValueError("A saved partition is missing a digit class.")
    except Exception as error:
        raise RuntimeError(
            "Could not reuse the existing MNIST training/validation experiment. "
            "Check the raw cache, saved indices and Milestone 2 metadata. " + str(error)
        ) from error
    return TrainingValidationData(
        images[train],
        labels[train],
        images[validation],
        labels[validation],
        SplitIndices(train, validation),
    )
