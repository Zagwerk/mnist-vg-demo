"""Mått, tidtagning, figurer och maskinläsbara rapporter med tydlig datadel."""

import json
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)


def save_json(path: Path, content: dict | list) -> None:
    """Skriv strikt JSON i UTF-8 och avvisa mätvärden som inte är ändliga."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(content, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def predict_batches(model, images: np.ndarray, batch_size: int = 1000) -> np.ndarray:
    """Begränsa minnesanvändningen vid prediktion utan att ändra den tränade pipelinen."""
    return np.concatenate(
        [
            model.predict(images[start : start + batch_size])
            for start in range(0, len(images), batch_size)
        ]
    )


def evaluate_validation(model, images: np.ndarray, labels: np.ndarray) -> tuple:
    """Mät ett prediktionspass på valideringsdata samt makro- och klassvisa mått.

    Tidtagningen omfattar förbehandling och batchar men inte inläsning eller figurer.
    Det är en enda mätning av förfluten tid, inte en upprepad latensmätning.
    """
    started = perf_counter()
    predictions = predict_batches(model, images)
    seconds = perf_counter() - started
    return metrics_from_predictions(
        labels, predictions, prediction_seconds=seconds
    ), predictions


def metrics_from_predictions(
    labels: np.ndarray,
    predictions: np.ndarray,
    *,
    prediction_seconds: float = 0.0,
    partition: str = "validation",
) -> dict:
    """Beräkna samma mått från sparade prediktioner utan ny inferens."""
    if partition not in {"validation", "test"}:
        raise ValueError("Partition must be validation or test.")
    error_analysis(labels, predictions)
    digits = np.arange(10)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, labels=digits, average="macro", zero_division=0
    )
    matrix = confusion_matrix(labels, predictions, labels=digits)
    off_diagonal = matrix.copy()
    np.fill_diagonal(off_diagonal, 0)
    pairs = sorted(
        (
            (int(off_diagonal[a, b]), a, b)
            for a in range(10)
            for b in range(10)
            if a != b and off_diagonal[a, b] > 0
        ),
        reverse=True,
    )[:5]
    metrics = {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1),
        "prediction_seconds": prediction_seconds,
        "prediction_seconds_per_image": prediction_seconds / len(labels),
        f"{partition}_samples": len(labels),
        "averaging": "macro",
        "zero_division": 0,
        "evaluation_partition": partition,
        "classification_report": classification_report(
            labels, predictions, labels=digits, output_dict=True, zero_division=0
        ),
        "confusion_matrix": matrix.tolist(),
        "top_confusions": [
            {"true": a, "predicted": b, "count": count} for count, a, b in pairs
        ],
    }
    metrics["f1_weighted"] = metrics["classification_report"]["weighted avg"][
        "f1-score"
    ]
    return metrics


def save_validation_figures(
    metrics: dict,
    images: np.ndarray,
    labels: np.ndarray,
    predictions: np.ndarray,
    model_name: str,
    figure_dir: Path,
    *,
    partition: str = "validation",
) -> None:
    """Spara förväxlingsmatris och deterministiskt felgalleri med angiven datadel."""
    if partition not in {"validation", "test"}:
        raise ValueError("Partition must be validation or test.")
    partition_label = "Test" if partition == "test" else "Validering"
    figure_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay(
        np.asarray(metrics["confusion_matrix"]), display_labels=np.arange(10)
    ).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set(
        title=f"{partition_label}: {model_name}",
        xlabel="Predikterad siffra",
        ylabel="Verklig siffra",
    )
    fig.tight_layout()
    fig.savefig(figure_dir / f"{model_name}_confusion_matrix.png", dpi=140)
    plt.close(fig)

    error_indices = np.flatnonzero(labels != predictions)[:16]
    fig, axes = plt.subplots(2, 8, figsize=(13, 4))
    for ax in axes.flat:
        ax.axis("off")
    for index, ax in zip(error_indices, axes.flat):
        ax.imshow(images[index], cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"Sant {labels[index]}, svar {predictions[index]}", fontsize=9)
    fig.suptitle(f"{partition_label}: första {len(error_indices)} felen, {model_name}")
    fig.tight_layout()
    fig.savefig(figure_dir / f"{model_name}_{partition}_errors.png", dpi=140)
    plt.close(fig)


def write_swedish_summary(records: list[dict], path: Path) -> None:
    """Beskriv bara faktiskt uppmätta valideringskörningar och deras begränsningar."""
    ranked = sorted(records, key=lambda r: (r["f1_macro"], r["accuracy"]), reverse=True)
    lines = [
        "# Klassiska modeller – valideringsresultat",
        "",
        (
            "Detta är validering, inte slutlig generaliseringsprestanda. Det officiella "
            "testsetet har inte predikterats eller utvärderats."
        ),
        "",
        "## Metod och modellval",
        "",
        (
            "Originalets 60 000 träningsbilder delas stratifierat i 50 000 för träning "
            "och 10 000 för validering. Testets 10 000 bilder hålls separat. Frö, index, "
            "datakontrollsummor och biblioteksversioner sparas med experimentet."
        ),
        "",
        (
            "Logistisk regression är en tolkbar linjär baslinje. Random Forest kan "
            "fånga icke-linjära samband med en ensemble av träd. RBF-SVM modellerar "
            "icke-linjära beslutsgränser men kan kräva mer träningstid. Konfigurationerna "
            "är fasta första val, inte resultat av en stor hyperparametersökning."
        ),
        "",
        (
            "Alla pipelines konverterar råa heltalspixlar till float32, dividerar med "
            "255 och plattar ut bilden till 784 värden. Ingen inlärd skalare används. "
            "SVM använder gamma='scale', vars värde bestäms av träningsdata i fit. "
            "Endast träning anpassar modellerna."
        ),
        "",
        (
            "Primärt jämförelsemått är makro-F1; accuracy är komplement. Precision "
            "och recall är makromedelvärden. Nollnämnare hanteras med zero_division=0."
        ),
        "",
        "| Modell | Träningsbilder | Accuracy | Makro-F1 | Träning (s) | Prediktion (s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in ranked:
        lines.append(
            f"| {r['model']} | {r['training_samples']} | {r['accuracy']:.5f} | "
            f"{r['f1_macro']:.5f} | {r['training_seconds']:.2f} | "
            f"{r['prediction_seconds']:.2f} |"
        )
    winner = ranked[0]
    fastest_fit = min(records, key=lambda r: r["training_seconds"])
    fastest_prediction = min(records, key=lambda r: r["prediction_seconds"])
    lines += [
        "",
        (
            f"Bäst uppmätt makro-F1: **{winner['model']}**. Den modellen bör "
            "övervägas för nästa milstolpe utifrån denna validering."
        ),
        "",
        "## Kostnader och begränsningar",
        "",
        (
            "Tiderna är en enda CPU-körning per modell. Träningstid omfattar hela "
            "pipeline-fit; prediktionstid omfattar förbehandling och batchad "
            "prediktion för valideringen, men inte laddning eller figurer. "
            "Processens högsta RSS är kumulativ och är inte modellens isolerade "
            "minnesbehov. Maskin- och trådinställningar finns i metadata."
        ),
        "",
        (
            "En högre accuracy eller makro-F1 måste vägas mot den uppmätta "
            "träningstiden, inferenstiden och artefaktstorleken i jämförelsefilen. "
            "Trädensemble och RBF-SVM är mer komplexa än den linjära baslinjen."
        ),
        "",
        (
            f"Snabbast träning i körningen: {fastest_fit['model']} "
            f"({fastest_fit['training_seconds']:.3f} s). Snabbast valideringsprediktion: "
            f"{fastest_prediction['model']} "
            f"({fastest_prediction['prediction_seconds']:.3f} s för 10 000 bilder). "
            f"Modellen med högst makro-F1, {winner['model']}, krävde "
            f"{winner['training_seconds']:.3f} s träning och "
            f"{winner['prediction_seconds']:.3f} s prediktion."
        ),
    ]
    sizes = {r["training_samples"] for r in records}
    hashes = {r["training_indices_sha256"] for r in records}
    if len(sizes) != 1 or len(hashes) != 1:
        lines += [
            "",
            (
                "VARNING: modellerna har olika träningsvillkor och får inte "
                "jämföras som en rättvis gemensam körning."
            ),
        ]
    else:
        lines += [
            "",
            (
                f"Alla redovisade modeller använde exakt samma {next(iter(sizes))} "
                "träningsbilder och samma validering."
            ),
        ]
    if any(r["fast"] for r in records):
        lines += [
            "",
            (
                "Detta är ett röktest med reducerad träning och förenklade "
                "inställningar, inte huvudexperimentet."
            ),
        ]
    for r in ranked:
        confusions = ", ".join(
            f"{p['true']}→{p['predicted']} ({p['count']})" for p in r["top_confusions"]
        )
        lines += [
            "",
            (
                f"**{r['model']}**, vanligaste valideringsförväxlingar: "
                f"{confusions or 'inga'}. Se även felgalleriet för konkreta bilder."
            ),
        ]
    lines += [
        "",
        (
            "Felgallerierna visar de första felen i en fast ordning, inte ett "
            "representativt urval av alla misstag. Liknande former, lutning och "
            "strecktjocklek är möjliga förklaringar som måste granskas mot bilderna."
        ),
        "",
        (
            "Överanpassning kan förekomma med djupa träd, stor C eller flexibel "
            "RBF-kärna; en linjär modell kan i stället underanpassa icke-linjära mönster. "
            "Ingen tränings-/valideringsskillnad eller inlärningskurva har mätts här, "
            "så detta är risker, inte en uppmätt diagnos. En enda uppdelning ger "
            "osäkerhet och garanterar inte separata skribenter. Upprepat modellval "
            "på samma validering kan också bli optimistiskt. Egna bilder kan avvika "
            "från standardiserat MNIST."
        ),
        "",
        (
            "Nästa milstolpe: lås modell och konfiguration, planera en enda slutlig "
            "utvärdering på den officiella testpartitionen och utveckla robust "
            "bildförbehandling för framtida inferens. CNN och Streamlit ingår inte här."
        ),
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def select_model(records: list[dict]) -> dict:
    """Rangordna efter makro-F1, accuracy, lägre prediktionstid och sedan modellnamn."""
    if not records:
        raise ValueError("Inga utvärderade modeller är tillgängliga.")
    for record in records:
        for key in ("f1_macro", "accuracy", "prediction_seconds"):
            if not np.isfinite(record[key]):
                raise ValueError("Modellmåtten måste vara ändliga tal.")
    return min(
        records,
        key=lambda r: (
            -r["f1_macro"],
            -r["accuracy"],
            r.get("selection_prediction_seconds", r["prediction_seconds"]),
            r["model"],
        ),
    )


def error_analysis(labels: np.ndarray, predictions: np.ndarray) -> dict:
    """Räkna riktade förväxlingar, klassvisa fel, recall och exakta index för felen."""
    labels, predictions = np.asarray(labels), np.asarray(predictions)
    if (
        labels.ndim != 1
        or labels.shape != predictions.shape
        or len(labels) == 0
        or not np.isin(labels, np.arange(10)).all()
        or not np.isin(predictions, np.arange(10)).all()
    ):
        raise ValueError("Expected aligned, nonempty digit labels and predictions.")
    matrix = confusion_matrix(labels, predictions, labels=np.arange(10))
    support = matrix.sum(axis=1)
    correct = np.diag(matrix)
    recall = np.divide(
        correct, support, out=np.zeros(10, dtype=float), where=support != 0
    )
    pairs = sorted(
        [
            (int(matrix[a, b]), a, b)
            for a in range(10)
            for b in range(10)
            if a != b and matrix[a, b]
        ],
        key=lambda item: (-item[0], item[1], item[2]),
    )
    return {
        "total_errors": int(np.sum(labels != predictions)),
        "error_indices": np.flatnonzero(labels != predictions).tolist(),
        "confusion_matrix": matrix.tolist(),
        "per_class": [
            {
                "digit": i,
                "samples": int(support[i]),
                "errors": int(support[i] - correct[i]),
                "recall": float(recall[i]),
            }
            for i in range(10)
        ],
        "confused_pairs": [
            {"true": a, "predicted": b, "count": n} for n, a, b in pairs
        ],
    }


def compare_saved_models(
    results_dir: Path,
    model_dir: Path,
    output_dir: Path,
    data_root: Path,
) -> list[dict]:
    """Utvärdera betrodda pipelines igen på sparade valideringsindex, aldrig på testdata.

    Befintliga filer från milstolpe 2 läses enbart. Nya mätningar och figurer sparas
    i output_dir; träningstiderna hämtas från ursprungliga metadata.
    """
    from threadpoolctl import threadpool_limits
    from torchvision.datasets import MNIST

    from mnist_vg.data import array_fingerprint, validate_partition
    from mnist_vg.predict import DigitPredictor

    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            "Choose an empty output directory to preserve existing results."
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    records = json.loads((results_dir / "classical_model_comparison.json").read_text())
    expected = {"logistic_regression", "random_forest", "svm_rbf"}
    if {r["model"] for r in records} != expected or len(records) != 3:
        raise ValueError(
            "Expected one recorded main experiment for each classical model."
        )
    if len({r["training_indices_sha256"] for r in records}) != 1:
        raise ValueError(
            "Training conditions differ; a shared-subset comparison is required."
        )
    indices = np.load(results_dir / "classical_split_indices.npz")
    train, validation = indices["train"], indices["validation"]
    if (
        len(train) != 50_000
        or len(validation) != 10_000
        or np.intersect1d(train, validation).size
        or not np.array_equal(np.sort(np.r_[train, validation]), np.arange(60_000))
    ):
        raise ValueError(
            "Saved training/validation indices do not define the required split."
        )
    # Läs bara originalets träningsfiler; skapa inte det officiella testdatasetet.
    dataset = MNIST(data_root, train=True, download=False)
    images, labels = dataset.data.numpy(), dataset.targets.numpy()
    validate_partition(images, labels, 60_000)
    X, y = images[validation], labels[validation]
    updated = []
    for record in records:
        definition = record["split"]
        if (
            definition["validation_indices_sha256"] != array_fingerprint(validation)
            or definition["official_training_images_sha256"]
            != array_fingerprint(images)
            or definition["official_training_labels_sha256"]
            != array_fingerprint(labels)
            or record["training_indices_sha256"]
            != array_fingerprint(indices["selected_train"])
            or record["training_samples"] != len(indices["selected_train"])
        ):
            raise ValueError(
                "Saved data or indices differ from the recorded experiment."
            )
        print(f"Validerar sparad modell: {record['model']}", flush=True)
        predictor = DigitPredictor(model_dir / f"{record['model']}.joblib")
        with threadpool_limits(limits=4):
            metrics, predictions = evaluate_validation(predictor.pipeline, X, y)
        previous = np.genfromtxt(
            results_dir / f"{record['model']}_validation_predictions.csv",
            delimiter=",",
            names=True,
            dtype=np.int64,
        )
        if (
            not np.array_equal(previous["official_training_index"], validation)
            or not np.array_equal(previous["true_digit"], y)
            or not np.array_equal(previous["predicted_digit"], predictions)
        ):
            raise ValueError(
                "Reloaded model predictions differ from the saved validation run."
            )
        analysis = error_analysis(y, predictions)
        refreshed = {
            **record,
            **metrics,
            "error_analysis": analysis,
            "original_prediction_seconds": record["prediction_seconds"],
            "validation_recheck": True,
        }
        save_validation_figures(
            metrics, X, y, predictions, record["model"], output_dir / "figures"
        )
        updated.append(refreshed)
    save_json(output_dir / "validation_comparison.json", updated)
    write_evaluation_report(updated, output_dir / "model_evaluation_report.md")
    return updated


def write_evaluation_report(records: list[dict], path: Path) -> None:
    """Skriv uppmätt klassvårighet, förväxlingar, modellval och begränsningar."""
    selected = select_model(records)
    lines = [
        "# Modellutvärdering – milstolpe 3",
        "",
        (
            "Alla tre sparade pipelines har återlästs och predikterat samma tidigare sparade "
            "10 000 valideringsbilder. Prediktionerna är identiska med milstolpe 2. Ingen modell "
            "har tränats om och det officiella testsetet har inte laddats eller utvärderats."
        ),
        "",
        (
            "Alla modeller tränades med samma 50 000 bilder och frö 42. Makro-F1 prioriteras, "
            "därefter accuracy, lägre valideringsprediktionstid och slutligen modellnamn "
            "för deterministisk lika-placering. Tiderna nedan är en separat CPU-omkörning av "
            "valideringen med fyra BLAS/OpenMP-trådar. Träningstid återanvänds från milstolpe 2."
        ),
        "",
        "| Modell | Accuracy | Makroprecision | Makrorecall | Makro-F1 | Träning (s) | Validering (s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in records:
        lines.append(
            f"| {r['model']} | {r['accuracy']:.5f} | {r['precision_macro']:.5f} | "
            f"{r['recall_macro']:.5f} | {r['f1_macro']:.5f} | "
            f"{r['training_seconds']:.3f} | {r['prediction_seconds']:.3f} |"
        )
    lines += [
        "",
        (
            f"**Vald standardmodell: {selected['model']}**, baserat på högst "
            "valideringsmakro-F1. Det är ett motiverat standardval för appen, men "
            "innebär ingen garanti för bäst resultat på egna bilder. SVM är flexibel "
            "men dyrare vid inferens; den linjära baslinjen är snabbare."
        ),
        "",
        "## Fel per verklig siffra",
        "",
        (
            "Varje cell visar antal fel / antal bilder samt recall. Svårighet bör "
            "jämföras med recall, inte enbart antal fel när klasserna är olika stora."
        ),
        "",
        "| Siffra | " + " | ".join(r["model"] for r in records) + " |",
        "| --- | " + " | ".join("---:" for _ in records) + " |",
    ]
    for digit in range(10):
        entries = [r["error_analysis"]["per_class"][digit] for r in records]
        lines.append(
            f"| {digit} | "
            + " | ".join(
                f"{c['errors']}/{c['samples']} (recall {c['recall']:.4f})"
                for c in entries
            )
            + " |"
        )
    hardest_sets = []
    for r in records:
        analysis = r["error_analysis"]
        hardest = sorted(
            analysis["per_class"], key=lambda c: (c["recall"], c["digit"])
        )[:3]
        hardest_sets.append({c["digit"] for c in hardest})
        lines += [
            "",
            f"### {r['model']}",
            "",
            f"Totalt {analysis['total_errors']} fel. Lägst recall: "
            + ", ".join(f"{c['digit']} ({c['recall']:.4f})" for c in hardest)
            + ".",
            "",
            "Vanligaste riktade förväxlingar: "
            + ", ".join(
                f"{p['true']}→{p['predicted']} ({p['count']})"
                for p in analysis["confused_pairs"][:5]
            )
            + ".",
            "",
            f"![Förväxlingsmatris](figures/{r['model']}_confusion_matrix.png)",
            "",
            f"![Felbilder](figures/{r['model']}_validation_errors.png)",
        ]
    shared = sorted(set.intersection(*hardest_sets))
    lines += [
        "",
        "## Tolkning och begränsningar",
        "",
        "Gemensamma siffror bland de tre svåraste enligt recall: "
        + (", ".join(map(str, shared)) if shared else "inga")
        + ".",
        "",
        (
            "De icke-linjära modellernas uppmätta förbättring över den linjära baslinjen "
            "är förenlig med att pixelmönstren kräver mer flexibla beslutsgränser. "
            "Det bevisar inte en enskild felorsak. Galleri: de första 16 felen i fast "
            "valideringsordning, inte ett representativt slumpurval. Den tidigare "
            "visuella granskningen finns i ../classical_error_analysis.md."
        ),
        "",
        (
            "Liknande öglor, lutning och strecktjocklek kan bidra till förväxlingar. "
            "Dessa är visuella hypoteser, inte uppmätta orsaker. Överanpassning kan "
            "inte fastställas utan exempelvis tränings-/valideringskurvor. Ingen "
            "författarbaserad uppdelning har verifierats. En valideringsuppdelning "
            "ger osäkerhet; upprepade val kan överanpassas till den."
        ),
        "",
        (
            "Appens bildanpassning ändrar inte modellens träningspipeline: den ger "
            "råa 28×28 uint8-pixlar till samma sparade pipeline. Egna fotografier kan "
            "ha skuggor, flera objekt eller annat skrivsätt och omfattas inte av "
            "MNIST-måtten. Sannolikhetsestimat är inte verifierat kalibrerade och "
            "SVM-beslutspoäng är inte sannolikheter."
        ),
        "",
        (
            "Milstolpe 4: lås modell och förbehandlingsbeslut, gör en separat slutlig "
            "testutvärdering och färdigställ rapporten. Testdata får inte styra "
            "modellval eller uppladdningsförbehandling."
        ),
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    import argparse

    from mnist_vg.data import DEFAULT_DATA_ROOT, PROJECT_ROOT

    parser = argparse.ArgumentParser(
        description="Recheck saved validation; never evaluate test data."
    )
    parser.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument(
        "--model-dir", type=Path, default=PROJECT_ROOT / "models/classical"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT / "results/milestone3"
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    arguments = parser.parse_args()
    compare_saved_models(
        arguments.results_dir,
        arguments.model_dir,
        arguments.output_dir,
        arguments.data_root,
    )
