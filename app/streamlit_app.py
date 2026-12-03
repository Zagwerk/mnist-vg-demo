"""Svensk MNIST-demo med betrodda sparade modeller, utan nedladdning eller träning."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st
from drawing_canvas import render_drawing_canvas
from environment_info import collect_environment_info
from model_playground import MODEL_LABELS, render_playground

from mnist_vg.evaluate import select_model
from mnist_vg.predict import (
    CNNPredictor,
    DigitPredictor,
    ModelLoadError,
    available_cnn,
    available_models,
)
from mnist_vg.preprocessing import (
    ImageInputError,
    load_uploaded_image,
    preprocess_uploaded_image,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models" / "classical"
RESULTS_DIR = PROJECT_ROOT / "results"
SPOTIFY_TRACK_URL = (
    "https://open.spotify.com/track/1aRdEu0iSbW5VylwsC1W66?si=f329027ea0b54f07"
)
SPOTIFY_EMBED_URL = "https://open.spotify.com/embed/track/1aRdEu0iSbW5VylwsC1W66"
MODEL_DESCRIPTIONS = {
    "logistic_regression": "Snabb linjär baslinje med regularisering.",
    "random_forest": "En ensemble av beslutsträd för icke-linjära pixelmönster.",
    "svm_rbf": "En icke-linjär kärnmodell med högst makro-F1 bland de klassiska modellerna.",
    "cnn": "Ett litet konvolutionsnät som använder bildens rumsliga struktur. Inferens körs på CPU.",
}


@st.cache_resource(max_entries=4)
def load_predictor(path: str, modification_time: int) -> DigitPredictor:
    """Cachelagra en betrodd inläst pipeline per modellfilsversion."""
    return DigitPredictor(path)


@st.cache_resource(max_entries=1)
def load_cnn_predictor(checkpoint: str, metadata: str, versions: tuple) -> CNNPredictor:
    """Cachelagra CPU-inferens oberoende av om en GPU är tillgänglig."""
    return CNNPredictor(checkpoint, metadata, device="cpu")


@st.cache_data
def read_cnn_catalog(versions: tuple, classical: list[dict]) -> dict | None:
    """Visa CNN först när metadata, ursprung och sparade vikter har kontrollerats."""
    return available_cnn(
        PROJECT_ROOT / "models/cnn/cnn_metadata.json",
        PROJECT_ROOT / "models/cnn/best_cnn.pt",
        classical,
    )


@st.cache_data
def read_catalog(
    path: str, modification_time: int, artifact_versions: tuple
) -> list[dict]:
    """Cachelagra serialiserbara valideringsposter; filversioner styr förnyad inläsning."""
    return available_models(Path(path), MODEL_DIR)


def render_classification(
    payload: bytes, predictor: DigitPredictor | CNNPredictor, *, drawn: bool = False
) -> None:
    """Visa kontrollerad indata, deterministisk anpassning, klasser och märkta poäng."""
    try:
        original = load_uploaded_image(payload)
        preserve = (
            False
            if drawn
            else st.checkbox(
                "Bilden är redan MNIST-formaterad (28×28, ljus siffra på svart)",
                help="Bevarar gråskalepixlarna utan beskärning, invertering eller centrering.",
            )
        )
        manual = (
            False
            if drawn
            else st.checkbox("Välj färginvertering manuellt", disabled=preserve)
        )
        invert = None
        if manual and not preserve:
            invert = st.checkbox("Invertera färger", value=True)
        pixels = preprocess_uploaded_image(
            original, invert=invert, preserve_mnist=preserve
        )
    except ImageInputError as error:
        st.warning(str(error))
        return
    left, right = st.columns(2)
    left.image(
        original,
        caption="Ritad siffra"
        if drawn
        else "Originalbild efter EXIF-orientering; transparens på vitt",
        width=280,
        alt="Siffran före förbehandling",
    )
    right.image(
        pixels,
        caption="Förbehandlad bild, 28×28",
        width=280,
        clamp=True,
        alt="Ljus siffra på svart 28×28-bakgrund",
    )
    if preserve:
        st.caption(
            "MNIST-läge: gråskalepixlarna bevaras. Modellen skalar en gång; "
            "klassiska modeller plattar ut och CNN behåller bildgeometrin."
        )
    else:
        st.caption(
            "Gråskala → polaritet → bakgrundsborttagning → beskärning → "
            "proportionell storlek inom 20×20 → svart 28×28-yta → tyngdpunktscentrering. "
            "Modellen skalar därefter en gång. Klassiska modeller plattar ut; CNN behåller bildgeometrin."
        )
    try:
        with st.spinner("Klassificerar bilden …"):
            label = int(predictor.predict(pixels)[0])
        st.success(f"Modellen tror att siffran är: {label}")
        if st.checkbox("Visa modellpoäng", value=True):
            scores = predictor.scores(pixels)
            if scores["kind"] == "probability_estimates":
                st.caption("Sannolikhetsestimat – kalibreringen är inte verifierad.")
                title = "Sannolikhetsestimat"
            elif scores["kind"] == "uncalibrated_decision_scores":
                st.caption(
                    "Okalibrerade beslutspoäng – inte sannolikheter eller säkerhetsprocent."
                )
                title = "Beslutspoäng (okalibrerade)"
            else:
                st.info("Modellen tillhandahåller inga klasspoäng.")
                return
            st.bar_chart(
                pd.DataFrame(
                    {
                        "Siffra": scores["classes"].astype(str),
                        title: scores["values"][0],
                    }
                ).set_index("Siffra")
            )
    except (ValueError, TypeError, RuntimeError) as error:
        st.error(f"Bilden kunde inte klassificeras: {error}")


def render_evaluation(record: dict, records: list[dict]) -> None:
    """Visa sparade valideringsresultat utan att återskapa analyserna."""
    st.caption(
        "Samtliga mått gäller MNIST-validering, inte egna uppladdade bilder. "
        "Prediktionstiden gäller hela valideringen med 10 000 bilder. "
        "CNN:s ursprungliga tid är på GPU; klassiska tider är på CPU och utgör "
        "ingen kontrollerad effektivitetsjämförelse. En gemensam CPU-mätning visas separat."
    )
    table = pd.DataFrame(
        [
            {
                "Modell": MODEL_LABELS[r["model"]],
                "Vald": r["model"] == record["model"],
                "Accuracy": r["accuracy"],
                "Makro-F1": r["f1_macro"],
                "Träning (s)": r["training_seconds"],
                "Prediktion (s)": r["prediction_seconds"],
                "Träningsenhet": r.get("training_hardware", r.get("gpu") or "CPU"),
                "Valideringsenhet": r.get(
                    "validation_hardware", r.get("device", "CPU")
                ),
                "CPU en bild, median (ms)": r.get("cpu_single_ms_median"),
            }
            for r in records
        ]
    )
    st.dataframe(table, hide_index=True)
    st.caption(
        "Primärt modellval: makro-F1; därefter accuracy och lägre prediktionstid."
    )
    if any("cpu_benchmark" in r for r in records):
        st.caption(
            "CPU-mätning: samma 1 000 valideringsbilder, batch 128, tre upprepningar; "
            "enbildstid från 20 varma anrop. Fyra trådar/arbetare. Förbehandling ingår, laddning/UI ingår inte."
        )
    figures = RESULTS_DIR / "figures"
    for suffix, caption in [
        (
            "confusion_matrix",
            "Förväxlingsmatris – verklig klass på y-axeln, prediktion på x-axeln",
        ),
        (
            "validation_errors",
            "Första 16 valideringsfelen i fast ordning; inte ett slumpurval",
        ),
    ]:
        path = figures / f"{record['model']}_{suffix}.png"
        if path.is_file():
            st.image(str(path), caption=caption)
        else:
            st.info(f"Den sparade figuren saknas: {path.name}")
    report = record.get("classification_report", {})
    rows = [
        {
            "Siffra": int(digit),
            "Precision": report[digit]["precision"],
            "Recall": report[digit]["recall"],
            "F1": report[digit]["f1-score"],
            "Antal": report[digit]["support"],
        }
        for digit in map(str, range(10))
        if digit in report
    ]
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True)
    pairs = record.get("top_confusions", [])
    st.write(
        "Vanliga förväxlingar (verklig → predikterad): "
        + ", ".join(f"{p['true']} → {p['predicted']} ({p['count']})" for p in pairs)
    )
    st.info(
        "MNIST är centrerat och standardiserat. Foton, skuggor, brus och andra "
        "skrivstilar kan ge sämre resultat. Använd en enda tydlig siffra med "
        "jämn bakgrund. Förbehandlingen garanterar inte att olämpliga bilder upptäcks. "
        "Testsetet är reserverat för slutlig utvärdering."
    )


def render_cnn_training(record: dict | None) -> None:
    """Visa sparad historik och konfiguration utan att starta träning."""
    if record is None:
        st.info("Ingen giltig fulltränad CNN finns tillgänglig ännu.")
        return
    st.write(
        f"Tränad på {record['gpu'] or record['device']}; "
        f"{record['trainable_parameters']:,} parametrar. "
        f"{record['epochs_completed']} epoker; vald epok {record['best_epoch']} "
        "enligt lägst valideringsförlust."
    )
    st.json(record["hyperparameters"])
    st.caption(
        "Träningsmått mäts med dropout och föränderliga vikter. Validering mäts med "
        "fasta vikter utan dropout; skillnaden ensam bevisar inte överanpassning."
    )
    for name in (
        "cnn_training_validation_loss",
        "cnn_training_validation_accuracy",
        "cnn_validation_macro_f1",
    ):
        path = RESULTS_DIR / "figures" / f"{name}.png"
        if path.is_file():
            st.image(str(path))
        else:
            st.info(f"Historikfiguren saknas: {path.name}")


@st.cache_data(ttl=60)
def read_environment_info() -> dict[str, str]:
    """Cachelagra hårdvarufrågor separat från appens modellresurser."""
    return collect_environment_info()


def render_about() -> None:
    """Visa serverns miljöinformation och den önskade Spotify-låten."""
    st.header("Om")
    st.subheader("Miljö")
    st.caption(
        "Uppgifterna gäller miljön där Streamlit körs. I WSL avser RAM den "
        "tillgängliga WSL-miljöns totalminne. Klassificeringen i appen körs på CPU."
    )
    details = pd.DataFrame(
        read_environment_info().items(), columns=["Uppgift", "Värde"]
    ).set_index("Uppgift")
    st.table(details, alt="Python, Streamlit, operativsystem, CPU, RAM och GPU")
    st.subheader("Spotify")
    st.iframe(
        SPOTIFY_EMBED_URL,
        height=152,
        width="stretch",
        alt="Spotifyspelare för den valda låten",
    )
    st.link_button("Öppna låten i Spotify", SPOTIFY_TRACK_URL)
    st.caption("Spotifyspelaren kräver internetanslutning.")


def main() -> None:
    """Starta en app som använder CPU samt lokala betrodda modellfiler och metadata."""
    st.set_page_config(
        page_title="MNIST – Handskrivna siffror", page_icon="✍️", layout="wide"
    )
    st.title("MNIST – Klassificering av handskrivna siffror")
    page = st.sidebar.radio(
        "Meny",
        ["Klassificering", "Modellkampen", "Robusthetslaboratoriet", "Om"],
        key="main_menu",
    )
    if page == "Om":
        render_about()
        return
    st.write(
        "Ladda upp en PNG- eller JPG-bild eller rita en handskriven siffra 0–9. "
        "Tre klassiska maskininlärningsmodeller och ett kompletterande CNN kan användas. "
        "Du kan jämföra deras svar och se vilken bild modellen faktiskt får."
    )
    try:
        comparison = RESULTS_DIR / "classical_model_comparison.json"
        versions = tuple(
            (p.name, p.stat().st_mtime_ns) for p in sorted(MODEL_DIR.glob("*.joblib"))
        )
        records = read_catalog(str(comparison), comparison.stat().st_mtime_ns, versions)
        classical_count = len(records)
        cnn_paths = [
            PROJECT_ROOT / "models/cnn" / name
            for name in ("best_cnn.pt", "cnn_metadata.json")
        ]
        cnn_versions = tuple(
            (str(p), p.stat().st_mtime_ns) for p in cnn_paths if p.is_file()
        )
        cnn_record = read_cnn_catalog(cnn_versions, records)
        if cnn_record is not None:
            records = [*records, cnn_record]
        # Nya jämförelsefiler kompletterar de klassiska modellernas metadata.
        all_comparison = RESULTS_DIR / "all_model_comparison.json"
        if all_comparison.is_file():
            try:
                import json

                measured = {
                    r["model"]: r for r in json.loads(all_comparison.read_text())
                }
                merged_records = []
                for record in records:
                    measurement = measured.get(record["model"], {})
                    if (
                        record["model"] == "cnn"
                        and measurement.get("checkpoint_sha256")
                        != record["checkpoint_sha256"]
                    ):
                        merged_records.append(record)
                        continue
                    updated_record = dict(record)
                    for key, value in measurement.items():
                        if (
                            key.startswith("cpu_")
                            or key == "selection_prediction_seconds"
                        ):
                            updated_record[key] = value
                    merged_records.append(updated_record)
                records = merged_records
            except (OSError, ValueError, KeyError, TypeError):
                st.warning(
                    "Den extra CPU-jämförelsen kunde inte läsas. Grundmodeller och valideringsmått används."
                )
        if not records:
            raise ValueError("Inga sparade modeller finns tillgängliga.")
        winner = select_model(records)
    except (OSError, ValueError, KeyError, TypeError) as error:
        st.error(
            f"Modeller eller valideringsresultat saknas eller är ogiltiga. {error}"
        )
        st.code(
            "PYTHONPATH=src .venv/bin/python -m mnist_vg.train_classical --models all --seed 42"
        )
        st.info(
            "Appen tränar eller hämtar inte data automatiskt. Se README för återställning."
        )
        return
    if classical_count < 3:
        st.warning(
            "Alla tre modellfiler finns inte tillgängliga. Endast befintliga modeller visas."
        )

    def get_predictor(model_name: str) -> DigitPredictor | CNNPredictor:
        """Använd samma cachelagrade modelladdare för klassificering och jämförelser."""
        if model_name == "cnn":
            return load_cnn_predictor(
                str(cnn_paths[0]), str(cnn_paths[1]), cnn_versions
            )
        path = MODEL_DIR / f"{model_name}.joblib"
        return load_predictor(str(path), path.stat().st_mtime_ns)

    if page in {"Modellkampen", "Robusthetslaboratoriet"}:
        render_playground(
            records,
            get_predictor,
            (versions, cnn_versions),
            laboratory=page == "Robusthetslaboratoriet",
        )
        return
    names = [r["model"] for r in records]
    name = st.selectbox(
        "Välj tränad modell",
        names,
        index=names.index(winner["model"]),
        format_func=MODEL_LABELS.get,
        key="model_choice",
    )
    record = next(r for r in records if r["model"] == name)
    st.write(MODEL_DESCRIPTIONS[name])
    left, right = st.columns(2)
    left.metric("MNIST-validering: accuracy", f"{record['accuracy']:.2%}")
    right.metric("MNIST-validering: makro-F1", f"{record['f1_macro']:.5f}")
    upload_tab, evaluation_tab, cnn_tab = st.tabs(
        ["Klassificera egen bild", "Jämförelse och felanalys", "CNN-träning"]
    )
    with upload_tab:
        input_method = st.segmented_control(
            "Välj hur du vill ange siffran",
            ["Ladda upp bild", "Rita en siffra"],
            default="Ladda upp bild",
            selection_mode="single",
            key="input_method",
        )
        drawn = input_method == "Rita en siffra"
        payload = None
        input_column, result_column = st.columns(
            [1, 2], gap="large", vertical_alignment="top"
        )
        with input_column:
            if drawn:
                st.caption(
                    "Rita och klicka på Klassificera. Rensa tömmer ytan och resultatet. "
                    "Byt modell för att jämföra samma ritade siffra."
                )
                try:
                    payload = render_drawing_canvas()
                except ImageInputError as error:
                    st.warning(str(error))
            else:
                st.caption(
                    "En siffra per bild, tydlig kontrast och jämn bakgrund. Högst 5 MiB."
                )
                uploaded = st.file_uploader(
                    "Välj en bild", type=["png", "jpg", "jpeg"], max_upload_size=5
                )
                if uploaded is not None:
                    payload = uploaded.getvalue()
        with result_column:
            try:
                predictor = get_predictor(name)
            except (ModelLoadError, OSError) as error:
                st.error(str(error))
                st.info(
                    "Välj en annan modell eller återställ den betrodda modellfilen."
                )
            else:
                if payload is not None:
                    render_classification(payload, predictor, drawn=drawn)
    with evaluation_tab:
        render_evaluation(record, records)
    with cnn_tab:
        render_cnn_training(cnn_record)


if __name__ == "__main__":
    main()
