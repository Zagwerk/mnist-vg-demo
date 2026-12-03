"""Interaktiva jämförelser av egna bilder, åtskilda från sparade experiment."""

import hashlib
from collections.abc import Callable
from time import perf_counter

import numpy as np
import pandas as pd
import streamlit as st
from drawing_canvas import render_drawing_canvas

from mnist_vg.predict import CNNPredictor, DigitPredictor, ModelLoadError
from mnist_vg.preprocessing import (
    ImageInputError,
    load_uploaded_image,
    preprocess_uploaded_image,
)
from mnist_vg.robustness import Perturbation, prepare_experiment

MODEL_LABELS = {
    "logistic_regression": "Logistisk regression",
    "random_forest": "Random Forest",
    "svm_rbf": "SVM (RBF)",
    "cnn": "CNN (PyTorch)",
}


def perturbation_controls() -> tuple[Perturbation, bool]:
    """Gör experimentens reglage tydliga och reproducerbara, inklusive brusets slumpfrö."""
    stage = st.segmented_control(
        "När ska bilden förändras?",
        ["Efter förbehandling (28×28)", "Före förbehandling (originalbild)"],
        default="Efter förbehandling (28×28)",
        key="lab_stage",
    )
    before = stage == "Före förbehandling (originalbild)"
    st.caption(
        "Före: den förändrade bilden beskärs och centreras av den vanliga förbehandlingen. "
        "Efter: förändringen görs direkt på 28×28-bilden utan ny centrering. "
        "Rotation och förskjutning kan klippa bort delar av siffran."
    )
    left, right = st.columns(2)
    with left:
        angle = st.slider("Rotation (grader)", -45, 45, 0, key="lab_angle")
        noise = st.slider(
            "Brus (standardavvikelse, pixelvärden 0–255)", 0, 80, 0, key="lab_noise"
        )
        stroke = st.slider(
            "Pennans tjocklek (filterradie i pixlar)",
            -2,
            2,
            0,
            key="lab_stroke",
            help="Positivt gör strecken tjockare, negativt tunnare. Pixlar avser bilden i valt steg.",
        )
    with right:
        dx = st.slider(
            "Horisontell förskjutning (% av bredd)", -40, 40, 0, key="lab_shift_x"
        )
        dy = st.slider(
            "Vertikal förskjutning (% av höjd)", -40, 40, 0, key="lab_shift_y"
        )
        seed = st.number_input(
            "Slumpfrö för brus",
            min_value=0,
            max_value=2**32 - 1,
            value=42,
            step=1,
            key="lab_seed",
        )
    st.button("Återställ reglagen", key="lab_reset", on_click=reset_perturbations)
    return Perturbation(angle, noise, stroke, dx, dy, seed), before


def reset_perturbations() -> None:
    """Återställ reglagen innan Streamlit återskapar deras komponenter."""
    for key in ("angle", "noise", "stroke", "shift_x", "shift_y"):
        st.session_state[f"lab_{key}"] = 0
    st.session_state["lab_seed"] = 42


def render_results(
    results: list[dict], *, laboratory: bool, intended: int | None
) -> None:
    """Jämför klasser och anropstider utan att tolka modellpoäng som säkerhet."""
    successful = [row for row in results if "error" not in row]
    labels = [row["changed" if laboratory else "original"] for row in successful]
    if len(successful) < len(MODEL_LABELS):
        st.warning(
            "Jämförelsen är ofullständig. Se vilka modeller som saknas eller inte kunde köras."
        )
    if labels:
        if len(labels) < 2:
            st.info("Minst två fungerande modeller krävs för att jämföra deras svar.")
        elif len(set(labels)) == 1:
            st.success(f"Alla {len(labels)} jämförda modeller är överens: {labels[0]}.")
        else:
            st.info(
                "Modellerna ger olika svar. Att de är överens är inte ett bevis på att svaret är rätt."
            )
    for column, row in zip(st.columns(len(results)), results):
        with column.container(border=True):
            st.markdown(f"**{MODEL_LABELS[row['model']]}**")
            if "error" in row:
                st.error(row["error"])
                continue
            label = row["changed" if laboratory else "original"]
            st.metric("Förändrad siffra" if laboratory else "Predikterad siffra", label)
            if laboratory:
                st.write(f"Ursprunglig prediktion: **{row['original']}**")
                st.write(
                    "Ändrat svar" if label != row["original"] else "Oförändrat svar"
                )
            elapsed = row["changed_seconds" if laboratory else "original_seconds"]
            st.caption(f"Svarstid: {elapsed * 1000:.2f} ms")
            if intended is not None:
                (st.success if label == intended else st.warning)(
                    "Rätt enligt ditt facit"
                    if label == intended
                    else f"Ditt facit: {intended}"
                )
    table = []
    for row in successful:
        item = {
            "Modell": MODEL_LABELS[row["model"]],
            "Ursprunglig prediktion": row["original"],
            "Svarstid ursprunglig (ms)": 1000 * row["original_seconds"],
        }
        if laboratory:
            item.update(
                {
                    "Förändrad prediktion": row["changed"],
                    "Ändrat svar": row["changed"] != row["original"],
                    "Svarstid förändrad (ms)": 1000 * row["changed_seconds"],
                }
            )
        if intended is not None:
            item["Rätt enligt ditt facit"] = (
                row["changed" if laboratory else "original"] == intended
            )
        table.append(item)
    if table:
        st.dataframe(
            pd.DataFrame(table),
            hide_index=True,
            alt="Modellernas svar och uppmätta tider för samma egna bild",
        )
    st.caption(
        "Svarstiderna gäller enskilda predict-anrop på CPU, inklusive modellens interna "
        "skalning. Inläsning av modellen och bildanpassning ingår inte. Ingen uppvärmning "
        "eller upprepad benchmark görs; tiderna varierar och avgör inte vilken modell som är bäst. "
        "Svaren sparas i sessionen tills bilden eller experimentinställningarna ändras."
    )


def render_playground(
    records: list[dict],
    get_predictor: Callable[[str], DigitPredictor | CNNPredictor],
    artifact_versions: tuple,
    *,
    laboratory: bool,
) -> None:
    """Återanvänd avkodning, förbehandling, cachelagrade modeller och rityta."""
    prefix = "lab" if laboratory else "battle"
    result_key = f"{prefix}_results"
    st.header("Robusthetslaboratoriet" if laboratory else "Modellkampen")
    st.write(
        "Förändra din egen bild och jämför hur modellerna reagerar."
        if laboratory
        else "En bild, fyra tränade modeller. Är de överens om din siffra?"
    )
    st.caption(
        "Detta är en demonstration med egna bilder, inte en ny mätning av testaccuracy. "
        "Ingen omträning görs och sluttestresultat, modellval och sparade experiment ändras inte."
    )
    available = {row["model"] for row in records}
    missing = [label for name, label in MODEL_LABELS.items() if name not in available]
    if missing:
        st.warning("Modellfiler saknas: " + ", ".join(missing))
    method = st.segmented_control(
        "Välj hur du vill ange siffran",
        ["Ladda upp bild", "Rita en siffra"],
        default="Ladda upp bild",
        key=f"{prefix}_input_method",
    )
    left, right = st.columns([1, 2], gap="large", vertical_alignment="top")
    payload = None
    with left:
        try:
            if method == "Rita en siffra":
                st.caption(
                    "Rita och klicka Klassificera på ritytan. Starta sedan jämförelsen nedan."
                    if laboratory
                    else "Rita och klicka Klassificera för att jämföra alla tillgängliga modeller direkt."
                )
                payload = render_drawing_canvas(key=f"{prefix}_drawing")
            else:
                uploaded = st.file_uploader(
                    "Välj en bild",
                    type=["png", "jpg", "jpeg"],
                    max_upload_size=5,
                    key=f"{prefix}_upload",
                )
                if uploaded is not None:
                    payload = uploaded.getvalue()
        except ImageInputError as error:
            st.warning(str(error))
    if payload is None:
        st.session_state.pop(result_key, None)
        st.info("Ladda upp eller rita en siffra för att börja.")
        return
    with right:
        preserve = False
        invert = None
        if method != "Rita en siffra":
            preserve = st.checkbox(
                "Bilden är redan MNIST-formaterad (28×28, ljus siffra på svart)",
                key=f"{prefix}_preserve",
            )
            polarity = st.selectbox(
                "Färginvertering",
                ["Automatisk", "Invertera", "Invertera inte"],
                disabled=preserve,
                key=f"{prefix}_polarity",
            )
            if not preserve:
                invert = {
                    "Automatisk": None,
                    "Invertera": True,
                    "Invertera inte": False,
                }[polarity]
        try:
            original = load_uploaded_image(payload)
            baseline = preprocess_uploaded_image(
                original, invert=invert, preserve_mnist=preserve
            )
        except ImageInputError as error:
            st.session_state.pop(result_key, None)
            st.warning(str(error))
            return
        first, second = st.columns(2)
        first.image(
            original,
            caption="Din bild",
            width=240,
            alt="Den egna siffran före bildanpassning",
        )
        second.image(
            baseline,
            caption="Förbehandlad bild, 28×28",
            width=240,
            alt="Gemensam ursprunglig bild för alla modeller",
        )
    altered = None
    settings = None
    before = False
    if laboratory:
        settings, before = perturbation_controls()
        try:
            baseline, preview, altered = prepare_experiment(
                original,
                settings,
                before_preprocessing=before,
                invert=invert,
                preserve_mnist=preserve,
            )
        except ImageInputError as error:
            st.session_state.pop(result_key, None)
            st.warning(f"Förändringen gav ingen användbar siffra: {error}")
            return
        one, two, three = st.columns(3)
        one.image(
            baseline,
            caption="Ursprunglig modellbild",
            width=200,
            alt="Oförändrad 28×28-bild",
        )
        two.image(
            preview,
            caption="Förändrad bild i valt steg",
            width=200,
            alt="Bild efter rotation, tjocklek, förskjutning och brus",
        )
        three.image(
            altered,
            caption="Förändrad modellbild, 28×28",
            width=200,
            alt="Exakt förändrad indata som alla modeller får",
        )
        if not np.any(altered > 25):
            st.warning(
                "Förändringen har nästan suddat ut siffran. Modellerna kan ändå ge ett siffersvar."
            )
        st.caption(
            "Samma frö ger samma brus. Positiv rotation är moturs; positiv förskjutning är åt höger/nedåt. "
            "Stora förändringar kan ändra vilken siffra bilden föreställer. Ingen extra skalning görs här."
        )
    intended_text = st.selectbox(
        "Vilken siffra avsåg du? (valfritt facit)",
        ["Ej angivet", *map(str, range(10))],
        key=f"{prefix}_intended",
    )
    intended = None if intended_text == "Ej angivet" else int(intended_text)
    # Behåll bara den aktuella bildens resultat. Ändrat facit utlöser ingen inferens.
    fingerprint = hashlib.sha256(
        payload
        + baseline.tobytes()
        + (altered.tobytes() if altered is not None else b"")
        + repr(
            (settings, before, preserve, invert, artifact_versions, sorted(available))
        ).encode()
    ).hexdigest()
    saved = st.session_state.get(result_key)
    if saved is not None and saved["fingerprint"] != fingerprint:
        st.session_state.pop(result_key, None)
        saved = None
    submission = None
    if not laboratory and method == "Rita en siffra":
        submission = (
            st.session_state.get(f"{prefix}_drawing", {})
            .get("value", {})
            .get("submission")
        )
        run = saved is None or saved.get("submission") != submission
    else:
        run = st.button(
            "Kör experimentet" if laboratory else "Klassificera",
            type="primary",
            key=f"{prefix}_run",
        )
    if run:
        rows = []
        with st.spinner("Jämför sparade modeller på CPU …"):
            for name in MODEL_LABELS:
                if name not in available:
                    continue
                row = {"model": name}
                try:
                    predictor = get_predictor(name)
                    start = perf_counter()
                    row["original"] = int(predictor.predict(baseline)[0])
                    row["original_seconds"] = perf_counter() - start
                    if altered is not None:
                        start = perf_counter()
                        row["changed"] = int(predictor.predict(altered)[0])
                        row["changed_seconds"] = perf_counter() - start
                except (
                    ModelLoadError,
                    OSError,
                    ValueError,
                    TypeError,
                    RuntimeError,
                ) as error:
                    row["error"] = f"Modellen kunde inte köras: {error}"
                rows.append(row)
        saved = {"fingerprint": fingerprint, "rows": rows, "submission": submission}
        st.session_state[result_key] = saved
    if saved:
        render_results(saved["rows"], laboratory=laboratory, intended=intended)
    else:
        st.info(
            "Starta jämförelsen för att få aktuella svar från modellerna."
            if laboratory
            else "Klicka Klassificera för att jämföra alla tillgängliga modeller."
        )
