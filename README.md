# MNIST VG – handskrivna siffror

Ett utbildningsprojekt i artificiell intelligens med målet **VG (Väl Godkänd)**.
Projektet innehåller tre klassiska modeller, en kompletterande CNN och en svensk
Streamlit-app som använder sparade modeller för egna sifferbilder.

## Status

Milstolparna 1–5 har tekniskt underlag: dataladdning, EDA, träning, validering,
fryst slutlig testutvärdering, bildanpassning, app och tester. Inga modeller eller
hyperparametrar ändrades efter att testutvärderingen började. Föredragen modell
är **CNN, vald på valideringsmakro-F1 före testet**. CNN ersätter inget av de tre
obligatoriska klassiska experimenten.

## Snabbstart i den befintliga miljön

Från projektroten i WSL, med befintlig `.venv`:

```bash
source .venv/bin/activate
PYTHONPATH=src streamlit run app/streamlit_app.py
```

Alternativt utan aktivering:

```bash
PYTHONPATH=src .venv/bin/python -m streamlit run app/streamlit_app.py
```

Öppna adressen som visas, normalt `http://localhost:8501`. Appen behöver ingen GPU,
hämtar inte MNIST och tränar aldrig vid start. Modellerna cachelagras. De fyra
tränade huvudmodellerna och deras metadata ingår i repot. Med projektets
Python-beroenden installerade kan en ny klon därför klassificera bilder utan
omträning eller nedladdning av MNIST.
Återskapa inte den befintliga miljön och installera inte om fungerande CUDA/PyTorch.

## Klona och köra utan omträning

Med projektets beroenden installerade och Python-miljön aktiverad:

```bash
git clone https://github.com/Zagwerk/mnist-vg-demo.git
cd mnist-vg-demo
PYTHONPATH=src python -m streamlit run app/streamlit_app.py
```

Kloning installerar inte Python-paketen. Använd en miljö med versionerna i
`requirements.txt`; `requirements-project.txt` anger projektets direkta
beroenden. Den befintliga WSL-miljön ska återanvändas utan ominstallation.
Appen använder CPU för samtliga modeller och kräver ingen NVIDIA-GPU.

Följande färdigtränade modeller ingår som vanliga Git-filer:

| Modell | Fil | Storlek, cirka |
| --- | --- | ---: |
| Logistisk regression | `models/classical/logistic_regression.joblib` | 0,03 MB |
| Random Forest | `models/classical/random_forest.joblib` | 31,56 MB |
| SVM (RBF) | `models/classical/svm_rbf.joblib` | 4,78 MB |
| CNN | `models/cnn/best_cnn.pt` | 1,69 MB |

Varje klassisk modell har en tillhörande `<modellnamn>.metadata.json`.
CNN har `models/cnn/cnn_metadata.json`, som behövs för att återskapa arkitekturen
och kontrollera vikterna. Klassiska modellfiler innehåller den kompletta
tränade förbehandlings- och klassificeringspipelinen. Använd projektets betrodda
modellfiler tillsammans med motsvarande kod och biblioteksversioner.

Endast dessa åtta huvudfiler är undantagna från modellkatalogens Git-ignorering.
Dataset, `.venv`, smoke-körningar och nya experiment under `models/` är fortsatt
ignorerade. Spara omträningar i separata körningskataloger enligt guiden längst
ned, så att de levererade huvudmodellerna och deras metadata bevaras.

## MNIST och datauppdelning

Original-MNIST laddas via `torchvision.datasets.MNIST`. Första datakörningen hämtar
filer till `data/raw/MNIST/raw/`; nästa återanvänder cachen. Form, uint8-pixlar,
klassintervall och arkivens officiella MD5-värden kontrolleras. Extraherade bytes
jämförs med arkiven när dessa finns. Fel får förklarande meddelanden.

| Del | Bilder | Användning |
| --- | ---: | --- |
| Träning | 50 000 | Modellanpassning |
| Validering | 10 000 | Modell-/checkpointval |
| Officiellt test | 10 000 | Slutlig utvärdering efter låsning |

Träning/validering kommer från de officiella 60 000 träningsbilderna genom
stratifiering med frö 42. Sparade index återanvänds och kontrolleras för disjunkthet
samt full täckning. De tre klassiska modellerna och CNN har exakt samma exempel.
Testet behåller sin ursprungliga ordning och blandas aldrig med träningen.
Tidigare laddningar av testet avsåg integritetskontroller, inte modellval eller
prestandamätning enligt granskad projekthistorik.

## Modeller och förbehandling

Alla modeller tar råa heltalsbilder 28×28 i intervallet 0–255. Normalisering görs
**en gång** till float32/0–1. Klassiska pipelines plattar ut till 784 egenskaper;
CNN behåller bilden som `[N,1,28,28]`. Ingen inlärd skalare anpassas på validering/test.

| Modell | Huvudkonfiguration | Motivering |
| --- | --- | --- |
| Logistisk regression | C=1, lbfgs, max_iter=1000, tol=0.001 | Snabb linjär baslinje |
| Random Forest | 160 träd, max_depth=24, min_samples_leaf=1, sqrt-egenskapsurval | Icke-linjära pixelmönster och ensemble |
| RBF-SVM | C=5, gamma=scale, tol=0.001, cache=1024 MiB | Flexibla beslutsgränser med tydlig inferenskostnad |
| CNN | Conv 1→32→64, 3×3; ReLU/pooling; Linear 3136→128→10; dropout 0.3 | Lokal bildgeometri och delade vikter |

CNN har 421 642 parametrar och tränades med Adam, lr=0.001, batch 128 och frö 42
på RTX 4090. CrossEntropyLoss använder råa logits. Tolv epoker genomfördes;
patience 3 återställde epok 9 med lägst valideringsförlust. Sista epokens högre
makro-F1 ändrade inte den på förhand valda checkpointregeln.

## Utvärdering och faktiska resultat

Accuracy mäter andelen rätt. Makroprecision, makrorecall och makro-F1 ger varje
klass lika vikt; viktad F1 tar hänsyn till klassernas antal. Per-klass mått och
förväxlingsmatriser använder alla tio klasser och `zero_division=0`.

| Modell | Val accuracy | Val makro-F1 | Test accuracy | Test makro-F1 | Träning (s) | Testinferens CPU (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistisk regression | 92.13 % | 0.92040 | 92.08 % | 0.91972 | 1.359 | 0.015 |
| Random Forest | 96.61 % | 0.96595 | 96.96 % | 0.96941 | 3.565 | 2.619 |
| SVM (RBF) | 98.30 % | 0.98291 | 98.29 % | 0.98286 | 93.906 | 42.848 |
| CNN | 98.97 % | 0.98964 | 99.10 % | 0.99093 | 12.696 | 0.715 |

Alla testinferenser gäller 10 000 bilder på CPU, batch 128 och fyra trådar/arbetare,
inklusive förbehandling men utan laddning eller figurer. Tiderna är enstaka mätningar.
Klassiska träningstider gäller CPU-fit; CNN:s GPU-tid inkluderar validering och
checkpoints. Dessa träningstider är inte en kontrollerad effektivitetsjämförelse.

CNN hade högst valideringsmakro-F1 och gav 90 testfel mot SVM:s 171. Testet stödjer
det tidigare valet, men används inte för att välja om eller trimma modellerna.
Skillnaden är ett uppmätt resultat, inte ett statistiskt säkerställt övertag på alla
typer av handskrift.

## Förväxlingsmatriser och felanalys

I matriserna är y-axeln verklig siffra och x-axeln modellens svar. Testfigurerna
heter `results/figures/final_*`; äldre figurer avser validering. CNN:s vanligaste
riktade testfel är 2→7 (8 fall), 9→4 (6) och 9→8 (5). SVM och CNN gav olika svar
på 161 testbilder; CNN var rätt där SVM var fel i 115 fall, och motsatsen i 34 fall.
Det visar även att den valda modellen inte alltid har rätt när modellerna är oense.

## Streamlit och egna bilder

Appen visar tillgängliga modeller, valideringsmått, originalbild, bearbetad 28×28-bild,
prediktion, förväxlingsmatriser och CNN-kurvor. Appens standardval fortsätter att
baseras på validering.

Sidomenyn **Om** visar Python-/Streamlit-version, plattform, CPU, totalt RAM,
CUDA-tillgänglighet, GPU-modell och totalt VRAM för miljön där appen körs.
GPU-uppgifter hanteras även när CUDA saknas; modellernas inferens körs fortsatt
på CPU. Sidan innehåller också en Spotifyspelare och en direktlänk till låten.
Spotifyspelaren kräver internetanslutning.

Under **Klassificera egen bild** kan du välja **Ladda upp bild** eller
**Rita en siffra**. Ritytan har svart penna på vit bakgrund. Klicka på
**Klassificera** för att visa prediktionen och den förbehandlade 28×28-bilden.
Byt modell för att jämföra samma ritning mellan alla fyra modeller.
**Rensa** tömmer ritytan och resultatet; nya pennstreck kräver ett nytt klick
på **Klassificera**. Ritningen bevaras vid modellbyte. Även ritade bilder går
genom den befintliga bildförbehandlingen och sparas inte på disk.
Ritkomponenten använder det installerade Streamlits v2-API utan extra beroenden.
Till höger om **Klassificera** finns **Kopiera** och **Klistra in**. Kopiera
lägger ritytans bild som PNG i systemets urklipp. Byt exempelvis från
Modellkampen till Klassificering → Rita en siffra och klicka Klistra in.
Inklistring ersätter ritytan, bevarar proportionerna och tar bort det gamla
klassificeringsresultatet; klicka Klassificera för ett nytt svar. Knapparna finns
även i robusthetslaboratoriets rityta. Urklippsåtkomst sker bara vid knapptryck
och kan kräva tillåtelse i webbläsaren. Använd localhost eller HTTPS; om stöd
eller tillåtelse saknas visas ett meddelande. Endast PNG/JPEG-bilder accepteras.

### Modellkampen och robusthetslaboratoriet

Välj **Modellkampen** i sidomenyn för att jämföra alla fyra sparade modeller på
samma egna bild. Ladda upp PNG/JPG eller rita en siffra. Klicka **Klassificera**
på ritytan eller under den uppladdade bilden för att jämföra modellerna direkt.
Varje nytt klick på ritytans Klassificera gör en ny jämförelse även om bilden är
oförändrad. Ritning, inklistring eller Rensa tar bort tidigare svar och kräver
ett nytt klick på Klassificera. Fyra kort
visar prediktion och uppmätt svarstid. Ange valfritt vilken siffra du avsåg för
att markera rätt/fel enligt ditt facit. Modellernas enighet innebär inte att
svaret säkert är rätt. Saknade eller skadade modeller redovisas; övriga kan köras.

Välj **Robusthetslaboratoriet** för att prova rotation, brus, tjockare/tunnare
streck och förskjutning. Förändringarna görs i ordningen rotation → tjocklek →
förskjutning → brus. Välj ett av två steg:

- **Före förbehandling:** ändra originalbilden och kör den befintliga
  förbehandlingen. Beskärning och centrering kan kompensera för en förskjutning.
- **Efter förbehandling:** ändra direkt i den förberedda 28×28-bilden utan ny
  centrering. Modellens interna skalning till 0–1 sker fortfarande exakt en gång.

Förskjutning anges i procent av bildens bredd/höjd, tjocklek som filterradie i
pixlar i valt steg och brus som standardavvikelse i pixelvärden 0–255. Samma
slumpfrö ger samma brus. Rotation och förskjutning behåller bildytan och kan
klippa bort streck; stora förändringar kan även ändra bildens betydelse.
För redan MNIST-formaterade uppladdningar kan geometrisk anpassning stängas av,
och automatisk polaritet kan ersättas med manuell färginvertering.

**Kör experimentet** jämför ursprunglig och förändrad bild med alla tillgängliga
modeller. Förhandsvisningen visar exakt vilka 28×28-pixlar de får. **Återställ
reglagen** nollställer förändringarna och återställer brusfröet till 42.
Ändrade bilder eller inställningar döljer gamla resultat och kräver ett nytt
klick; byte av facit återanvänder redan beräknade svar.

Tiderna avser enstaka `predict`-anrop på CPU med modellens interna skalning men
utan modellinläsning eller bildanpassning. De är inga upprepade benchmarkmätningar.
Modellerna återanvänds från appens cache och omtränas aldrig. Egna bilder och
laboratorieresultat sparas inte på disk. Dessa demonstrationer ändrar inga
modellval, modeller, valideringsresultat eller frysta sluttestresultat.

PNG/JPG/JPEG verifieras i minnet med högst 5 MiB, 4096 pixlar per sida och
8 miljoner pixlar totalt. EXIF korrigeras, transparens läggs på vitt och bilden blir
gråskala. Automatisk eller manuell polaritet följs av bakgrundsanpassning,
beskärning, proportionell storlek inom 20×20 och tyngdpunktscentrering på svart 28×28.
En redan färdig MNIST-bild kan bevaras utan geometrisk omvandling.

## Miljö och struktur

Python 3.12.3, WSL2 Ubuntu på Windows 11 Pro, Scikit-learn 1.9.1,
PyTorch 2.11.0+cu128, CUDA-runtime 12.8 och Streamlit 1.67.0 användes.
VS Code med WSL och Git ingår i arbetsmiljön. RTX 4090 användes enbart för
CNN-träningen; appen och slutlig testinferens använder CPU.

```text
src/mnist_vg/       data, preprocessing, classical/CNN training, evaluation, prediction
app/                Streamlit-gränssnitt
notebooks/          EDA, modellgenomgångar, slutanalys och valbar tidtagning
models/             fyra versionerade huvudmodeller och metadata; övriga experiment ignoreras
data/               rådata och återstartscache, Git-ignorerade
results/            validering, träningshistorik, testprediktioner och figurer
tests/              Streamlit-integrationstester och tester för appens miljöinformation
docs/               syntetiska demonstrationsbilder
```

## Körning, tester och reproduktion

`requirements.txt` är den bevarade miljösnapshoten; `requirements-project.txt`
väljer direkta projekt-/utvecklingsberoenden med samma versionsbegränsningar.

```bash
PYTHONPATH=src .venv/bin/python -m pytest -q
.venv/bin/python -m ruff check src tests app
.venv/bin/python -m pip check
```

EDA körs i `notebooks/01_mnist_exploration.ipynb` med `.venv` som kärna. Nio
kodceller har återkörts från början till slut utan modellträning.

När originalets frysta konfiguration har återställts kan
`notebooks/05_retraining_benchmark.ipynb` träna om alla fyra modeller och
mäta hela arbetsflödet inklusive testinferens. Välj `.venv` som kärna, sätt
`RUN_EXPERIMENT=True`, välj ett nytt `EXPERIMENT_NAME` och kör uppifrån och ned.
De klassiska modellerna använder CPU; CNN kräver RTX 4090/CUDA för både träning
och testinferens. Fulla 50 000/10 000/10 000 bilder och etablerade inställningar
används. Allt sparas separat under
`models/notebook_runs/full_benchmark/<EXPERIMENT_NAME>/`, som redan är Git-ignorerat.
En befintlig körning får inte skrivas över. Med `RUN_EXPERIMENT=False` visas
eventuella sparade mätningar utan ny träning eller testinferens.
Detta är en upprepad tidsmätning på ett redan känt testset och ersätter inte
originalets frysta slututvärdering eller dess modellval.

Den nuvarande pytest-sviten är begränsad till Streamlit-applikationen:
`tests/test_streamlit_app.py` och `tests/test_environment_info.py`. Den täcker
bland annat modellval, uppladdning, ritade bilder, Modellkampen,
robusthetslaboratoriet och Om-sidans miljöinformation.

## Träna om alla fyra modeller och spara dem

Kör följande steg i **samma WSL-terminal**, i ordningen nedan. Modellerna sparas
automatiskt under träningen. De tre klassiska modellerna tränas på CPU och CNN
på RTX 4090 via CUDA. Körningen använder 50 000 träningsbilder och 10 000
valideringsbilder med seed 42.

### 1. Välj en ny katalog för körningen

```bash
cd /home/dh/dev/mnist-vg
MNIST_RUN_DIR="models/notebook_runs/retraining/run_001"
```

Kommandona nedan använder projektets befintliga `.venv` direkt, så du behöver
inte aktivera den separat. Välj ett nytt namn, exempelvis `run_002`, nästa gång
du vill träna om modellerna. Katalogen ligger under `models/` och är Git-ignorerad.

### 2. Träna och spara de tre klassiska modellerna

```bash
PYTHONPATH=src .venv/bin/python -m mnist_vg.train_classical \
  --models all \
  --seed 42 \
  --output-dir "$MNIST_RUN_DIR/models/classical" \
  --results-dir "$MNIST_RUN_DIR/results"
```

Detta tränar Logistic Regression, Random Forest och SVM med RBF-kärna.
Varje färdig modell valideras och sparas som en komplett `.joblib`-pipeline,
inklusive förbehandlingen. Även modellinställningar, tidsmätningar,
valideringsresultat och uppdelningsindex sparas.

**Vänta tills kommandot har slutförts utan fel innan du fortsätter till CNN.**
CNN-kommandot återanvänder uppdelningen som skapades i detta steg.

### 3. Träna och spara CNN med CUDA

```bash
PYTHONPATH=src .venv/bin/python -m mnist_vg.train_cnn \
  --device cuda \
  --seed 42 \
  --epochs 12 \
  --batch-size 128 \
  --split-dir "$MNIST_RUN_DIR/results" \
  --output-dir "$MNIST_RUN_DIR/models/cnn" \
  --results-dir "$MNIST_RUN_DIR/results"
```

CNN tränas i högst 12 epoker med Adam, inlärningshastighet 0,001 och dropout 0,3.
Early stopping avbryter när valideringsförlusten inte har förbättrats på tre
epoker. Vikterna från epoken med lägst valideringsförlust sparas i `best_cnn.pt`.
`--device cuda` kräver en tillgänglig CUDA-enhet; kommandot ger ett fel om CUDA
inte kan användas.

### 4. Här finns de sparade modellerna och resultaten

Efter en lyckad körning finns följande under den valda körningskatalogen:

```text
models/notebook_runs/retraining/run_001/
├── models/
│   ├── classical/
│   │   ├── logistic_regression.joblib
│   │   ├── random_forest.joblib
│   │   ├── svm_rbf.joblib
│   │   └── <modellnamn>.metadata.json    # en metadatafil per modell
│   └── cnn/
│       ├── best_cnn.pt
│       └── cnn_metadata.json
└── results/
    ├── classical_experiment_metadata.json
    ├── classical_split_indices.npz
    ├── classical_model_comparison.csv
    ├── classical_model_comparison.json
    ├── classical_model_summary.md
    ├── cnn_training_history.csv
    ├── cnn_validation.json
    ├── ...                             # valideringsprediktioner och övriga metadata
    └── figures/                        # förväxlingsmatriser och träningskurvor
```

Ingen separat sparfunktion behöver köras. Befintliga modellfiler skyddas mot
överskrivning av dessa kommandon. Streamlit fortsätter använda huvudmodellerna
i `models/classical/` och `models/cnn/`; en separat omträning byter inte appens
modeller automatiskt.

Kommandona ovan tränar och validerar modellerna utan att köra sluttestinferens.
Originalmodellerna och de sparade sluttestresultaten bevaras.

Du kan köra dessa träningskommandon direkt. Alla filer som CNN-träningen behöver
skapas av den klassiska träningen i föregående steg.
