# Klassiska modeller – valideringsresultat

Detta är validering, inte slutlig generaliseringsprestanda. Det officiella testsetet har inte predikterats eller utvärderats.

## Metod och modellval

Originalets 60 000 träningsbilder delas stratifierat i 50 000 för träning och 10 000 för validering. Testets 10 000 bilder hålls separat. Frö, index, datakontrollsummor och biblioteksversioner sparas med experimentet.

Logistisk regression är en tolkbar linjär baslinje. Random Forest kan fånga icke-linjära samband med en ensemble av träd. RBF-SVM modellerar icke-linjära beslutsgränser men kan kräva mer träningstid. Konfigurationerna är fasta första val, inte resultat av en stor hyperparametersökning.

Alla pipelines konverterar råa heltalspixlar till float32, dividerar med 255 och plattar ut bilden till 784 värden. Ingen inlärd skalare används. SVM använder gamma='scale', vars värde bestäms av träningsdata i fit. Endast träning anpassar modellerna.

Primärt jämförelsemått är makro-F1; accuracy är komplement. Precision och recall är makromedelvärden. Nollnämnare hanteras med zero_division=0.

| Modell | Träningsbilder | Accuracy | Makro-F1 | Träning (s) | Prediktion (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| svm_rbf | 50000 | 0.98300 | 0.98291 | 93.91 | 42.67 |
| random_forest | 50000 | 0.96610 | 0.96595 | 3.56 | 0.39 |
| logistic_regression | 50000 | 0.92130 | 0.92040 | 1.36 | 0.01 |

Bäst uppmätt makro-F1: **svm_rbf**. Den modellen bör övervägas för nästa milstolpe utifrån denna validering.

## Kostnader och begränsningar

Tiderna är en enda CPU-körning per modell. Träningstid omfattar hela pipeline-fit; prediktionstid omfattar förbehandling och batchad prediktion för valideringen, men inte laddning eller figurer. Processens högsta RSS är kumulativ och är inte modellens isolerade minnesbehov. Maskin- och trådinställningar finns i metadata.

En högre accuracy eller makro-F1 måste vägas mot den uppmätta träningstiden, inferenstiden och artefaktstorleken i jämförelsefilen. Trädensemble och RBF-SVM är mer komplexa än den linjära baslinjen.

Snabbast träning i körningen: logistic_regression (1.359 s). Snabbast valideringsprediktion: logistic_regression (0.007 s för 10 000 bilder). Modellen med högst makro-F1, svm_rbf, krävde 93.906 s träning och 42.671 s prediktion.

Alla redovisade modeller använde exakt samma 50000 träningsbilder och samma validering.

**svm_rbf**, vanligaste valideringsförväxlingar: 7→2 (10), 3→8 (10), 4→9 (7), 6→0 (6), 3→2 (6). Se även felgalleriet för konkreta bilder.

**random_forest**, vanligaste valideringsförväxlingar: 4→9 (16), 3→8 (16), 7→9 (15), 9→3 (13), 3→2 (12). Se även felgalleriet för konkreta bilder.

**logistic_regression**, vanligaste valideringsförväxlingar: 7→9 (38), 4→9 (37), 3→5 (35), 9→7 (30), 2→8 (29). Se även felgalleriet för konkreta bilder.

Felgallerierna visar de första felen i en fast ordning, inte ett representativt urval av alla misstag. Liknande former, lutning och strecktjocklek är möjliga förklaringar som måste granskas mot bilderna.

Överanpassning kan förekomma med djupa träd, stor C eller flexibel RBF-kärna; en linjär modell kan i stället underanpassa icke-linjära mönster. Ingen tränings-/valideringsskillnad eller inlärningskurva har mätts här, så detta är risker, inte en uppmätt diagnos. En enda uppdelning ger osäkerhet och garanterar inte separata skribenter. Upprepat modellval på samma validering kan också bli optimistiskt. Egna bilder kan avvika från standardiserat MNIST.

Nästa milstolpe: lås modell och konfiguration, planera en enda slutlig utvärdering på den officiella testpartitionen och utveckla robust bildförbehandling för framtida inferens. CNN och Streamlit ingår inte här.
