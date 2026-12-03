# Modellutvärdering – milstolpe 3

Alla tre sparade pipelines har återlästs och predikterat samma tidigare sparade 10 000 valideringsbilder. Prediktionerna är identiska med milstolpe 2. Ingen modell har tränats om och det officiella testsetet har inte laddats eller utvärderats.

Alla modeller tränades med samma 50 000 bilder och frö 42. Makro-F1 prioriteras, därefter accuracy, lägre valideringsprediktionstid och slutligen modellnamn för deterministisk lika-placering. Tiderna nedan är en separat CPU-omkörning av valideringen med fyra BLAS/OpenMP-trådar. Träningstid återanvänds från milstolpe 2.

| Modell | Accuracy | Makroprecision | Makrorecall | Makro-F1 | Träning (s) | Validering (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| logistic_regression | 0.92130 | 0.92056 | 0.92042 | 0.92040 | 1.359 | 0.013 |
| random_forest | 0.96610 | 0.96596 | 0.96600 | 0.96595 | 3.565 | 0.362 |
| svm_rbf | 0.98300 | 0.98294 | 0.98292 | 0.98291 | 93.906 | 42.937 |

**Vald standardmodell: svm_rbf**, baserat på högst valideringsmakro-F1. Det är ett motiverat standardval för appen, men innebär ingen garanti för bäst resultat på egna bilder. SVM är flexibel men dyrare vid inferens; den linjära baslinjen är snabbare.

## Fel per verklig siffra

Varje cell visar antal fel / antal bilder samt recall. Svårighet bör jämföras med recall, inte enbart antal fel när klasserna är olika stora.

| Siffra | logistic_regression | random_forest | svm_rbf |
| --- | ---: | ---: | ---: |
| 0 | 29/987 (recall 0.9706) | 10/987 (recall 0.9899) | 3/987 (recall 0.9970) |
| 1 | 34/1124 (recall 0.9698) | 23/1124 (recall 0.9795) | 9/1124 (recall 0.9920) |
| 2 | 112/993 (recall 0.8872) | 25/993 (recall 0.9748) | 17/993 (recall 0.9829) |
| 3 | 112/1022 (recall 0.8904) | 55/1022 (recall 0.9462) | 25/1022 (recall 0.9755) |
| 4 | 70/974 (recall 0.9281) | 32/974 (recall 0.9671) | 14/974 (recall 0.9856) |
| 5 | 103/903 (recall 0.8859) | 32/903 (recall 0.9646) | 17/903 (recall 0.9812) |
| 6 | 48/986 (recall 0.9513) | 25/986 (recall 0.9746) | 14/986 (recall 0.9858) |
| 7 | 81/1044 (recall 0.9224) | 42/1044 (recall 0.9598) | 24/1044 (recall 0.9770) |
| 8 | 115/975 (recall 0.8821) | 42/975 (recall 0.9569) | 24/975 (recall 0.9754) |
| 9 | 83/992 (recall 0.9163) | 53/992 (recall 0.9466) | 23/992 (recall 0.9768) |

### logistic_regression

Totalt 787 fel. Lägst recall: 8 (0.8821), 5 (0.8859), 2 (0.8872).

Vanligaste riktade förväxlingar: 7→9 (38), 4→9 (37), 3→5 (35), 9→7 (30), 2→8 (29).

![Förväxlingsmatris](figures/logistic_regression_confusion_matrix.png)

![Felbilder](figures/logistic_regression_validation_errors.png)

### random_forest

Totalt 339 fel. Lägst recall: 3 (0.9462), 9 (0.9466), 8 (0.9569).

Vanligaste riktade förväxlingar: 3→8 (16), 4→9 (16), 7→9 (15), 9→3 (13), 3→2 (12).

![Förväxlingsmatris](figures/random_forest_confusion_matrix.png)

![Felbilder](figures/random_forest_validation_errors.png)

### svm_rbf

Totalt 170 fel. Lägst recall: 8 (0.9754), 3 (0.9755), 9 (0.9768).

Vanligaste riktade förväxlingar: 3→8 (10), 7→2 (10), 4→9 (7), 3→2 (6), 6→0 (6).

![Förväxlingsmatris](figures/svm_rbf_confusion_matrix.png)

![Felbilder](figures/svm_rbf_validation_errors.png)

## Tolkning och begränsningar

Gemensamma siffror bland de tre svåraste enligt recall: 8.

De icke-linjära modellernas uppmätta förbättring över den linjära baslinjen är förenlig med att pixelmönstren kräver mer flexibla beslutsgränser. Det bevisar inte en enskild felorsak. Galleri: de första 16 felen i fast valideringsordning, inte ett representativt slumpurval. Den tidigare visuella granskningen finns i ../classical_error_analysis.md.

Liknande öglor, lutning och strecktjocklek kan bidra till förväxlingar. Dessa är visuella hypoteser, inte uppmätta orsaker. Överanpassning kan inte fastställas utan exempelvis tränings-/valideringskurvor. Ingen författarbaserad uppdelning har verifierats. En valideringsuppdelning ger osäkerhet; upprepade val kan överanpassas till den.

Appens bildanpassning ändrar inte modellens träningspipeline: den ger råa 28×28 uint8-pixlar till samma sparade pipeline. Egna fotografier kan ha skuggor, flera objekt eller annat skrivsätt och omfattas inte av MNIST-måtten. Sannolikhetsestimat är inte verifierat kalibrerade och SVM-beslutspoäng är inte sannolikheter.

Milstolpe 4: lås modell och förbehandlingsbeslut, gör en separat slutlig testutvärdering och färdigställ rapporten. Testdata får inte styra modellval eller uppladdningsförbehandling.
