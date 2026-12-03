# Visuell felanalys av huvudexperimentet

Denna granskning gäller körningen med frö 42, 50 000 träningsbilder och 10 000
valideringsbilder. Den kompletterar [sammanfattningen](classical_model_summary.md).
Inga testbilder har använts.

RBF-SVM gör 170 fel på valideringen, jämfört med 339 för Random Forest och 787
för logistisk regression. SVM:s två vanligaste riktade förväxlingar är 7→2 och
3→8, tio bilder vardera. Att felet 7→2 är vanligt innebär inte att de flesta
sjuor är problematiska: 1 020 valideringssjuor klassificeras korrekt.

I [SVM:s felgalleri](figures/svm_rbf_validation_errors.png) syns konkreta exempel:

- Första raden, åttonde bilden: etiketten är 6 men modellen svarar 0. Bilden har
  en tydlig sluten ögla och ett kort uppåtgående streck. Det gör förväxlingen
  visuellt begriplig, men bilden bevisar inte vilken egenskap modellen använde.
- Första raden, femte bilden: en 7 med ett långt tvärstreck klassificeras som 2.
  Det illustrerar ett skrivsätt som skiljer sig från en enkel sjua med diagonal.
- Andra raden, sjunde bilden: en 8 klassificeras som 0 trots två synliga öglor.
  Den visar att en mänskligt synlig formskillnad inte alltid ger rätt svar med
  en modell som använder pixelavstånd i en utplattad representation.

Detta är de första 16 felen i en reproducerbar ordning, inte ett slumpmässigt
urval eller en fullständig orsaksanalys. Etiketterna behandlas som facit; inga
felaktiga etiketter har fastställts. Fördjupad analys bör gruppera fel efter
skrivstil och bildgeometri utan att använda testdata för att ändra modellen.

SVM:s högre valideringsresultat kostar 42,67 sekunders prediktion för hela
valideringen, jämfört med 0,39 sekunder för skogen och cirka 0,007 sekunder för den
linjära modellen. Dessa är batchtider i en enda körning och kan inte direkt
användas som latens för en framtida interaktiv app. SVM är förstahandskandidat
utifrån makro-F1; mät senare även faktisk enbildslatens innan appens modellval låses.
