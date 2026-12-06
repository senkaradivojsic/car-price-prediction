Predviđanje cena automobila (Car Price Prediction)

1. O projektu

Ovaj projekat se bavi predviđanjem cena polovnih automobila primenom algoritama mašinskog učenja.
Da bi došli do najboljeg ml modela moramo proći kroz analizu podataka o automobilima, njihovo čišćenje i pripremu za modelovanje, 
kroz razvoj dodatnih karakteristika (feature engineering), treniranje i evaluaciju više regresionih modela,
kao i izbor modela koji daje najbolje rezultate u predviđanju cena.

2. Skup podataka (Dataset)

Projekat koristi skup podataka koji sadrži informacije o polovnim automobilima.
Originalni skup podataka sadrži:

- 56.244 zapisa
- 12 kolona

Podaci obuhvataju sledeće karakteristike:

- Proizvođač i model automobila
- Godina proizvodnje
- Stanje vozila
- Pređena kilometraža
- Zapremina motora
- Vrsta goriva
- Tip menjača
- Pogon
- Segment vozila
- Cena automobila

Ciljna promenljiva je priceUSD, koja predstavlja cenu automobila izraženu u američkim dolarima.

3. Struktura projekta

Projekat je organizovan kroz sledeće direktorijume:

- data/ – originalni, očišćeni i dodatno obrađeni skupovi podataka.
- models/ – sačuvani trenirani modeli mašinskog učenja.
- notebooks/ – Jupyter sveske koje sadrže analizu podataka i eksperimente.
- src/ – Python skripte za čišćenje podataka, pripremu, kreiranje dodatnih karakteristika, treniranje i evaluaciju modela.

4. Čišćenje i priprema podataka

Proces pripreme podataka obuhvata:

- Obradu nedostajućih vrednosti.
- Uklanjanje dupliranih zapisa.
- Identifikaciju i obradu neispravnih vrednosti.
- Obradu numeričkih i kategorijskih promenljivih.
- Kreiranje dodatnih karakteristika (Feature Engineering).
- Kodiranje kategorijskih promenljivih i skaliranje numeričkih promenljivih gde je potrebno.

5. Korišćeni modeli mašinskog učenja

U projektu su testirana četiri regresiona algoritma:

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- Gradient Boosting Regressor

Za evaluaciju modela korišćene su sledeće metrike:

- MAE – srednja apsolutna greška.
- MSE – srednja kvadratna greška.
- RMSE – koren srednje kvadratne greške.
- R² – koeficijent determinacije.

6. Rezultati modelovanja

Model Random Forest Regressor ostvario je najbolje ukupne rezultate.

MAE: 1.062

R²: 0,9121

Model objašnjava približno 91,21% varijabilnosti cena automobila, uz prosečno apsolutno odstupanje predviđene cene od približno 1.062 USD.

7. Izbor konačnog modela

Kao konačni model izabran je Random Forest Regressor jer je ostvario najbolje rezultate među testiranim algoritmima.

Visoka vrednost R² metrike i relativno niska MAE vrednost ukazuju na dobru sposobnost modela da prepozna složene odnose
između karakteristika automobila i njihove tržišne cene.
