# Predviđanje cena automobila (Car Price Prediction)

## 1. O projektu

Ovaj projekat se bavi predviđanjem cena polovnih automobila primenom algoritama mašinskog učenja.
Da bi došli do najboljeg ml modela moramo proći kroz analizu podataka o automobilima, njihovo čišćenje i pripremu za modelovanje, 
kroz razvoj dodatnih karakteristika (feature engineering), treniranje i evaluaciju više regresionih modela,
kao i izbor modela koji daje najbolje rezultate u predviđanju cena.

## 2. Skup podataka (Dataset)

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

## 3. Struktura projekta

Projekat je organizovan kroz sledeće direktorijume:

- data/ – originalni, očišćeni i dodatno obrađeni skupovi podataka.
- models/ – sačuvani trenirani modeli mašinskog učenja.
- notebooks/ – Jupyter sveske koje sadrže analizu podataka i eksperimente.
- src/ – Python skripte za čišćenje podataka, pripremu, kreiranje dodatnih karakteristika, treniranje i evaluaciju modela.

## 4. Čišćenje i priprema podataka

Proces pripreme podataka obuhvata:

- Obradu nedostajućih vrednosti.
- Uklanjanje dupliranih zapisa.
- Identifikaciju i obradu neispravnih vrednosti.
- Obradu numeričkih i kategorijskih promenljivih.
- Kreiranje dodatnih karakteristika (Feature Engineering).
- Kodiranje kategorijskih promenljivih i skaliranje numeričkih promenljivih gde je potrebno.

## 5. Korišćeni modeli mašinskog učenja

U projektu su testirana četiri regresiona algoritma:

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- Gradient Boosting Regressor

## 6. Rezultati modela

Za evaluaciju modela korišćene su sledeće metrike: MAE, MSE, RMSE i R².

| Model | MAE | MSE | RMSE | R² |
|---|---:|---:|---:|---:|
| Decision Tree | 1357.13 | 9769815 | 3125.67 | 0.8586 |
| Gradient Boosting | 1539.67 | 7966689 | 2822.53 | 0.8847 |
| Linear Regression | 2097.55 | 19683120 | 4436.57 | 0.7151 |
| **Random Forest** | **1062.21** | **6075837** | **2464.92** | **0.9121** |

## 7. Izbor konačnog modela

Kao konačni model izabran je Random Forest Regressor jer je ostvario najbolje rezultate među testiranim algoritmima.

Na osnovu ostvarenih rezultata, Random Forest Regressor izabran je kao konačni model jer je ostvario najbolje ukupne rezultate među testiranim modelima, sa vrednošću R² od 0.9121 i MAE od približno 1.062 USD.

Visoka vrednost R² metrike i relativno niska MAE vrednost ukazuju na dobru sposobnost modela da prepozna složene odnose
između karakteristika automobila i njihove tržišne cene.

## 8. Izvor dataseta

Originalni skup podataka dostavljen je u okviru praktičnog zadatka na IT Academy. Dataset sadrži podatke o polovnim automobilima, uključujući njihove karakteristike i cene.

Link do dataseta u ovom projektu:

https://github.com/senkaradivojsic/car-price-prediction/blob/main/data/cars.csv

## 9. Pokretanje projekta

- Klonirati GitHub repozitorijum:

  git clone https://github.com/senkaradivojsic/car-price-prediction.git

- Ući u direktorijum projekta:

  cd car-price-prediction

- Instalirati potrebne biblioteke:

  pip install -r requirements.txt

- Otvoriti Jupyter Notebook iz foldera `notebooks` i pokrenuti ćelije redom.
