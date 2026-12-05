# Eksperyment Keras A/B/C — v0.3.0

Stan: infrastruktura gotowa i sprawdzona na małych danych technicznych.
Właściwe badanie nie zostało uruchomione. Kandydaci nie spełniają warunków
udokumentowanych w [protokole](protocol-v030.md) i [audycie](data-audit-v030.md).

## Uruchamianie i wybór modelu

1. W PyCharm uruchom run_demo.py, a w aplikacji wybierz TensorFlow / Keras
   albo Porównaj modele.
2. Domyślne ustawienie w config.toml, sekcja keras, to bundle = "current".
   Odczytywany jest models/current.json. Aplikacja wyświetla identyfikator
   i architekturę rzeczywiście załadowanego modelu.
3. Do świadomego sprawdzenia konkretnego istniejącego artefaktu można wpisać
   jego identyfikator w bundle, np. 20261113T092750Z-ba0ef567, i ponownie
   uruchomić aplikację. Wartość "current" przywraca domyślny wybór.
   To lokalny wybór do analizy, nie zatwierdzenie jakości modelu.

Trening nigdy nie zapisuje current.json. Każdy nowy model ma osobny katalog,
metadane, sprawdzoną sumę SHA-256 i zapisany słownik. Model A jest przypięty
identyfikatorem i hashem, nie aktualnym wskaźnikiem aplikacji.

Osobny zatwierdzony profil z `prepare_corpus.py` można trenować przez
`train_model.py --profile <profil> --dataset <katalog> --architecture conv1d --seed 42`.
Wymagana jest jawna architektura i ziarno; nie miesza to badań z A/B/C.
`evaluate_model.py --profile <profil> --experiment <raport-treningu> --dataset <katalog>`
weryfikuje zamrożony artefakt i dopiero potem czyta odłożone zbiory.
W tych profilach progi F2 / F1 są wybierane na walidacji. Minimalny warunek
pilotażu: koszt `FP + 4*FN` niższy od obu naiwnych polityk (zawsze ostrzegaj /
nigdy nie ostrzegaj), pełne pokrycie obu klas. Odzwierciedla to większą wagę
przeoczenia ataku stosowaną w F2; nie jest to gwarancja produkcyjna i nie
zastępuje oceny niezależnej oraz decyzji użytkownika. Nie uruchomiono właściwych
treningów dodatkowych profili z powodu braku zaakceptowanych danych.

## Przyjęcie danych

prepare_experiment.py uruchomiony bez parametrów wykonuje audyt dotychczasowych
kandydatów i wszystkich dostępnych oryginalnych danych historycznych.
Nie tworzy manifestu dopuszczającego trening. Każdy przebieg zapisuje oddzielny
katalog data/v030/prepared/<id>. Oryginalne pliki i odrzucone podziały pozostają.

Nowy manifest kandydatów jest lokalnym plikiem JSON zawierającym tablicę sources.
Każda pozycja opisuje jeden plik CSV lub JSONL:

| Pole | Znaczenie |
| --- | --- |
| id, source | Unikalny identyfikator pliku i kanoniczne źródło wiadomości |
| path, sha256 | Ścieżka względem manifestu i zweryfikowany hash pliku |
| role | development albo independent |
| publisher_url, version, retrieved_at | Oryginalny wydawca, wersja, data pozyskania |
| license, research_allowed | Licencja i świadoma weryfikacja uprawnień badawczych |
| origin, label_definition | Udokumentowane pochodzenie i definicje klas |
| language, synthetic | en oraz false dla danych dopuszczonych do tego badania |
| review_status, review_reason | accepted dopiero po weryfikacji pochodzenia i etykiet; opis decyzji |
| columns, label_map | Opcjonalne przemapowanie nazw kolumn i etykiet |

Wiersze mają kolumny subject i body albo text, oraz label. Domyślnie etykiety
to 0 i 1; inne wymagają jawnego mapowania. Opcjonalne category i campaign
są zachowywane w podziałach i raportach. Identyfikator campaign powinien być
globalnie jednoznaczny: gdy identyfikatory wydawcy są lokalne, użyj prefiksu
źródła; gdy ta sama kampania pojawia się w różnych kolekcjach, użyj wspólnego
identyfikatora. Nazwę source stosuj konsekwentnie także dla kolejnych wersji
tego samego korpusu. Nie umieszczaj prywatnych danych w identyfikatorach.

W PyCharm w konfiguracji prepare_experiment.py ustaw Parameters:

```text
--candidates data/v030/candidates.json
```

Po sprawdzeniu audytu i zatwierdzeniu wszystkich źródeł dodaj parametr --prepare.
Program zapisze manifest tylko gdy liczebność, rozłączność grup, źródła i
warunki pochodzenia przejdą kontrolę. Brak etykiety lub sprzeczna etykieta nie
staje się automatycznie klasą legalną. Grupowanie TF-IDF używa wszystkich tekstów
do kontroli przecieku; ten słownik nie jest słownikiem sieci.

## Trening i zamrożenie

Po uzyskaniu zatwierdzonego folderu danych uruchom train_model.py z parametrami:

```text
--dataset data/v030/prepared/<id> --architecture abc
```

Proces sprawdza manifest, hashe treningu i walidacji oraz artefakt A. Wyznacza
recall odniesienia z walidacji A. Wspólny słownik oraz długość wejścia B/C
powstają z treningu. Każda architektura jest trenowana dla ziaren 42, 43, 44
przy wspólnych ustawieniach i early stopping. Parametry i wersje bibliotek są
zapisywane; ziarno i konfiguracja nie gwarantują bitowej powtarzalności między
platformami.

Do pojedynczego, jawnego przebiegu zamiast abc można wybrać average albo conv1d
i podać --seed 42, 43 lub 44. Taki przebieg nie zamraża pełnego badania i nie
odblokowuje testu. Raporty trafiają do reports/keras/<id>; artefakty do models.

Pełny przebieg zapisuje selection.json dopiero po sześciu udanych treningach
i walidacji. Zapisuje kryterium, rozrzut metryk, wszystkie artefakty, ich hashe,
progi i wybrany model. Wybór badawczy nie zmienia aktywnej wersji aplikacji.

Następnie evaluate_model.py, z parametrami odpowiadającymi temu samemu przebiegowi:

```text
--experiment reports/keras/<id-eksperymentu> --dataset data/v030/prepared/<id-danych>
```

Właściwy test i test niezależny są odczytywane po zamrożeniu i weryfikacji
wszystkich artefaktów, słowników oraz progów. Wyniki wszystkich
siedmiu artefaktów trafiają do katalogu final. Nie wybiera się ponownie modelu
na podstawie testu. Powtórne uruchomienie dla tego samego katalogu final nie
nadpisuje wyników. Przebieg przerwany wymaga jawnego rozstrzygnięcia metodologicznego.

Raporty Keras i XGBoost zawierają również `score_calibration`: Brier score,
ECE w 10 ustalonych przedziałach, pokrycie, liczebności klas oraz statystyki
niepustych przedziałów. Obliczenia wykorzystują wyłącznie poprawne wyniki
liczbowe obu klas; przy ich braku wartości metryk pozostają null.
To ocena opisowa, wspólna z [raportami porównawczymi](comparison.md#metryki),
także dla przedstawicieli grup. Nie zmienia zamrożonego wyboru modelu,
progów ani kryteriów A/B/C i nie potwierdza kalibracji prawdopodobieństwa ataku.

## Diagnostyka rozwojowa

evaluate_scenarios.py wykorzystuje wyłącznie istniejące przykłady z samples.
Bez parametrów analizuje wybrany model; podając --bundle ID więcej niż raz,
można porównać zachowanie zapisanych artefaktów. Raporty w reports/keras-diagnostics
zawierają wyniki według źródła, kategorii, długości, udziału OOV i poprawności.
Przycięcie, odrzucenie wejścia i błąd inferencji są odrębne. Ocenę wrażliwości
fragmentów pozostawiono na żądanie w Streamlit.

Wyniki rozwojowe nie są testem końcowym. Nie ma możliwości wyciągnięcia z nich
wniosku o skuteczności operacyjnej ani o przyczynach wszystkich pomyłek.
