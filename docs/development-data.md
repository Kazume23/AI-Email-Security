# Roboczy zbiór treningowy PL/EN — 5 grudnia 2026

Status: `development_only`. Przygotowano gotowe do treningu podziały, bez
zmieniania kryteriów zatwierdzenia A/B/C i dodatkowych profili badawczych.
Nie jest to niezależny test końcowy.

## Nowe materiały

| Źródło | Zakres | Import |
| --- | --- | ---: |
| [Panza Emails](https://huggingface.co/datasets/ISTA-DASLab/Panza-emails), Apache-2.0, rewizja `3c972a7d1e8f747eedb5351003f4adb0cf35ffe7` | Zanonimizowana poczta napisana przez trzech dawców. Klasa 0 przyjęta dla roboczego treningu: nie jest to zbiór etykiet bezpieczeństwa. | 526 EN |
| [MeAJOR 2.0](https://doi.org/10.5281/zenodo.18471483), CC BY 4.0 | Tylko etykieta 0 z TREC-05/06/07; klasa dodatnia pozostaje wykluczona jako niejednoznaczna. | 3000 EN |
| [Polish SFT, synthetic and judged](https://huggingface.co/datasets/shefowl/polish-sft-synthetic), CC BY 4.0, rewizja `6b1e1c13e6041bbeb34f4a48e091696b37cd837f` | Syntetyczne formalne maile, generator DeepSeek V4.1 Flash 1017. Jedynie kontrolna klasa legalna do treningu, nie rzeczywista poczta. | 372 PL |

Pliki Panza i Polish SFT pobrano z przypiętych rewizji, sprawdzono ich identyfikatory
blobów Git podane przez wydawcę i zapisano SHA-256 w `import_benign_corpora.py`.
Panza zawiera jedną linię z dwoma sklejonymi obiektami JSON; oba odczytano
bez zmian tekstu, odnotowując naprawę w raporcie (166, 210 i 150 wiadomości
od poszczególnych dawców). Podziały Panza dotyczą badania personalizacji stylu,
nie naszego testu bezpieczeństwa; obie części są użyte wyłącznie do treningu.

MeAJOR zweryfikowano na podstawie MD5 wydawcy `78e397ad8447bcdba5a98097921ba8bd`
i SHA-256 `5a9de6c207634f068928ed0cc68d78ee2fd594ed9a587daf4048974c95715c1a`.
Spośród 56 082 rekordów z deklarowanym językiem EN i etykietą 0, po kontroli
tekstu wybrano 56 027 poprawnych wierszy. Pozostało 53 491 różnych tekstów po
odrzuceniu 2536 powtórzeń; nie znaleziono identycznego tekstu o klasie dodatniej.
Limit 1000 na źródło zastosowano deterministycznie, według hasha tekstu, przed
kosztowniejszą kontrolą bliskich duplikatów. Nie mapujemy etykiety spam na
phishing. W przyszłości można odtworzyć większą próbę tego samego źródła.

Polish SFT zawiera 5571 przykładów, w tym 388 z kategorią `email_formal`.
372 przeszły kontrolę metadanych oceny (fluency/task co najmniej 4, brak pętli),
struktury dwóch ról, rozmiaru i formatu korespondencji. Zapisano jedynie odpowiedź,
nie polecenie generatora. Hash znormalizowanego polecenia służy wyłącznie do
grupowania; nie jest dowodem niezależności semantycznych rodzin. Nie generowano
maili atakujących. Etykiety tych przykładowych legalnych tekstów mają charakter
pomocniczy, nie zastępują ręcznego oznaczenia rzeczywistej poczty.

## Zbiór gotowy do użycia

Import supplemental: `data/candidates/benign-supplement/imports/20261205T164937Z-691b1c54/`.
Powtórne uruchomienie importera dało identyczne hashe siedmiu plików rekordów.
Pula kandydacka jest połączona z rzeczywistymi danymi PhishPLENS z wcześniejszego
importu. Po grupowaniu względem całej zweryfikowanej historii pozostało 4330
nowych binarnie oznaczonych tekstów: 4007 klasy 0 i 323 klasy 1, w 4111 grupach.
W klasie 0 jest 372 przykładów syntetycznych. Dwa nowe wiersze nakładały się
grupowo na historię, a cztery grupy w całej puli zawierały sprzeczne etykiety.

Podziały zapisano w `data/development/20261205T165126Z-5f0c91e6/`:

| Podział | Język | Legalne | Phishingowe |
| --- | --- | ---: | ---: |
| Trening | EN | 2021 | 2021 |
| Trening | PL | 136 | 136 |
| Walidacja | EN | 13 | 33 |
| Walidacja | PL | 10 | 55 |
| Trening razem | | 2157 | 2157 |
| Walidacja razem | | 23 | 88 |

Trening: 4314 tekstów, 4311 grup po scaleniu między językami. Spośród 2157
przykładów klasy 0, 98 to syntetyczna poczta PL. Z puli wszystkich rozwijających
przykładów (9874 rekordy z historycznym treningiem) wybieramy po jednym
przedstawicielu na grupę/język i wyrównujemy klasy osobno dla EN oraz PL.
Pierwszeństwo mają nowe, rzeczywiste rekordy PhishPLENS; pozostałych
przedstawicieli dobieramy deterministycznie z różnych źródeł. W treningu
jest 526 Panza, 1085 MeAJOR i 98 Polish SFT. Pozostałe źródłowe rekordy nie
są tracone i pozostają w oddzielnej puli kandydatów.

Walidację wybrano grupowo wyłącznie z rzeczywistych, zebranych wiadomości
PhishPLENS (około jednej czwartej tej puli, ziarno 42). Zawiera 111 tekstów,
99 grup, obie klasy i oba języki; żadna grupa, hash tekstu, znana kampania
ani rodzina nie występuje jednocześnie w treningu i walidacji. Nie zawiera
Panza, MeAJOR, historii ani danych syntetycznych. Użycie PhishPLENS do tego
pilotażu oznacza, że nie może stanowić niewidzianego testu tego modelu.

Pliki `train.jsonl`, `validation.jsonl`, `audit.json` i `manifest.json` są
lokalne, ignorowane przez Git. Ładowarka sprawdza ich sumy, skład klas,
pochodzenie oraz rozłączność. Brak podziału końcowego jest zamierzony.
Nie twierdzimy, że połączenie źródeł jednoklasowych lub danych sztucznych
usuwa zależność stylu od etykiety. Trzy osoby w Panza, historyczna poczta
TREC oraz mała walidacja PL/EN ograniczają wnioski. Ten podział służy
iteracji prototypu, nie porównaniu prerejestrowanemu.

Sprawdzenie: oba podziały odczytano przez właściwą ładowarkę i zweryfikowano
hashe oraz rozłączność. Na rzeczywistym treningu Keras przygotował słownik
20 000 tokenów i długość 1024 (99,28% przykładów mieści się w tej długości).
TF-IDF XGBoost przy 20 000 cech nie zwrócił żadnego pustego wektora treningowego
ani walidacyjnego. Pełne testy lokalne: 152/152, w tym rzeczywisty zapis i odczyt
modeli na neutralnych danych technicznych w obu trybach. Ruff oraz kontrola
zależności są poprawne. Nie uruchomiono właściwej oceny skuteczności.

## Uruchomienie w PyCharm

W konfiguracji uruchomienia `train_model.py` (katalog roboczy: projekt),
pole Parameters:

```text
--development --dataset data/development/20261205T165126Z-5f0c91e6 --architecture conv1d --seed 42
```

W konfiguracji `train_xgboost.py`:

```text
--development --dataset data/development/20261205T165126Z-5f0c91e6 --seed 42
```

Obie ścieżki zapisują nowy artefakt i raport `development-selection.json`
ze statusem `development_only`. Nie tworzą zamrożonego wyboru badawczego
i nie zmieniają `models/current.json` ani wskaźnika XGBoost. Oficjalne skrypty
ewaluacji nie akceptują tego zbioru jako zatwierdzonego testu końcowego.

Odtworzenie importu i podziału, po pobraniu plików źródłowych:

```text
import_benign_corpora.py --panza data/candidates/panza --meajor data/candidates/18471483/meajor_cleaned_preprocessed.parquet.gzip --polish-sft data/candidates/polish-sft/sft.jsonl
prepare_development.py --phishplens data/candidates/23579138/imports/20261205T153115Z-13e2ef18/candidates-real-bilingual.json --supplement data/candidates/benign-supplement/imports/<id>/candidates.json
```

Każda operacja tworzy nowy katalog, bez nadpisywania wcześniej zapisanych danych.
