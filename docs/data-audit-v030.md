# Audyt danych v0.3.0 — 2026-11-17

Status: dobór danych niezakończony. Nie uruchomiono treningu B/C ani nie zmieniono aktywnego modelu A.
Użytkownik wybrał poszukiwanie większych, wiarygodnych danych zamiast treningu pilotażowego.

## Odrzucony główny zbiór

[Zenodo 13474746](https://zenodo.org/records/13474746): po usunięciu powtórzeń
pozostało 100 tekstów (77 legalnych i 23 phishingowe), mimo 2000 wierszy.
Po kontroli podobieństwa ze starym korpusem podział grupowy dał tylko 22 przykłady
walidacyjne i 9 testowych. Nie jest to odpowiednia podstawa wyboru nowego modelu.
Dotychczasowe pliki data/v030 są roboczymi kandydatami, nie zatwierdzonym eksperymentem.
prepare_experiment.py domyślnie wykonuje teraz wyłącznie audyt.

[SunnyThakur25](https://github.com/SunnyThakur25/Phishing-Benign-Email-Dataset-Short-Version-):
200 przykładów, po 100 na klasę. Nie ustalono pochodzenia z rzeczywistych skrzynek.
Może być diagnostyką, ale nie dowodem skuteczności na prawdziwych nowych mailach.

## Większy kandydat: MeAJOR 2.0

[Oficjalny rekord](https://zenodo.org/records/18471483), autorzy: Francisco Cardoso,
João Vitorino, Paulo Mendes, Eva Maia, Isabel Praça. Licencja z API: CC-BY-4.0.
Pobrano Parquet i zweryfikowano opublikowany MD5 78e397ad8447bcdba5a98097921ba8bd.
Odtworzenie lokalnego audytu: uruchom audit_candidate.py w interpreterze projektu.
Pobieranie nie powoduje treningu. Pliki danych pozostają poza Git.

| Źródło w pliku | Etykieta 0 | Etykieta 1 |
| --- | ---: | ---: |
| trec5 | 29929 | 19654 |
| trec6 | 11208 | 3797 |
| trec7 | 19513 | 24583 |

Łącznie 108685 wierszy, w tym jeden bez etykiety i źródła.
Nie występują wartości nazario ani nigerian_fraud, choć opis wymienia te korpusy.
Nie wiadomo, czy zostały pominięte, czy zmieniono ich oznaczenia.

[Artykuł autorów](https://pmc.ncbi.nlm.nih.gov/articles/PMC13080633/) wskazuje,
że TREC pochodzi z zadania wykrywania spamu. Nie potwierdzono procedury
ponownego oznaczenia każdego pozytywnego przykładu jako phishingu.
Dlatego nie zatwierdzamy automatycznie label=1 jako phishing: groziłoby to
badaniem spamu zamiast zagrożeń z tematu pracy. Rozmiar zbioru nie usuwa tej wątpliwości.

## Dalszy dobór

[Oryginalny korpus Jose Nazario](https://monkey.org/~jose/phishing/) udostępnia
roczne archiwa rzeczywistych wiadomości, także 2024 i 2025. To kandydat na
nowe ataki po deduplikacji ze starym korpusem, nie kompletny zbiór obu klas.
Potrzebne są legalne wiadomości z wielu źródeł oraz kontrola wpływu źródła
i podział według kampanii. Nie wolno deklarować rozwiązania problemu źródło–etykieta
wyłącznie przez połączenie nowego archiwum ataków z inną kolekcją legalnych maili.

Warunki wznowienia treningu: potwierdzone znaczenie etykiet, pochodzenie i licencja,
obie klasy w walidacji i teście, brak przecieku względem całego starego korpusu,
raport liczebności niezależnych grup i zatwierdzony protokół doboru danych.

## Aktualizacja — 2 grudnia 2026

Sprawdzono sumy SHA-256 trzech pełnych historycznych CSV (nie tylko ograniczonego
korpusu reviewed.csv), reviewed.csv oraz trzech oryginalnych podziałów A.
Wszystkie są zgodne z zapisanymi metadanymi. Nowy audyt grupowy uwzględnił
8101 historycznych grup i odrzucił dwie grupy ze sprzecznymi etykietami.
Wydzielenie historycznego treningu do przyszłego eksperymentu pozostawiło
5655 rekordów (4488 grup); nie zmieniono starych plików. Zenodo 13474746 ma
100 unikalnych wiadomości i jedynie 20 grup (10 na klasę).

Plik data/v030/independent.jsonl nie odpowiada opublikowanej sumie kandydata
SunnyThakur25: oczekiwano fbc5158d5308c376012a427c7a11d9a2616c6f9b569364d0e5bb085c62b0ff16,
otrzymano 3313e36b01dae47fa98b30818018393e9708eac24a6dd42462d53819fc83cbb2.
Wcześniejszy skrypt używał tej samej nazwy na wejście i podział wynikowy.
Plik pozostawiono; nie jest dopuszczony do treningu. Nowy audyt zapisuje
wyniki w oddzielnym katalogu data/v030/prepared/<id>, nie nadpisuje źródeł.

### Nowy kandydat z udokumentowanymi grupami

[Zenodo 23954793, v3 z 4.11.2026](https://zenodo.org/records/23954793),
Radoslav Miltchev, Dimitar Rangelov, Evgeni Genchev, CC BY 4.0.
Pobrano 2 grudnia oba pliki CSV i zweryfikowano MD5 z rekordu wydawcy.
Główny plik SHA-256: d09536161bc6d0e94c98f6c9bb24c0c2898ba94bf28eed8f89367297276eb320.
Metadane SHA-256: f1c10cd1dce580c7877ca450a2069007c561781b8d408da07ccd756f07a16732.
Pobrano wyłącznie statyczne tabele; nie uruchamiano generatora.

| Pochodzenie według metadanych | Legalne | Phishing |
| --- | ---: | ---: |
| original_v1 (deklarowane rzeczywiste e-maile i SMS) | 77 | 23 |
| generated_v3 | 923 | 977 |

Wszystkie 2000 tekstów jest różnych, lecz 1900 wygenerowano z 52 wskazanych
szablonów (26 na klasę). Heurystyka podobieństwa daje 1847 grup bez użycia
metadanych, co pokazuje, dlaczego samo usunięcie powtórzeń nie wystarcza.
Po połączeniu grup podobieństwa z zadeklarowanymi szablonami pozostaje 99 grup.
Odrzucenie jako podstawa eksperymentu: za mało rzeczywistych przykładów,
niejednorodna modalność e-mail/SMS i zależności szablonów. Zbiór mógłby być
osobnym testem syntetycznym w przyszłej iteracji, nie niezależnym testem
rzeczywistej poczty w v0.3.

### Przegląd innych źródeł (bez pobierania niezakwalifikowanych plików)

| Źródło i wydawca | Dane i licencja | Decyzja |
| --- | --- | --- |
| [Oryginalny Nazario](https://monkey.org/~jose/phishing/README.txt) | CC BY 4.0; ręcznie oznaczone z jednej skrzynki, późniejsze archiwa nieanonimizowane | Kandydat dodatniej klasy, brak odpowiadającej klasy legalnej i ryzyko nakładania się z A |
| [Phishing Codebook, 2024](https://arxiv.org/abs/2408.08967) | 503 oznaczone przykłady phishingu z Nazario, 2015–2021; licencja artykułu CC BY nie zastępuje licencji pliku danych | Tylko jedna klasa i źródło związane z A |
| [IWSPA-AP v2](https://www2.cs.uh.edu/~rmverma/book.html) | Dostęp naukowy wymaga legitymacji instytucjonalnej i NDA; nie uzyskano plików | Nie jest bezwarunkowo dostępny do wykorzystania |
| [SpaPhish v5](https://doi.org/10.17632/hz2d6gz7pc.5) | CC BY 4.0, 664 legalne i 731 phishingowych, ręczna weryfikacja rzeczywistych wiadomości | Język hiszpański, poza zakresem angielskiego eksperymentu |
| [SpearPhishMX v2](https://doi.org/10.17632/h4bxjk84jb.2) | CC BY 4.0, w opisanym badaniu 1114 legalnych, 1890 oznaczonych jako spear phishing; język hiszpański | Poza zakresem |
| [E-PhishLLM, publikacja autorów](https://arxiv.org/abs/2509.01791) | 16616 wygenerowanych przykładów w trzech językach | Osobny kierunek badań AI, nie rzeczywista poczta |

Ten przegląd dotyczy metadanych publikacji, więc nie przypisuje niepobranym
plikom sum kontrolnych ani liczby niezależnych grup. Nie zidentyfikowano
anglojęzycznego źródła obu klas spełniającego nowe minima oraz warunki
pochodzenia i licencji. Nie uruchamiamy właściwego treningu B/C.

## Kolejna weryfikacja źródeł — 2 grudnia 2026

Przegląd uzupełniający przed końcową iteracją, bez pobierania niezakwalifikowanych
korpusów lub załączników. Liczebności poniżej pochodzą z publikacji bądź kart
wydawców, nie z lokalnego przeliczenia.

| Źródło | Obserwacja | Decyzja |
| --- | --- | --- |
| [Phishing-IBM-Dataset](https://huggingface.co/datasets/jmmrcp/Phishing-IBM-Dataset) | 16672 rekordy według karty; brak opisu README, przykłady klasy dodatniej obejmują zwykłą niezamówioną reklamę, a legalna poczta pochodzi m.in. z Enron | Odrzucony: pochodzenie, uprawnienia i znaczenie etykiet niepotwierdzone |
| [drorrabin/phishing_emails-data](https://huggingface.co/datasets/drorrabin/phishing_emails-data) | 30651 rekordów, wtórne źródło z Kaggle, tekst przekształcony na wejście do LLM oraz ograniczany długością | Brak wystarczającej informacji o pierwotnych etykietach i licencji; nie jest nowym niezależnym źródłem |
| [Rashed/Ozcan, 2026](https://doi.org/10.3390/electronics15030630) | 19087 rekordów z kilku kolekcji, w tym poczty firmowej; w opisie klasy są jednocześnie raportowane jako phishing/spam, mimo deklarowanego podziału na trzy typy; brak zweryfikowanego podziału według pierwotnego źródła i klasy | Nie zatwierdzono; dostępność artykułu i zbioru nie rozwiązuje tej niejednoznaczności |
| [Dandotiya i in., 2026](https://doi.org/10.1038/s41598-026-35655-7) | Teksty z instytucjonalnych skrzynek nie są publiczne; zbiór 80000 obserwacji dotyczy stron, a nie wiadomości | Odrzucony dla klasyfikatora EML |
| [Przegląd i audyt przecieku, 2026](https://doi.org/10.3390/fi18120653) | Autorzy wykazali powtórzenia w popularnym korpusie phishingowym i odrębnie raportują syntetyczne dane oraz niejednoznaczne etykiety TREC | Potwierdza potrzebę kontroli grup i oddzielnych raportów; nie dostarcza nowego korpusu zweryfikowanej rzeczywistej poczty |
| [Zenodo 23954793](https://zenodo.org/records/23954793) | Lokalnie zweryfikowane 52 rodziny syntetycznych tekstów obu klas oraz osobne pochodzenie pozostałych 100 rekordów | Kandydat na ograniczony, osobny pilotaż syntetyczny; nie spełnia minimów podziałów treningowych ani rzeczywistej próby EN |

W wyszukiwaniu polskojęzycznych zbiorów znaleziono materiały informacyjne instytucji
bez kompletnego, licencjonowanego korpusu wiadomości obu klas. Nie wykorzystujemy
wycieków prywatnych skrzynek, danych samych stron URL ani zbiorów SMS jako rzeczywistej
polskiej poczty. Nie potwierdzono odpowiedniego korpusu PL.

Publikacje o danych generowanych przez LLM stanowią odrębny kierunek badania;
pochodzenie generatora, klasa, rodzina szablonów i niezależność muszą być sprawdzone
przed użyciem. Nie uruchamiamy generatorów wiadomości atakujących. Dotychczasowy
protokół rzeczywistych danych EN nie ulega zmianie. Na tym etapie nie zaakceptowano
nowego źródła do właściwego treningu B/C ani XGBoost.

## Sprawdzenie przed zakończeniem wdrożenia — 4 grudnia 2026

Ponownie sprawdzono lokalne manifesty: istnieją historyczne `data/manifest.json`
i `data/v030/manifest.json`, lecz żaden nie ma statusu zatwierdzonego pod aktualny
protokół. Nie ma nowego artefaktu XGBoost. W dodatkowym przeglądzie
[Classical-First Selective Cascades, 2026](https://www.mdpi.com/2079-9292/15/14/3051)
wykorzystuje kolekcje już rozważane w audycie (w tym IBM, kompilację wielu zbiorów
i drorrabin); nie dostarcza weryfikacji nowego pierwotnego korpusu obu klas.
[cw-l/email-corpus](https://github.com/cw-l/email-corpus) opisuje zredagowany
korpus spamu, scamów i phishingu, nie zatwierdzoną próbę również legalnej
poczty. Nie pobierano tych danych ani załączników. Nie znaleziono nowego
zakwalifikowanego korpusu EN/PL; wcześniejsze minima, kontrola rodzin i
warunki doboru nie zostały zmienione.

## Uzupełniająca weryfikacja źródeł z opisem pochodzenia

| Źródło | Wynik przeglądu dokumentacji pierwotnej |
| --- | --- |
| [Tóth i in., PhishFuzzer](https://arxiv.org/abs/2511.21448) | 3300 wiadomości bazowych, 19800 syntetycznych wariantów z identyfikatorem rodziny; nowo zebrana i zanonimizowana poczta to 100 przykładów phishingu (łącznie z symulacjami), 100 spamu i 100 legalnych. Pozostałe 3000 pochodzi z wcześniejszych kolekcji. Wersja zbioru jest udostępniona na [CC BY-NC 4.0](https://github.com/DataPhish/PhishFuzzer/blob/main/LICENSE), z zachowaniem warunków źródeł trzecich. Nowa część nie zapewnia 100 grup rzeczywistych ataków w teście niezależnym; warianty sztuczne nie zwiększają liczby niezależnych wiadomości bazowych. Ponadto znaczenie wcześniejszych etykiet wymaga ponownego potwierdzenia. |
| [NEST-Phish](https://arxiv.org/abs/2609.04474) | Ostateczny zestaw obejmuje 146 syntetycznych wiadomości obu klas. Nie spełnia nawet minimów liczebności pojedynczego podziału badawczego. |
| [IWSPA-AP, oryginalny opis organizatorów](https://ceur-ws.org/Vol-2124/invited_paper_1.pdf) | W pierwszej wersji legalną pocztę połączono m.in. z archiwów wycieków i kolekcji historycznych, a pozytywną klasę z poczty instytucjonalnej, Nazario i symulacji. Nie ustalono legalnie dostępnego, rozłącznego podzbioru obu klas z potwierdzonymi etykietami. Nie pozyskujemy archiwów wycieków. |
| [ChatSpamDetector, opis danych](https://arxiv.org/abs/2402.18093) | Autorzy wykorzystali 1010 wiadomości phishingowych z jednego źródła oraz 1000 legalnych z odrębnego korpusu. Nie jest to pierwotna kolekcja obu klas; podział nie rozwiązuje zależności źródło–etykieta. |

To weryfikacja deklaracji wydawców, nie audyt zawartości nowych plików. Nie
pobierano wiadomości ani nie uruchamiano generatorów. PhishFuzzer może być
kandydatem do osobnego badania syntetycznego po potwierdzeniu etykiet bazowych,
języka, praw do poszczególnych źródeł i rozłączności rodzin, ale nie zastępuje
rzeczywistej próby EN/PL. Warunkiem dalszego właściwego treningu pozostaje
uzyskanie zweryfikowanego korpusu obu klas i niezależnej próby zgodnie z
protokołem. Nie aktywowano żadnego nowego modelu.
