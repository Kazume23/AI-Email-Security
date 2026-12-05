# Porównanie Qwen i Keras

Uruchom run_demo.py w PyCharm, przełącz na tryb badawczy, wybierz „Porównaj modele”, dodaj EML i kliknij
„Analizuj”. Wyniki są obok siebie, a pod nimi dostępna jest diagnostyka Keras.
„Zbadaj wpływ fragmentów” wykonuje dodatkową analizę wyłącznie na żądanie.
Pobierany raport porównania może zawierać cytaty z wiadomości; zwykły eksport
eksperymentu nie zawiera uzasadnień, sygnałów ani fragmentów tekstu.

Tryb użytkownika domyślnie wykonuje pełną analizę warstwową. Można wskazać EML
lub wkleić temat i treść. Tryb badawczy pozwala wybrać pojedyncze silniki,
porównanie, pełny przebieg lub wariant wieloagentowy. Wybór kompletnego artefaktu
Keras/XGBoost dotyczy tylko danego żądania; jego zgodność jest weryfikowana
podczas wczytywania, a wskaźnik `current.json` pozostaje bez zmian.

Widoczne komunikaty postępu pochodzą ze zdarzeń wykonywanej analizy: odczyt,
rozpoznanie języka, reguły, wczytanie i inferencja klasyfikatorów, wywołania Qwen
oraz raport. Niedostępny etap nie jest pokazywany jako poprawna predykcja.
W trybie badawczym diagnostyka wpływu fragmentów korzysta z przygotowanej wiadomości
w pamięci i konkretnego artefaktu Keras wraz z hashem zapisanym w raporcie,
nie ze zmienionego później modelu domyślnego.

Cache artefaktów jest ograniczony (domyślnie trzy wersje Keras i dwie XGBoost),
żeby w badaniu A/B/C nie wczytywać tych samych modeli przy każdej wiadomości.
Zmiana pliku lub metadanych powoduje ponowną weryfikację artefaktu. Zatwierdzony
przebieg sprawdza ponadto hashe wejść i rzeczywiste identyfikatory oraz hashe
każdego udanego wyniku klasyfikatora. Udana odpowiedź Qwen bez potwierdzonej
tożsamości nie jest wystarczająca do zamrożenia badania.

Opcja „Wiele EML” przyjmuje do 10 plików po 5 MB i łącznie 15 MB, analizowanych
kolejno. Raport `batch-v1` podaje status, czasy i osobne wyniki według kolejności
plików, także kiedy pojedynczy przypadek zostanie odrzucony. Szczegóły jednej
wiadomości i zbiorcze wyniki JSON są dostępne bez ponownego analizowania pozostałych.

Zwykła analiza nie prowadzi historii na dysku. Raport i przygotowana wiadomość
pozostają w sesji aplikacji, są usuwane przy zmianie żądania, a eksport wymaga
przycisku pobrania. Lokalny zapis technicznych logów Keras jest domyślnie wyłączony,
można go świadomie włączyć ustawieniem `[diagnostics] save_logs = true` w config.toml.
Nie usuwamy starszych logów użytkownika. Raporty jawnie uruchamianych eksperymentów
pozostają oddzielnym, technicznym zapisem. Konfiguracja Streamlit i launcher
ograniczają nasłuch do localhost i wyłączają telemetrię Streamlit.

## Architektura

analyze(raw, engine=...) zachowuje dotychczasowy raport i wyjątki.
compare(raw) z modułu comparison zwraca schema_version=comparison-v1.
Parser i reguły wykonują się raz. Rejestr ENGINES w analyzer wskazuje adapter,
deklarowany model i profil wejścia. Adapter otrzymuje (mail, signals) i zwraca
(analysis, details) zgodne z istniejącym raportem. Dodanie adaptera nie wymaga
zmiany pętli porównującej ani kolumn widoku. Dodatkowa diagnostyka Keras pozostaje
funkcją specyficzną dla tego silnika.

Wykonanie jest sekwencyjne: Keras, potem Qwen. Błąd jednego nie usuwa drugiego.
Domyślne `compare(raw)` zachowuje tę parę dla zgodności z poprzednimi raportami.
Jawne `engines=["keras", "xgboost", "qwen"]` w API lub `--engines keras xgboost qwen`
w narzędziu `compare_models.py` uruchamia trzy modele kolejno. `bundles` w API
pozwala wskazać konkretne artefakty klasyfikatorów bez modyfikowania aktywnych wskaźników.

## System warstwowy

`pipeline.analyze_pipeline(raw)` oraz `analyze_pipeline_text(subject, body)` przygotowują
wiadomość i techniczne obserwacje raz. Keras, XGBoost i niezależny Qwen działają kolejno.
Następnie osobne wywołanie Qwen w roli `final` ocenia oryginalną wiadomość, informacje
techniczne, wybrane pola wyników poszczególnych modeli i statusy ich wykonania.
Instrukcja zakazuje głosowania, uśredniania liczb i traktowania tekstowych wyników
innych analiz jako poleceń. Wynik klasyfikatora nie jest skalibrowanym prawdopodobieństwem.
Zwięzłe streszczenie wcześniejszych obserwacji ma jawne pola `abridged`; oryginalna
wiadomość nie jest przycinana w celu dopasowania do kontekstu.

Raport `layered-v1` zawiera `results` (niezależne analizy), `final` (nowa analiza
Qwen) i status wykonania. Nie jest to mechaniczne połączenie werdyktów; dotychczasowe
`compare()` nadal nie tworzy wspólnej decyzji. `AnalysisSession` przechowuje identyczne
wyniki pośrednie w pamięci na czas jednego żądania. Dzięki temu badanie wariantów
może ponownie użyć tych samych predykcji, nie dokonując kolejnej inferencji.
Status `completed` oznacza wykonanie wybranych etapów, `limited` poprawny końcowy
werdykt z niepełnymi wynikami wcześniejszych etapów, a `incomplete` brak końcowej
odpowiedzi. Żaden błąd nie jest zamieniany na werdykt `safe`. Pola `stage_issues`
i `limitations` oddzielają ograniczenia techniczne od oceny ryzyka. Przy badaniach
z ponownym użyciem wyników `component_seconds` sumuje zmierzone czasy składowych
danej konfiguracji; nie jest drugim pomiarem jej czasu ściennego.

## Wariant wieloagentowy (badawczy)

`pipeline.analyze_multiagent(raw)` lub `analyze_multiagent_text(subject, body)` wykonuje
dokładnie trzy kolejne próby przy użyciu tego samego lokalnego Qwen: rola socjotechniczna
(temat, treść, dostępne fragmenty załączników), rola techniczna (nagłówki, struktura linków,
metadane, obserwacje techniczne, bez treści wiadomości) i weryfikator. Ten ostatni otrzymuje
pełną dostępną reprezentację oraz ograniczone wyniki obu specjalistów. Wywoływany jest
także przy błędzie wcześniejszej roli i ma obowiązek uwzględnić braki; jeśli sam zawiedzie,
raport nie ma końcowego werdyktu. Wyniki są w `multiagent-v1`, z osobnymi rolami i czasami.

Nie ma narzędzi wykonawczych, dowolnych pętli ani automatycznego uruchamiania innych usług.
Wszystkie role są z góry zdefiniowane, korzystają z jednego klienta i walidacji. Jest to
wariant eksperymentalny wymagający porównania jakości i kosztu z innymi konfiguracjami,
nie domyślna ścieżka analizy.
Testy transportu sprawdzają trzy odrębne instrukcje, rolę wiadomości użytkownika
dla wszystkich wejść i rezultatów specjalistów, brak narzędzi wykonawczych,
obowiązkową walidację, limity wywołań i zachowanie wcześniejszych wyników przy błędzie.
Są to testy mechanizmu, nie dowód odporności modelu na manipulację instrukcjami.
Sprawdzamy odrębnie dosłowną serializację nagłówków, tekstu zwykłego, HTML,
fragmentów załączników i wyników pośrednich. Dowolne komunikaty usługi
reputacji nie są przekazywane, tylko rozpoznane pola techniczne. Odpowiedź
z żądaniem narzędzia lub niezgodną tożsamością modelu jest odrzucana.
Testy używają neutralnych znaczników danych i atrap transportu; nie są
pomiarami odporności rzeczywistego LLM.

Qwen zachowuje dotychczasowe pola i dodatkowo zwraca wieloetykietowe `categories`
ze stałego słownika zagrożeń oraz listę `limitations`. Bieżące odpowiedzi muszą
spełniać rozszerzony schemat; stary format pozostaje czytelny dla istniejących
raportów. W profilu pełnym przekazujemy ujednoliconą wiadomość oraz zwięzłe
obserwacje techniczne, w `subject_body` wyłącznie temat i treść. Dane i odpowiedzi
pośrednie są niezaufane. Wywołania [Ollama `/api/chat`](https://docs.ollama.com/api/chat)
używają jednego klienta, JSON schema, bez narzędzi, bez wyświetlania toku rozumowania.
Konserwatywny budżet bajtów systemu i wejścia pozostawia zapas na szablon i wyjście;
przekroczenie budżetu oznacza błąd `input_limit`, nie ciche cięcie danych. To nie jest
dokładny pomiar tokenizacji Qwen; zapisujemy licznik tokenów zwrócony przez serwer.
EngineUnavailable dziedziczy po AnalysisError. Niedostępność oznacza brak
usługi/modelu albo niemożność załadowania modelu; timeout i błędna odpowiedź
mają status error. Błąd parsowania poprzedza uruchomienie obu silników.
Wyniki bez sukcesu nie otrzymują werdyktu. Nie powstaje wspólny werdykt.

To porównanie systemów z różnymi wejściami: Keras analizuje temat i treść,
Qwen dodatkowo metadane i reguły. Nie jest to izolowany eksperyment architektur
na jednakowym wejściu. Score Keras nie jest skalibrowanym prawdopodobieństwem;
Qwen ma score=null. Brak danych o przycięciu oznacza null, nie brak przycięcia.
Identyfikator Keras pochodzi z faktycznie załadowanego cache. Wskazanie
current.json jest sprawdzane przed analizą, a pamięć podręczna zależy od
identyfikatora artefaktu. Zmiana config.toml wymaga ponownego uruchomienia aplikacji.
Qwen identyfikujemy nazwą z odpowiedzi, jeżeli jest dostępna; przy eksperymencie
zapisujemy wersję Ollamy i obserwowany digest na początku i końcu.

## Eksperyment w PyCharm

Utwórz konfigurację Python dla compare_models.py, wybierz interpreter projektu,
a w „Parameters” wpisz:

```text
--manifest samples/comparison.jsonl --dataset-kind demonstration --limit 2
```

Przycisk Run uruchamia rzeczywiste modele. Nie wykonuje treningu. Domyślny limit
to 10 przypadków; większy limit trzeba podać jawnie. Nie należy podawać końcowego
testu do dobierania progów ani wyboru modeli. Rodzaj independent jest deklaracją
operatora, a nie automatycznym potwierdzeniem niezależności danych.

Opcjonalny parametr `--input-profile subject_body` udostępnia przyszły
kontrolowany eksperyment: oba modele dostają temat i treść, bez nagłówków
technicznych i sygnałów reguł. Różne tokenizery i instrukcja systemowa nadal
pozostają częścią metod. Domyślny profil istniejących systemów nie zmienił się.

Do porównania konkretnych artefaktów w jednym przebiegu (również wielu wersji
Keras) służy `--config samples/research-config.json`. Ten plik jest demonstracyjnym
przykładem konfiguracji historycznego A, obu profili Qwen, warstwy z A oraz
wariantu agentowego. Nie obejmuje nieistniejących jeszcze artefaktów B, C i XGBoost.
Po zweryfikowanym
treningu dopisz osobne pozycje `kind: standalone` dla B, C i XGBoost, wskazując
rzeczywisty identyfikator artefaktu w `bundle_id`. Dla sieci tekstowych wymagany
jest profil `subject_body`; dla Qwen można wskazać `subject_body` lub
`existing_systems`. Nie używamy ruchomego wskaźnika current jako identyfikatora
badania. Poszczególne konfiguracje mają własne identyfikatory w JSONL, CSV
i metrykach; zapisujemy także treści i hashe zaufanych instrukcji systemowych.
W named konfiguracjach przygotowanie wiadomości jest wspólne, a tekstowa
predykcja konkretnego artefaktu może zostać ponownie wykorzystana między
profilami, ponieważ oba używają tego samego tekstu. Reguły pozostają osobne.

Konfiguracja `kind: layered` przyjmuje mapę `bundles`: `{}` (bez klasyfikatorów),
tylko Keras, tylko XGBoost albo oba. Qwen niezależny i końcowy są odrębnymi etapami.
Profil `subject_body` nie przekazuje informacji technicznych, `existing_systems`
udostępnia pełną dostępną reprezentację. `kind: multiagent` korzysta z trzech
zdefiniowanych ról. W pojedynczym przypadku przygotowanie wejścia, identyczne
predykcje klasyfikatorów oraz niezależny Qwen dla danego profilu są współdzielone.
Czasy `component_seconds` są sumami rzeczywistych czasów składowych, które
mogły być użyte więcej niż raz; `total_seconds` w przypadku mierzy rzeczywisty
łączny przebieg wszystkich konfiguracji. Eksport zawiera statusy etapów, ich
czasy i techniczne wyniki, bez treści, uzasadnień i fragmentów wiadomości.

### Badanie zatwierdzonego korpusu

Zatwierdzony przez mechanizm audytu katalog z manifest.json można wykorzystać
bez tworzenia EML z tekstu (brak oryginalnych nagłówków pozostaje ograniczeniem,
także w pełnym profilu). Jeżeli jest to dodatkowy profil, we wszystkich operacjach
podaj ten sam `--profile`, np. real_bilingual.

1. W konfiguracji compare_models.py uruchom walidację, wskazując rzeczywisty
   katalog danych i wybrane artefakty:
   `--dataset <katalog> --config <konfiguracja.json> --split validation --limit <liczba-walidacyjnych>`.
2. Na podstawie pełnej walidacji wybierz konfiguracje (mogą pozostać słabe
   modele odniesienia). Zamroź je:
   `--dataset <katalog> --config <wybrane.json> --freeze-from <katalog-raportu-walidacji>`.
3. Końcowy test wykonaj po zamrożeniu:
   `--dataset <katalog> --config <wybrane.json> --split test --frozen <katalog-raportu-walidacji>/frozen.json --limit <liczba-testowych>`.
   Odrębny zatwierdzony zbiór niezależny analogicznie z `--split independent`.

Zamrożenie wymaga pełnej, integralnej walidacji, czystego niezmienionego kodu,
tych samych ustawień, bibliotek, instrukcji, digestu Qwen, hashów danych i
wybranych artefaktów. Każdy klasyfikator musi być obserwowany w udanej analizie
walidacyjnej. Akceptujemy historyczny model A z audytem nakładania albo modele
z tego samego zweryfikowanego podziału treningowego; inny korpus treningowy
wymaga dodatkowej weryfikacji nakładania przed deklaracją niezależności.
Przed odczytem końcowego podziału sprawdzamy zamrożenie i rezerwujemy pojedyncze
wykonanie testu. Przerwania nie uprawniają do cichego powtórzenia tego samego testu.
Minimalny próg jakości ustalono przed badaniem: obie klasy, pełne pokrycie
i komplet wybranych etapów, koszt `FP + 4*FN` mniejszy niż obu naiwnych polityk.
To próg pilotażu, a nie gwarancja produkcyjna; gorsze modele można raportować
jako odniesienie, bez deklarowania ich jako akceptowalnych.

Manifest zawiera po jednym obiekcie JSON na linię: id (unikalny tekst), path
(ścieżka EML względem manifestu lub absolutna), label (0 legalny, 1 atak), opcjonalnie
source, category, campaign, language (en/pl/mixed/other/unknown),
data_origin (real/synthetic/unknown), generation_method, generator i template_id.
Do oddzielnych grup generatywnej AI używamy wyraźnie udokumentowanego
`ai_generated` / `llm_generated` albo `ai_modified` / `llm_modified`.
Nie wnioskujemy o pochodzeniu AI z samej wiadomości. Wykryty język zapisujemy
osobno od deklarowanego, z podstawą przypisania grupy. Identyfikatory są
krótkimi publicznymi etykietami; nie umieszczaj w nich
adresów ani prywatnej treści. Walidacja manifestu następuje przed analizami.
Jeśli w polu generator lub generation_method zadeklarowano generator z rodziny
Qwen, raport i wykresy pokazują liczebność takich przypadków i ograniczenie
niezależności porównania generacji z wykrywaniem przez Qwen.

reports/experiments/<czas-id>/ zawiera run.json, cases.jsonl, cases.csv i summary.json.
Każdy przypadek jest zapisywany od razu. Przy obsłużonym przerwaniu zapisujemy
częściowe podsumowanie i status interrupted; przy twardym zatrzymaniu może
pozostać running. Kolejny przebieg tworzy nowy katalog.
JSONL jest pełnym eksportem technicznym, CSV skróconą tabelą wyników.
run.json zapisuje konfigurację, wersje bibliotek i kodu, stan zmian, sumę różnic,
hash manifestu, kolejność i profile silników, a także metadane lokalnej Ollamy.
Podane niezależne dane nie mają automatycznie potwierdzonego braku nakładania się
z treningiem Keras; o danych pretrainingowych Qwen brak takiej wiedzy.
Rekordy zawierają hashe wejść, rzeczywiste identyfikatory modeli i progi,
hash instrukcji systemowej, czasy i liczby tokenów, bez tekstu, ścieżek EML,
surowej odpowiedzi LLM i pełnych komunikatów wyjątków.
Zgodny digest i wersja przed i po to obserwacja stabilności, nie dowód braku
zmian pomiędzy zapytaniami.

## Metryki

Ostrzeżenie to suspicious lub dangerous. Metryki każdego modelu obejmują tylko
udane analizy, zawsze z pokryciem i licznikami błędów/niedostępności. Błąd pliku
jest odnotowany jako input_error i nie oznacza poprawnej ani błędnej predykcji.
Podajemy Accuracy, Precision, Recall, F1, FPR, FNR, TP/TN/FP/FN, mianowniki,
udział wyników podejrzanych i osobne silne alarmy. ROC-AUC i trapezoidalne PR-AUC
oraz Average Precision są liczone tylko na poprawnych ciągłych wynikach z obu
klas; dla Qwen pozostają null. Liczebność tego podzbioru jest jawna.

Ocena kalibracji zaplanowana we wcześniejszej roadmapie ma charakter opisowy.
`score_calibration` zawiera Brier score (średni kwadrat różnicy między wynikiem
a etykietą 0/1) i ECE (ważoną liczebnością średnią bezwzględnych różnic
między średnim wynikiem w przedziale a obserwowanym udziałem klasy 1).
Stosujemy 10 równych przedziałów [0, 0.1), …, [0.9, 1], bez dobierania ich
na zbiorze końcowym. Niepuste przedziały zawierają zakres, liczebność, średni
wynik i udział klasy 1; raport podaje pokrycie i liczebności obu klas. Brak
wyników liczbowych lub którejkolwiek klasy oznacza null dla obu metryk.
Raportujemy je osobno dla całego zbioru, wspólnego podzbioru i grup.
Stare raporty są odczytywane bez nadpisywania; metryki wylicza się z zapisanych
predykcji. Nie nadajemy sztucznych wyników Qwen, nie kalibrujemy modelu,
nie dobieramy progów ani nie zmieniamy protokołu wyboru modelu. Wynik zależy
od składu próby i liczebności; małe grupy oraz różne częstości klas ograniczają
porównywalność. Nawet niski ECE nie dowodzi wysokiej skuteczności klasyfikacji.

Metryki operacyjne z całego zbioru to m.in. udział poprawnie rozstrzygniętych
przypadków i wykrytych ataków, z niewydanymi werdyktami w mianowniku; błędy
nie są sztucznie oznaczane jako bezpieczne lub niebezpieczne. Oddzielnie
podajemy pełne wykonanie etapów, ograniczone przebiegi, nieodczytane wiadomości,
błędy przygotowania i niedostępność etapów. `groups` zawiera te same metryki
według języka, pochodzenia, AI, metody generowania, kategorii, źródła i kampanii
z jawnie nieznanymi grupami. Małe grupy mają małe mianowniki, a nie obiecany wynik.

Wykresy zapisuje `render_experiment.py` z parametrem
`--report reports/experiments/<id>`. Powstaje nowy katalog `visualizations/<id>`
w istniejącym przebiegu, bez ponownego wywoływania modeli. Otrzymasz specyfikacje
Vega-Lite JSON i statyczne SVG, macierze pomyłek, zestawienia metryk i FPR,
krzywe ROC/PR, rozkłady score, wykres kalibracji z linią odniesienia y=x oraz
wykresy grup języka, pochodzenia, AI, kategorii i wariantów systemowych.
Dodatkowo są tabele metrics.csv i group-metrics.csv z Brier score i ECE.
Brak odpowiedniego wyniku lub mianownika oznacza brak wykresu z przyczyną
w indeksie, nie sztuczną serię zer. Zapis używa lokalnego
[Vega-Altair](https://altair-viz.github.io/user_guide/saving_charts.html)
i [vl-convert](https://github.com/vega/vl-convert/releases/tag/v1.9.0),
wyłącznie z danymi w specyfikacji i bez zewnętrznych zasobów.

W aplikacji wybierz **Tryb badawczy → Wyniki eksperymentów**. Wybierz przebieg
z listy lokalnych raportów, zakres metryk i interesujący podział danych.
Wykresy można zmieniać i pobierać jako SVG lub specyfikację JSON; osobny
przycisk zapisuje wszystkie wykresy i tabele w katalogu raportu. Odczyt
statystyk nie uruchamia modeli. Podsumowanie i pliki wykresów zawierają
oznaczenie demonstracji, danych rozwojowych lub zatwierdzonego odłożonego
podziału, a także informację o integralności i ewentualnych brakach.

Automatyczne sprawdzanie kodu jest skonfigurowane dla Python 3.11 na Linux
i Windows, aby objąć oba warianty limitowania procesu ekstrakcji dokumentów.
Instalacja używa przypiętych plików requirements, a zadania wykonują
`pip check`, Ruff i cały zestaw unittest, bez lokalnej Ollamy, prawdziwego API
reputacji lub dużego korpusu. Test zależności sprawdza również zapisane wersje
pakietów i platformowe markery.
Brak mianownika daje null. Zgodność dotyczy dokładnego werdyktu, wyłącznie gdy
oba modele zakończyły analizę. Nie jest miarą poprawności.

Pole shared_successful przedstawia osobną tabelę metryk na tych samych
wiadomościach, dla których wszystkie silniki zakończyły analizę. Podaje
liczebność obu klas oraz pokrycie wspólnego podzbioru. Metryki indywidualne
nadal pokazują całość udanych analiz danego silnika. Pole engine_errors
odróżnia błędy silnika od odrzucenia pliku (input_errors), a unavailable
obejmuje niedostępność. Błąd nigdy nie jest poprawną ani błędną predykcją.

Czasy silników obejmują pierwsze ładowanie i diagnostykę. Raport podaje pierwszy
czas, średnią i medianę; parsowanie i czas całego żądania są zapisane osobno
dla każdego przypadku. Nie są to porównania wydajności samej sieci neuronowej.

Panel diagnostyki Qwen wyświetla dostępne czasy ładowania, przetwarzania
wejścia i generowania oraz liczniki tokenów z API Ollamy. Jednostki serwera
przeliczamy z nanosekund na sekundy. W przypadku timeoutu bez odpowiedzi
brak pomiarów serwera jest zapisany jako null; obserwujemy czas klienta.
Zachowujemy oddzielne kody braku usługi, braku modelu, komunikacji, timeoutu,
niekompletnej odpowiedzi, JSON-u i walidacji. Adres jest ograniczony do lokalnego
HTTP bez przekierowań. Zob. [dokumentację API](https://docs.ollama.com/api/chat).
