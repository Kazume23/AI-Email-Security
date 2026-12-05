# Stan wdrożenia po rozbudowie v0.3.0 — 4 grudnia 2026

Gałąź `keras`, punkt odniesienia `2c8dae953b037f392470b20fe3f2e74486dd2564`.
Mechanizmy aplikacyjne i badawcze zostały wdrożone. **Nie są spełnione warunki
wydania 1.0.0**, ponieważ brak zatwierdzonego korpusu oraz wyników niezależnej
ewaluacji nowych modeli. Nie zmieniano wersji wydania, tagów ani gałęzi master.

## Zakres techniczny i stan dowodów

| Obszar | Stan |
| --- | --- |
| Wejście EML, tekst, pakiet | Wspólny parser i kontrakt wiadomości, izolacja błędów, limity 5 MB/pliku, 10 plików, 15 MB łącznie. |
| EN i PL | Zachowanie Unicode, lokalna detekcja języka z niepewnością, Qwen analizuje w obu językach, odpowiedzi PL. Nie potwierdzono jakości tekstowych klasyfikatorów dla PL. |
| Nagłówki, linki, załączniki | Strukturalne obserwacje, deklaracje SPF/DKIM/DMARC bez niezależnej weryfikacji, lokalna analiza URL, ograniczone TXT/CSV/PDF/DOCX. Brak wykonywania plików, odwiedzania linków i skanowania malware. |
| Reputacja | Opcjonalne Google Safe Browsing, wyłącznie prefiksy hashy domen po zgodzie. Testy z atrapami; nie wykonywano rzeczywistego zapytania bez klucza. |
| Keras A/B/C | Zachowany A, walidowany trening average i Conv1D dla ziaren 42/43/44, wspólny słownik oraz zamrożenie progów i wyboru na walidacji. Brak właściwego treningu B/C. |
| XGBoost | Tekstowy TF-IDF, trening na tych samych zatwierdzonych podziałach, ograniczony dobór parametrów, natywny format modelu i JSON wektoryzatora. Zapis/odczyt sprawdzony na technicznych danych testowych; brak właściwego artefaktu badawczego. Wariant metadanych wymaga odpowiednich danych. |
| Qwen | Niezależny analizator, wieloetykietowe kategorie, osobny końcowy decydent; walidacja JSON i odrzucanie niepoprawnych odpowiedzi. |
| System warstwowy i role | Kolejno reguły, Keras, XGBoost, niezależny Qwen i odrębna końcowa decyzja. Zachowanie wcześniejszych wyników po awarii. Osobny eksperyment trzech ról bez narzędzi wykonawczych. |
| Streamlit | Tryb użytkownika i badawczy, wszystkie wejścia, wybór artefaktów, stan rzeczywistych etapów, diagnostyka i eksport. |
| Badania | Nazwane konfiguracje i ablacje, wspólne przygotowanie wiadomości i predykcje, zamrożenie po pełnej walidacji zatwierdzonego korpusu. Metryki warunkowe i operacyjne, podziały PL/EN, pochodzenie, AI, źródło, kampania, kategoria. |
| Wykresy | SVG i Vega-Lite JSON lokalnie, metryki CSV, widok badań. Brak wykresu przy braku danych; demonstracje jawnie oznaczone. |
| Prywatność | Zwykła analiza nie zapisuje historii; logi techniczne domyślnie wyłączone. Jawny eksport użytkownika oraz techniczne raporty eksperymentów. |

Opis szczegółowy: [porównania i interfejs](comparison.md),
[analiza techniczna](technical-analysis.md), [Keras](keras-experiment.md),
[XGBoost](xgboost-experiment.md) i [audyt danych](data-audit-v030.md).

## Dane i modele

Na końcu iteracji w lokalnych `data/manifest.json` i `data/v030/manifest.json`
nie ma statusu zatwierdzenia pod aktualny protokół. Nie znaleziono nowego
zakwalifikowanego rzeczywistego korpusu EN/PL. Zebrany wcześniej rekord Zenodo
obejmuje 2000 tekstów, z których 1900 jest syntetycznych (52 rodziny szablonów),
a pozostałe 100 ma deklarowane mieszane pochodzenie e-mail/SMS; nie spełnia
kryteriów właściwego badania. Nie obniżono wymagań, nie generowano nowych
wiadomości atakujących i nie wykonywano treningu na odrzuconych zbiorach.

Zachowane identyfikatory i sumy SHA-256:

- `models/current.json`: `290b94e6b8672dcf2b9248576f7bc996c296a47d58745cc35a716734afa048e3`.
- Historyczny model A `20261113T092750Z-ba0ef567`:
  `35415918d5dd9c298b522a8b487a5ae3fd71366cdfd4c17e1389dd722dcdd344`.
- Aktualny istniejący model Keras `20261124T154313Z-2a9af622`:
  `519fde2d170870c049b0e6270d51d65168c70f93a6c98711fee6e328fc4e4b19`.

Nie nadpisano żadnego istniejącego modelu ani aktywnego wskaźnika. Testy
treningu i serializacji tworzą wyłącznie tymczasowe techniczne artefakty na
neutralnych przykładach testowych. Nie występuje lokalny katalog
`models/xgboost` z rzeczywiście wytrenowanym artefaktem użytkownika.
W aplikacji ten silnik zwraca niedostępność, a nie sztuczną ocenę.

## Rzeczywista próba demonstracyjna

4 grudnia uruchomiono istniejące modele bez treningu na dwóch przykładach
projektowych, `demo-safe` (0) i `demo-attachment` (1). Są to dane demonstracyjne,
po jednym przypadku każdej klasy, nie zbiór niezależny. Nie wolno przedstawiać
poniższych wyników jako dowodu wysokiej skuteczności.

Raport: `reports/experiments/20261204T011405Z-0be6496b`, czysty commit
`a739361c1944324f37cc2aabf772c912ddc584b4`, Ollama 0.40.19, Qwen `qwen3:4b`,
Q4_K_M, digest `359d7dd4bcdab3d86b87d73ac27966f4dbb9f5efdfcc75d34a8764a09474fae7`.
Obserwowane digest i wersja Ollamy przed i po są zgodne.

| Konfiguracja | Legalna | Załącznik | FP / FN | Średni czas składowych |
| --- | --- | --- | --- | ---: |
| Keras A | dangerous | dangerous | 1 / 0 | 2,757 s |
| Qwen, temat i treść | safe | suspicious | 0 / 0 | 18,192 s |
| Qwen, pełna reprezentacja | safe | suspicious | 0 / 0 | 19,283 s |
| Warstwowy wariant Keras A + Qwen | safe | dangerous | 0 / 0 | 45,470 s |
| Trzy role Qwen | safe | suspicious | 0 / 0 | 58,961 s |

Wszystkie konfiguracje zakończyły obie analizy. XGBoost był celowo pominięty
w tym wariancie badawczym, nie ma jego predykcji. Keras A zwrócił dla wiadomości
legalnej 0,752597, dla drugiego przypadku 0,704725. Ponownie widać fałszywy alarm
historycznego modelu. Różnice werdyktów Qwen w wariantach nie dowodzą przewagi
żadnej metody na większym zbiorze. Czasy składowych uwzględniają wspólne
predykcje używane przez różne konfiguracje; osobne rzeczywiste czasy całych
przypadków wyniosły 121,245 s i 123,091 s.

Integralność trzech podstawowych plików raportu sprawdzono przy ponownym
odczycie. Zapisano 11 poprawnie wyrenderowanych SVG i ich specyfikacje,
`metrics.csv` i `group-metrics.csv` w katalogu
`visualizations/20261204T011954Z-37df9d43` tego raportu. Wykres AI nie powstał:
brak udokumentowanego pochodzenia generatywnego tych przykładów. Pliki lokalnych
raportów pozostają ignorowane przez Git.

### Polski tekst i pełna aplikacja

Osobny rzeczywisty test neutralnej polskiej notatki projektowej: język
`pl`, Keras `20261124T154313Z-2a9af622` zwrócił dangerous (0,8774735) z
`language_scope=limited`. XGBoost zwrócił `xgboost_model_unavailable`, bez
score i werdyktu. Niezależny i końcowy Qwen zwróciły safe; status całego
przebiegu `limited`, czas 36,856 s. Brakujący silnik jest widoczny.
Nie jest to miara jakości na PL; nie zapisano prywatnej wiadomości na dysku.

Serwer Streamlit uruchomiono lokalnie w trybie headless do sprawdzenia
`/_stcore/health`: odpowiedź `ok`. Testy interfejsu wykonano przez AppTest,
bez sterowania ekranem. Uruchomione wyłącznie na potrzeby sprawdzenia usługi
Ollama i Streamlit zostały zatrzymane po testach.

## Weryfikacja kodu

Pełny zestaw na commicie a739361: 133 testy, wszystkie poprawne (32,763 s).
`ruff check .`, `ruff format --check .` (87 plików) i `pip check` poprawne.
Po poprawce dotyczącej deklaracji generatora Qwen (86d45e9) ponownie
sprawdzono integrację raportów, metryki, wykresy i protokół (14 testów), a
następnie cały zestaw: 133/133 poprawne w 33,868 s, globalny Ruff i pip check
również poprawne. Raport z rzeczywistej demonstracji pozostaje czytelny
i przechodzi weryfikację sum kontrolnych (2 przypadki).
Testy obejmują techniczne przypadki wymagane w planie, w tym rzeczywistą serializację
technicznych modeli i lokalny odczyt dokumentów oraz atrapy usług.
Testy granic prompt injection sprawdzają separację niezaufanych danych,
a nie gwarancję odporności LLM.

GitHub Actions: workflow [Python checks](https://github.com/Kazume23/AI-Email-Security/actions/workflows/tests.yml)
jest aktywny. Potwierdzono sukces
[47241335691](https://github.com/Kazume23/AI-Email-Security/actions/runs/47241335691)
dla eecef6e oraz wcześniejszych przebiegów. Pierwsze uruchomienie macierzy
[47242784758](https://github.com/Kazume23/AI-Email-Security/actions/runs/47242784758)
dla a739361 zakończyło się sukcesem Linux i błędem odczytu artefaktu XGBoost
na Windows: skrócona ścieżka katalogu tymczasowego nie była sprowadzana do
tej samej postaci co ścieżka pliku. Znormalizowano obie ścieżki bez zmiany
ograniczeń plików, dodano regresję z równoważną niekanoniczną ścieżką i
zaktualizowano checkout/setup-python do v6 (Node 24) w ef581be.
Po poprawce pełny lokalny zestaw: 133/133 poprawne w 32,368 s;
globalny Ruff poprawny. Ponowne sprawdzenie CI na obu platformach:
[47243797719](https://github.com/Kazume23/AI-Email-Security/actions/runs/47243797719),
zakończone sukcesem dla ef581be. Potwierdzono z logów 133/133 testów na
Windows (42,024 s) i 133/133 na Ubuntu (30,814 s), a także udaną
instalację zależności, pip check oraz oba sprawdzenia Ruff na obu systemach.

## Uruchamianie w PyCharm

1. Wybierz branch `keras`, interpreter projektu z `venv` i zainstaluj
   zależności z requirements-ml.txt (requirements-dev.txt obejmuje również
   testy). Uruchom normalnie aplikację Ollama z lokalnym `qwen3:4b`.
2. Otwórz `run_demo.py`, kliknij Run. Domyślna strona to pełna analiza
   użytkownika. Wybierz plik EML, wklej tekst lub wskaż kilka EML, kliknij
   „Analizuj”. W trybie badawczym wybierasz model/artefakt lub wariant.
3. Demonstracja porównań: Run → Edit Configurations dla `compare_models.py`,
   pole Parameters:

   ```text
   --manifest samples/comparison.jsonl --dataset-kind demonstration --config samples/research-config.json --limit 2
   ```

   Możesz wskazać 1 zamiast 2, jeśli chcesz krótszą próbę. Wieloagentowy wariant
   jest osobnym eksperymentem i ma koszt kilku wywołań Qwen.
   W aplikacji: Tryb badawczy → Wyniki eksperymentów. Zapis wykresów także
   przez `render_experiment.py --report <katalog-raportu>`.

4. Trening dopiero po doborze danych. Audyt: `prepare_experiment.py`
   z `--candidates <manifest-źródeł>`. Opcja `--prepare` tworzy podziały
   tylko po spełnieniu zatwierdzonych warunków. Dla pozostałych profili użyj
   `prepare_corpus.py --profile <profil> --candidates <manifest> --prepare`.
5. Po pojawieniu się zatwierdzonego katalogu w konfiguracji Run dla
   `train_model.py` ustaw Parameters:

   ```text
   --dataset <zatwierdzony-katalog> --architecture abc
   ```

   ABC trenuje B/C dla ziaren 42, 43 i 44; nie trenuje A. W przypadku jednej
   prerejestrowanej architektury np. `--architecture conv1d --seed 42`.
   Dodatkowe profile wymagają `--profile <profil>` i jednej architektury.
   Uruchomienie skryptu bez parametrów jest błędem argumentów, nie awarią TF.
6. `train_xgboost.py --dataset <zatwierdzony-katalog> --seed 42`, z tym samym
   profilem tam, gdzie dotyczy. Ewaluacja po zamrożeniu:
   `evaluate_model.py --experiment <raport-treningu> --dataset <katalog>`
   oraz `evaluate_xgboost.py --experiment <raport-treningu> --dataset <katalog>`.
   Dodatkowy profil podaj również w ewaluacji. Nie trenuj na historycznych
   niezatwierdzonych manifestach. Proces walidacji i zamrożonego porównania
   systemów opisano w [comparison.md](comparison.md).

## Historia logicznych zmian tej iteracji

| Etap | Commity |
| --- | --- |
| Integralność i wejście | 7ad95db walidacja, 89d405e współdzielenie, 67c0c1d wklejanie, 7cdeddc pakiet, 89cec6a języki |
| Dane i Keras | e54c85a audyt, 06913c7 profile, 9d342e1 podziały, 40ed8f6 trening i ewaluacja |
| XGBoost | 6e6e319 TF-IDF, 5131a71 trening, 165d3f7 adapter, 1102bc4 serializacja i zgodność |
| Techniczne obserwacje | 6650f00 nagłówki, b100711 autentykacja, d8c0901 URL, cbd6c58 reputacja, 6081f09 metadane, 358030a ekstrakcja |
| Qwen i warstwy | a3a7111 kategorie, d1d0bee przebieg, 8d82624 decyzja, 2f77407 częściowe błędy, c3b5f85 role, 8c8740b testy |
| Aplikacja | 2b99e16 tryby, 15bad24 postęp, ecb09c9 pakiet i eksport, 646d48e prywatność |
| Badania i wykresy | e7af354 konfiguracje, c69895d warstwy i zamrożenie, a5e8ed5 metryki, 23deff8 wykresy, eecef6e widok badań |
| Bezpieczeństwo i regresja | 30a8d7a niezaufane dane, 002499e limity i prywatność, b6bcb63 pełne przebiegi, a739361 CI, 86d45e9 ograniczenie generatora, ef581be normalizacja ścieżek Windows |
| Raport | 561b276 stan wdrożenia i ograniczenia; kolejna zmiana dokumentacyjna zapisuje wynik weryfikacji CI |

Każda powyższa zmiana otrzymała oddzielny sprawdzony commit. README nadal
ma 0 bajtów. Wykorzystano dodatkowe biblioteki offline do języka i domen,
statycznego odczytu dokumentów, XGBoost oraz lokalnych wykresów; dobór wersji
jest zapisany w requirements. Nie dodano wtyczki, hostingu, automatycznego
uczenia z poczty użytkownika, zewnętrznego LLM ani niewymaganych technologii.

## Pozostaje do wykonania

1. Pozyskać i metodologicznie zatwierdzić rzeczywiste niezależne źródła EN/PL
   oraz osobne, udokumentowane źródła syntetyczne. Bez zmiany istniejących minimów.
2. Wytrenować B/C i XGBoost na zatwierdzonym podziale, zamrozić wybór i wykonać
   właściwą ewaluację z odłożonym testem i niezależnym źródłem.
3. Porównać wszystkie konfiguracje na zatwierdzonych danych, osobno według
   języków, pochodzenia i kategorii, zbadać rzeczywiste fałszywe alarmy oraz
   koszt wariantów. Minimum pilotażu ustalono przed badaniem: obie klasy,
   pełne pokrycie i komplet etapów oraz koszt FP + 4*FN niższy niż w obu
   naiwnych politykach. Sam wynik demonstracji tego nie udowadnia.
4. Dopiero po wynikach i jawnej decyzji użytkownika świadomie wskazać nowy
   aktywny model i rozważyć wydanie 1.0.0.

Nie dokonano właściwych badań niezależnych ani końcowego wydania z powodu
braku zaakceptowanych danych. Zapisane lokalne wyniki są dowodem działania
prototypu, a nie potwierdzeniem skuteczności końcowej.

## Uzupełnienie roadmapy — 5 grudnia 2026

Ocena kalibracji zaplanowana w v0.5 jest dostępna w raportach Keras i XGBoost,
porównaniach modeli, metrykach grupowych oraz widoku badawczym. Brier score,
ECE i wykres zgodności średniego wyniku z udziałem klasy 1 są opisowe; nie
zmieniają modelu, doboru progów ani zamrożonego protokołu. Nie wyliczamy ich
dla Qwen bez wyniku liczbowego. Odczyt istniejącego raportu demonstracyjnego
z 4 grudnia zweryfikował jego sumy kontrolne i wygenerował wykres SVG oraz
tabelę CSV w pamięci, bez nadpisania raportu. Pełne testy lokalne: 138/138
poprawnych, Ruff i `pip check` poprawne.

Kolejność dalszych prac nie zmienia się: zatwierdzenie źródeł i podziałów
EN/PL oraz osobnych danych syntetycznych, trening B/C (ziarna 42–44) i XGBoost,
zamrożenie wyboru, niezależne badania modeli i wariantów systemowych wraz z
analizą technicznych metadanych oraz wpływu pochodzenia AI. Dopiero na podstawie
udokumentowanych wyników walidacji można planować poprawki jakościowe. Wyniki
zamrożonego testu nie służą do strojenia; kolejna wersja badawcza wymaga odrębnej
oceny. Zależne od dostępu zewnętrzna weryfikacja reputacji i rozszerzony wariant
XGBoost z metadanymi pozostają warunkowe. Nie ma zatwierdzonego nowego korpusu,
nowego aktywnego modelu ani wydania 1.0.0.

## Nowe dane kandydackie — 5 grudnia 2026

Pozyskano oryginalne wydanie PhishPLENS (CC BY 4.0), zweryfikowano sumę
kontrolną, zgodność 755 plików i etykiet oraz przygotowano lokalne rekordy
PL/EN. Audyt grupowy względem danych historycznych pozostawił 433 unikalne
rzeczywiste wiadomości obu klas. Spam i autorskie legalne kontrole są
oddzielone. Pełny [audyt danych](data-audit-v030.md)
podaje rzeczywiste liczebności i ścieżki lokalne. Jest to nowy materiał
kandydacki, nie zatwierdzony podział: nie spełnia minimów liczby grup,
szczególnie legalnych. Wciąż nie ma podstawy do właściwego treningu B/C
i XGBoost ani końcowej oceny na niezależnym korpusie.

## Zbiór rozwojowy — 5 grudnia 2026

Uzupełniono klasę legalną poprzez Panza, wybraną część MeAJOR i osobno oznaczone
dane syntetyczne PL. Dostępny jest [gotowy podział rozwojowy](development-data.md)
PL/EN: 4314 przykładów treningowych i 111 walidacyjnych, bez podziału końcowego.
Oba skrypty treningowe obsługują `--development` i zapisują odrębne artefakty,
których nie można potraktować jako zamrożonego wyboru badawczego. Nie zmieniono
formalnych warunków A/B/C ani dodatkowych profili. Nie aktywowano nowego modelu.
