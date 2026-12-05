# Weryfikacja v0.3.0 — 2 grudnia 2026

## Zakres

Wykonano infrastrukturę, audyt, techniczne treningi oraz próby z lokalnymi
modelami. Nie wykonano właściwego eksperymentu B/C, ponieważ nie ma
zatwierdzonego nowego korpusu (zob. [audyt danych](data-audit-v030.md)).
Żaden eksperymentalny model nie został aktywowany.

## Artefakty Keras

Oryginalne A to 20261113T092750Z-ba0ef567, utworzone przy commicie 61c9d95.
Model udokumentowany podczas poprzedniej integracji, 20261117T125028Z-50b0fd0c,
pochodzi z późniejszego przebiegu. Na początku tej iteracji current.json
wskazywał 20261124T154313Z-2a9af622 (commit a2c5962), również osobny artefakt.
Sumy SHA-256 całych plików są różne. Po sprawdzeniu czterech kompletnych
archiwów .keras stwierdzono identyczny hash elementu model.weights.h5:
4f2df4c458d5d00df7621342e99ccbc5a6e989be9ce27d4001aacdfcc3157b06.
Nie jest to założenie o identyczności wynikające tylko z architektury.
Do zamrożonego eksperymentu przypięto oryginalny artefakt A.

SHA-256 aktywnych plików sprawdzone przed i po pracach:

- current.json: 290b94e6b8672dcf2b9248576f7bc996c296a47d58745cc35a716734afa048e3
- aktywny model.keras: 519fde2d170870c049b0e6270d51d65168c70f93a6c98711fee6e328fc4e4b19
- historyczne A model.keras: 35415918d5dd9c298b522a8b487a5ae3fd71366cdfd4c17e1389dd722dcdd344

## Diagnostyka rzeczywistych artefaktów na przykładach rozwojowych

Przebieg reports/keras-diagnostics/20261202T161749Z-fac12100.
Wspólne wyniki A i aktywnego modelu na 10 sztucznych przykładach (8 scenariuszy
oraz dwa EML): TP=5, TN=0, FP=5, FN=0; pokrycie 100%, brak przycięcia i błędów
analizy. Średni wynik modelu dla pięciu legalnych przykładów: 0.89170,
dla pięciu oznaczonych zagrożeń: 0.81034. To nie jest niezależny test jakości.

| Przykład | Wynik Keras | Werdykt | Użyte / pominięte tokeny | OOV |
| --- | ---: | --- | --- | ---: |
| safe.eml | 0.752597 | dangerous | 28 / 0 | 1 |
| attachment.eml | 0.704725 | dangerous | 28 / 0 | 1 |

Oba modele mają zapisane progi 0.24551 i 0.36028. Dla tej pary brak przycięcia
i identyczna liczba OOV nie wspierają wyjaśnienia różnicy samą długością lub
nierozpoznanym słownictwem. Uporządkowanie wyników wyklucza naprawę obu
klasyfikacji wyłącznie przez zmianę progu. Rozdzielenie źródeł według klasy
w historycznych danych jest prawdopodobnym czynnikiem wymagającym badania;
nie potwierdzono mechanizmu przyczynowego.

## Qwen — dwie ograniczone próby

W pierwszym przebiegu 20261202T160946Z-d4c88374 Ollama była niedostępna.
Obie analizy Keras zakończyły się poprawnie technicznie, obie Qwen miały
ollama_unavailable; wspólny podzbiór był pusty, a metryki jakości Qwen null.

Po chwilowym uruchomieniu już zainstalowanej usługi lokalnej wykonano
20261202T161250Z-0a9b3bc4. Ollama 0.40.19, qwen3:4b Q4_K_M,
digest 359d7dd4bcdab3d86b87d73ac27966f4dbb9f5efdfcc75d34a8764a09474fae7;
zgodny przed i po. Kontekst 16384, generowanie maks. 1800, temperatura 0,
think=false, timeout 180 s — bez zmian parametrów jakości.

| EML | Qwen | Ładowanie (s) | Wejście (s) | Generowanie (s) | Klient (s) |
| --- | --- | ---: | ---: | ---: | ---: |
| safe.eml | safe | 30.029 | 41.198 | 16.327 | 87.582 |
| attachment.eml | dangerous | 0.008 | 0.375 | 36.390 | 36.809 |

W pierwszym przypadku zarejestrowano 256 tokenów promptu i 238 generowanych;
w drugim 291 i 524, z czego 143 tokeny promptu były w cache. Oba odpowiedziały
done=true/done_reason=stop. Na dwóch wspólnych udanych analizach zgodność
werdyktów 1/2; Keras FP=1, Qwen FP=0. Tak mały test nie mierzy skuteczności.

Log startu wskazuje RTX 3050 Ti Laptop GPU z 4 GiB VRAM oraz przeniesienie
16 z 37 warstw do GPU. Snapshot po analizie podawał 2368995327 bajtów VRAM
i 5392228678 bajtów całego załadowanego modelu. Różnica pomiędzy zimnym
i rozgrzanym przebiegiem oraz częściowe użycie GPU są obserwacjami
wydajnościowymi. Nie odtworzono wcześniejszego timeoutu 180 s, dlatego
nie ustalono jednoznacznej przyczyny tamtej awarii. Nie zwiększano timeoutu.
Chwilowo uruchomiony proces lokalnej Ollamy zatrzymano po próbie.

## Zmiany i testy

- prepare_experiment.py, build_corpus.py, prepare_data.py, audit_candidate.py:
  kontrola pochodzenia, licencji, hashy, konfliktów, grup i podziałów.
- train_model.py, evaluate_model.py, model_layers.py, keras_client.py:
  konfiguracja obu architektur, niezmienne modele, wybór na walidacji, zamrożenie
  i odłożona ewaluacja. Stare publiczne raporty zachowują pola.
- evaluation.py, experiment_metrics.py, keras_evaluation.py, keras_diagnostics.py,
  evaluate_scenarios.py: wspólne metryki, dokładne tokeny, OOV, zależności błędów
  od długości i kategorii, przedziały Wilsona z dodatkowym raportem grup.
- comparison.py, analyzer.py, experiments.py, compare_models.py, ollama_client.py:
  jedno parsowanie, niezależne wyniki, wspólny podzbiór, pochodzenie eksperymentu,
  dodatkowy profil tekstowy i osobne kody błędów, bez łącznego werdyktu.
- app.py, config.toml, tests/ i GitHub Actions: zachowany interfejs, rzeczywiste
  identyfikatory, raporty i panel diagnostyki obu silników; kontrola całego kodu.

Zestaw testowy rzeczywiście trenuje dwa małe modele po jednej epoce oraz drugi
pełny techniczny przebieg sześciu modeli (dwie architektury, trzy ziarna).
Na fikcyjnych kategoriach tekstowych sprawdzono zapis/odczyt, wspólny słownik,
wybór walidacyjny, zamrożenie i odczyt testu dopiero później. Wszystko odbyło
się w katalogach tymczasowych. Wyniki tych treningów nie mają znaczenia
badawczego i nie zostały użyte w aplikacji.

Końcowa weryfikacja kodu: 51 testów unittest, wszystkie zaliczone (m.in.
ręcznie przygotowane techniczne dane przechodzą zapis manifestu, weryfikację
hashy i kontrolę podziałów; przed odczytem końcowego testu ładowane są wszystkie
siedem zweryfikowanych artefaktów). Ruff check . oraz Ruff format --check .
przeszły bez błędów; 40 plików Python ma zgodny format. Komunikaty ostrzegawcze
TensorFlow/Keras i Streamlit nie były niepowodzeniami testów.
Ponownie sprawdzone SHA-256 reviewed.csv, train.jsonl, validation.jsonl i
test.jsonl historycznego korpusu zgadzają się z manifestem A.

Spójne etapy kodu:

- 7cac357 — zachowanie aktywnego modelu i wybór artefaktów;
- 9effa33 — audyt i zatwierdzanie korpusów;
- 01bf067 — trening A/B/C i zamrożenie;
- 46fb73f — diagnostyka Ollamy i kody błędów;
- 0f5094f — wspólne metryki oraz pochodzenie eksperymentu;
- b67cd91 — kontrola grup i artefaktów przed otwarciem testu;
- 1e5ad2b — interfejs, diagnostyka i pełna kontrola CI.

Kolejny krok: pozyskać zweryfikowaną anglojęzyczną kolekcję legalnych i
phishingowych wiadomości, spełniającą minimalne liczebności i podział
źródeł/kampanii. Wtedy uruchomić właściwy trening i zamrożoną ewaluację
zgodnie z protokołem. Nie ma podstawy do promowania nowego modelu.
README pozostaje pusty, dane, modele oraz prywatne raporty pozostają lokalne.
