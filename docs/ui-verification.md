# Interfejs panelu analizy — weryfikacja przebudowy

Wdrożenie na głównej gałęzi `master`, po wcześniejszym scaleniu `keras` przez
PR #1. Nie zmieniono parsera EML, progów, architektury modeli, danych, formatu
raportów ani aktywnych artefaktów. README pozostaje pusty.

## Organizacja panelu

- `app.py`: nawigacja między analizą, trybem badawczym i wynikami eksperymentów;
  zakładki badawcze, wejście EML/tekst/pakiet, ustawienia w panelu bocznym.
- `.streamlit/config.toml`: szeroki ciemny panel, natywny motyw Streamlit bez
  selektorów wewnętrznego DOM. Natywne kolumny dostosowują się do szerokości.
- `ui_results.py`: końcowy werdykt i ryzyko, ograniczony podgląd obserwacji,
  zalecenie, kompletność i niezależne karty. Szczegóły, techniczne sekcje,
  diagnostyka, wpływ fragmentów, ograniczenia i pełny JSON są zwinięte.
- `ui_progress.py`: aktualny etap i podsumowanie faktycznych operacji, w tym
  grupowanie ładowania/klasyfikacji. Po zakończeniu pełna lista zdarzeń jest
  zwinięta, a czas całkowity to pomiar od początku do końca, nie suma podetapów.
- `ui_research.py`: istniejące raporty z osobnymi zakładkami przeglądu, grup,
  przypadków i wykresów oraz dostępem do eksportów.
- `ui_workflow.py`: sprawdzenie dostępności, odczyt pochodzenia artefaktów
  i stan wyników dla bieżącej wiadomości.

Najpierw wyświetlamy werdykt i karty, potem zwinięty przebieg i formularz,
a na koniec szczegóły. Porównanie niezależnych modeli nadal nie ma wspólnego
werdyktu. `safe` jest wyświetlane jako „Nie wykryto zagrożeń”; wartość
`safe` w raporcie pozostaje bez zmian. Wynik liczbowy nie jest przedstawiany
jako prawdopodobieństwo. Historyczne i rozwojowe modele mają odrębne oznaczenia.
Podgląd tekstu nie modyfikuje pełnego uzasadnienia ani JSON.

Statusy silników są ostatnim zaobserwowanym wynikiem analizy bądź świadomego
sprawdzenia. Qwen: lokalna odpowiedź Ollamy i obecność modelu; Keras/XGBoost:
próba wczytania i weryfikacji artefaktu. Przed sprawdzeniem stan jest
niepotwierdzony. Nie uruchamiamy klasyfikacji w celu wyświetlenia statusów.

Odpowiedzi Qwen bywają angielskie, ponieważ instrukcja w `qwen_prompts.py`
wymaga języka polskiego, natomiast walidacja w `ollama_client.py` sprawdza
strukturę, typy i ograniczenia tekstu, nie język. Panel wykorzystuje istniejący
detektor języka dla uzasadnienia i zalecenia; przy wykryciu EN lub tekstu
mieszanego informuje o ograniczeniu. Nie tłumaczy, nie tworzy zastępczego
uzasadnienia i nie uruchamia ponownie Qwen. Rozpoznanie języka jest szacunkiem.

## Stan sesji

Wyniki są pamiętane osobno dla używanego widoku i bieżącej konfiguracji
analizy tej samej wiadomości. Wyjście do statystyk lub przełączenie zakładki
nie uruchamia analizy, a powrót przywraca pasujący raport oraz przebieg.
Zmiana pliku, treści lub ustawień unieważnia nieaktualny wynik. Wczytane
pliki zachowujemy wyłącznie w bieżącej sesji i granicach limitów; zachowany
wybór można usunąć. Pobrania nie wywołują ponownego przebiegu aplikacji.
Analiza wpływu fragmentów pozostaje jawnie uruchamianą, dodatkową operacją.

## Wyniki weryfikacji

- Pełny lokalny zestaw: 164/164 testów; `ruff check`, `ruff format --check`
  i `pip check` poprawne. Testy obejmują trzy typy wejścia, sukces, częściową
  awarię, brak końcowej decyzji, diagnostykę, pakiet, statystyki, zachowanie
  stanu i niezmienność raportu przy interakcjach. Testy jednostkowe używają
  neutralnych danych technicznych i atrap, nie są pomiarem skuteczności.
- Odizolowana przeglądarka Chrome, kontrolowane neutralne wyniki techniczne:
  sprawdzono stan początkowy, widoczny postęp, pełny sukces, częściową awarię,
  tryb badawczy oraz szerokość 760 px. Sprawdzono rzeczywisty render motywu,
  układ kolumn i przywracanie wiadomości. Skorygowano widoczność panelu
  postępu podczas analizy; po zakończeniu pozostaje zwinięty. Zrzuty są
  lokalnymi materiałami weryfikacyjnymi z atrapami, nie wynikami modeli.
- Rzeczywista próba przez interfejs na neutralnym tekście: Keras zakończył
  analizę, niezależny Qwen i końcowy Qwen odpowiedzieli. XGBoost nie miał
  wskazanego artefaktu, więc raport otrzymał status `limited`, zgodnie z
  oczekiwaniem. Cały przebieg 41,01 s (jedna próba, nie benchmark).
- Osobno wybrano artefakt `20261205T172016Z-9a579aa3`; rzeczywista analiza
  Keras zakończyła się z wynikiem liczbowym i profilem `development_bilingual`.
  Nie przełączono aktywnego modelu. Rzeczywistej inferencji XGBoost nie
  przeprowadzono; jego ścieżki są sprawdzone testami technicznymi.
- Porównano SHA-256 12 lokalnych plików modeli i wskaźników oraz manifestu
  danych rozwojowych przed i po przebudowie: bez zmian.

Uruchomienie: w PyCharm uruchom `run_demo.py`. Jeśli starszy serwer Streamlit
już działa, zatrzymaj go i uruchom ponownie, aby wczytać nowy motyw.
