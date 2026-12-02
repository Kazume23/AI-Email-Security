# Historia zmian

## 0.3.0 — prace na gałęzi keras, 2026-12-02

- Bezpieczny dobór modeli, audyt korpusów oraz przygotowanie eksperymentu A/B/C.
- Metryki na wspólnym podzbiorze, diagnostyka Kerasa i wydajności Ollamy.
- Techniczne treningi i próby integracyjne ukończone. Badanie na nowych danych
  pozostaje otwarte z przyczyn metodologicznych, bez aktywacji i tagu wydania.
- Szczegóły w docs/keras-experiment.md i docs/v030-verification.md.

## 0.2.0 — 2026-11-13

- Wytrenowany lokalny model TensorFlow 2.20 / Keras 3.11 i wybór silnika.
- Przygotowanie rzeczywistych danych, grupowany podział i progi z walidacji.
- Metadane modelu, kontrola integralności, raport testowy oraz scenariuszowy.
- Wspólna konfiguracja, CI i testy regresji. Dane użytkownika zachowane.
- Model bazowy nadmiernie alarmuje na nowych legalnych przykładach; opis w docs/setup-v020.md.

## 0.1.0 — 2026-11-12

- Lokalny interfejs Streamlit, wybór EML i pobieranie raportu JSON.
- Odczyt MIME, HTML, nagłówków, linków i metadanych załączników.
- Reguły pomocnicze oraz analiza przez lokalną Ollamę / qwen3:4b.
- Walidacja wyniku, limity wejścia i obsługa błędów bez fałszywego werdyktu.
- Pięć sztucznych przykładów oraz testy automatyczne parsera, klienta i interfejsu.
- Test na rzeczywistym LLM oczekuje na uruchomienie Ollamy i pobranie modelu
  na komputerze użytkownika. Testy klienta używają odpowiedzi zastępczych.
- TensorFlow/Keras i pomiar jakości pozostają kolejnym etapem pracy.
