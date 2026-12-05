# Protokół v0.3.0

Gałąź `keras`. Protokół ustalony przed treningiem B/C.

A to zapisany model 0.2.0. B to Embedding/średnia/Dense na nowych danych.
C to Embedding/Conv1D/maskowane maksimum/Dense na tych samych danych co B.
Ziarna 42, 43, 44, wspólny słownik i długość, limit 20 epok i patience 3.
Długość to najmniejsze 512/1024/2048 obejmujące 95% treningu, inaczej 2048.

Id wariantu A: 20261113T092750Z-ba0ef567, SHA-256 modelu:
35415918d5dd9c298b522a8b487a5ae3fd71366cdfd4c17e1389dd722dcdd344.
Późniejsze treningi tej samej architektury nie zastępują A w badaniu.
Wybór aktywnego modelu aplikacji jest osobną decyzją i nie jest częścią treningu.

Główna metryka FPR ostrzegania. Minimalny recall ustala A na nowej walidacji
ze swoimi zapisanymi progami. Progi B/C dobieramy wyłącznie na walidacji.
Średni FPR musi być niższy niż A, a każdy przebieg spełnia wymagany recall.
Remis preferuje B. Artefakt wybieramy według FPR, następnie recall.
Niepowodzenie kandydatów oznacza pozostawienie A.

Pozostawienie A dotyczy wyboru badawczego zapisanego w selection.json. Aktualna
aplikacja pozostaje przy modelu wskazanym przez użytkownika, niezależnie od wyniku.
Jeśli recall A na nowej walidacji jest niski, samo spełnienie warunku nie dowodzi
wystarczającej ochrony w praktyce.

Nowa walidacja i wspólny test muszą być wolne od dokładnych i bliskich
duplikatów całego starego korpusu. Grupy szablonów nie mogą przecinać podziałów.
Niezależny test wymaga obu klas z niewidzianych źródeł lub kampanii.
Brak takich danych zatrzymuje eksperyment do ustalenia doboru danych.

Przed właściwym treningiem, 2 grudnia 2026, ustalono następujące minimalne
liczebności: 200 nowych grup na klasę w treningu, po 100 grup na klasę
w walidacji, wspólnym teście i teście niezależnym. Zbiór rozwojowy dzielimy
grupowo na 70/15/15. Istniejący trening A może stanowić wspólną część B/C;
jego walidacja i test nie są nowymi danymi. Minima muszą być spełnione
na nowych danych także z kolekcji zawierających obie zweryfikowane klasy.
Niezależna kolekcja musi pochodzić z niewidzianego źródła albo udokumentowanych,
rozłącznych kampanii. Te warunki ograniczają ryzyko uczenia różnic źródeł,
ale nie dowodzą jego wyeliminowania.

Sto niezależnych obserwacji w klasie daje przy proporcji bliskiej 0,5
około +/- 9,6 punktu procentowego w przedziale Wilsona 95%; jest to minimum
do pilotażowego porównania, nie próba wystarczająca do potwierdzenia małych
różnic lub jakości produkcyjnej. Wszystkie rekordy historyczne, również
odrzucone oraz niejednoznaczne, uczestniczą w grupowaniu przed filtrowaniem.
Znane identyfikatory kampanii łączymy z grupami bliskich duplikatów.
Kryteria są ustalone przed treningiem i nie będą łagodzone dla uzyskanego wyniku.

Raporty: precision, recall, FPR, F1, liczby pomyłek, pokrycie, odrzucenia,
przycięcia i czas. FPR/recall z przedziałami Wilsona 95%. Podział według źródła
i kategorii. Końcowy test dopiero po zamrożeniu wyboru, bez ponownego strojenia.
Znane osiem scenariuszy to diagnostyka rozwojowa.
Raport zawiera także wyniki dla jednego przedstawiciela każdej grupy,
wybranego przed oceną na podstawie najmniejszego hasha tekstu. Przedziały
Wilson dla poszczególnych wiadomości mają charakter opisowy, gdy obserwacje
są zależne; analiza przedstawicieli pomaga ograniczyć ten problem.

Maskowanie Conv1D wyklucza wszystkie okna dotykające paddingu. Brak poprawnego
okna daje wektor zerowy. Testy obejmują zmianę długości paddingu i zapis modelu.
Limit pliku, limit danych JSON 16000 znaków i limit tokenów są odrębne.

Wnioski o wpływie źródła wymagają tabeli źródło/klasa i wyników na źródłach
niewidzianych. Sama wysoka korelacja nie stanowi dowodu mechanizmu błędu.
