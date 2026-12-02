# Analiza techniczna

Parser odczytuje dodatkowe nagłówki SMTP oraz ich liczebności. Wielokrotne `Received` zachowujemy jako pojedyncze pole tekstowe z oddzielonymi wpisami. Dane pochodzą z przekazanej wiadomości; nie dowodzą autentyczności. Brak nagłówków i danych o załącznikach przy wklejeniu tekstu jest jawnie oznaczany jako niedostępność, a nie sygnał ataku.

Sygnały mają identyfikator, kategorię, opis, źródło i ograniczenie. Obecne niespójności adresów i domen, niejednoznaczne nagłówki oraz ryzykowne rozszerzenia mają charakter obserwacji. Stary `rule_signals` zawiera nadal opisy w postaci tekstowej, a nowe pole `technical` udostępnia strukturę. Analiza nie wykonuje żądań sieciowych ani plików.
