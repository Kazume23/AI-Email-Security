# Analiza techniczna

Parser odczytuje dodatkowe nagłówki SMTP oraz ich liczebności. Wielokrotne `Received` zachowujemy jako pojedyncze pole tekstowe z oddzielonymi wpisami. Dane pochodzą z przekazanej wiadomości; nie dowodzą autentyczności. Brak nagłówków i danych o załącznikach przy wklejeniu tekstu jest jawnie oznaczany jako niedostępność, a nie sygnał ataku.

Sygnały mają identyfikator, kategorię, opis, źródło i ograniczenie. Obecne niespójności adresów i domen, niejednoznaczne nagłówki oraz ryzykowne rozszerzenia mają charakter obserwacji. Stary `rule_signals` zawiera nadal opisy w postaci tekstowej, a nowe pole `technical` udostępnia strukturę. Analiza nie wykonuje żądań sieciowych ani plików.

SPF, DKIM i DMARC: raport rozróżnia brak danych, deklarację, niejednoznaczne deklaracje oraz niedostępność. Odczytujemy typowe wyniki `Authentication-Results` i `Received-SPF`, pomijając cytowane teksty i komentarze. Nie jest to pełny walidator składni ani weryfikacja kryptograficzna. Zgodnie z [RFC 8601](https://www.rfc-editor.org/rfc/rfc8601.html) deklaracje są użyteczne dopiero w ustalonej granicy zaufania; plik EML jej nie potwierdza. [SPF (RFC 7208)](https://www.rfc-editor.org/info/rfc7208/) wymaga kontekstu odbioru SMTP, [DKIM (RFC 6376)](https://www.rfc-editor.org/info/rfc6376/) oryginalnej wiadomości i klucza publicznego. Nie wykonujemy żadnej takiej weryfikacji ani DNS.
