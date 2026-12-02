# Obsługa języków

Rozpoznawanie języka odbywa się lokalnie za pomocą [py3langid 0.4.0](https://pypi.org/project/py3langid/0.4.0/), zgodnego z Pythonem 3.11. Wynik dla całego tekstu jest uzupełniany oszacowaniem dla ograniczonej liczby fragmentów. Język może pozostać nieokreślony albo mieszany; próg detektora nie jest zweryfikowanym prawdopodobieństwem języka i wymaga osobnej oceny.

Temat i treść zachowują polskie znaki oraz dotychczasowe przygotowanie `subject-body-v1`. Nie tłumaczymy wiadomości. Dane historycznego Kerasa są anglojęzyczne; wyniki poza tym zakresem są jawnie ograniczone. Qwen analizuje angielską i polską treść, lecz jakość w każdym języku wymaga niezależnego pomiaru.
