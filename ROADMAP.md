# Roadmap

## 0.2.0 — TensorFlow/Keras

Trening własnego klasyfikatora tekstu, wybór Qwen/Keras, grupowany podział danych,
progi z walidacji, raport z testu. Model i dane są przechowywane lokalnie poza Git.

## 0.3.0 — porównanie modeli

Przygotowana infrastruktura A/B/C, porównanie Qwen/Keras, diagnostyka i eksporty.
Do zamknięcia badania potrzebny jest zaakceptowany nowy anglojęzyczny korpus
oraz wyniki sześciu właściwych treningów i zamrożonej ewaluacji. Bez tagu wydania.

## 0.4.0 — języki i generatywna AI

Dane PL/EN, ocena oddzielnie dla każdego języka, udokumentowane pochodzenie
wiadomości generowanych przez AI. Dane testowe odłożone przed strojeniem.

## 0.5.0 — walidacja i odporność

Kalibracja, strojenie progów na walidacji, analiza błędów i prompt injection.
Porównanie wyników przed i po zmianach.

## 1.0.0 — wydanie do pracy inżynierskiej

Zamrożona konfiguracja, końcowa ocena, instrukcja odtworzenia eksperymentu,
model z kartą danych i ograniczeniami. Scenariusze: dane logowania, płatności,
załączniki oraz wyłudzanie poufnych informacji.

Każdy spójny etap otrzymuje commit z rzeczywistą datą. Tag powstaje po weryfikacji.
