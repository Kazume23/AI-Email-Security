# XGBoost

Python 3.11: przypięty `xgboost-cpu==3.2.0` z oficjalnego [wydania CPU](https://pypi.org/project/xgboost-cpu/3.2.0/); nowsze 3.4 wymagają Pythona 3.12. Sklearn 1.7.2. Wejście to wyłącznie `subject-body-v1`; TF-IDF (słowa i dwugramy Unicode, bez usuwania polskich znaków) dopasowuje słownik oraz IDF tylko na treningu. Stan cech zapisywany jako kontrolowany JSON, bez pickle i joblib.

Brak zweryfikowanego korpusu zawierającego wiarygodne metadane obu klas. Nie uzupełniamy ich sztucznie. Wariant tekstowy jest jedynym wariantem planowanym do treningu w obecnym badaniu. Nie wykonano właściwego treningu XGBoost.
