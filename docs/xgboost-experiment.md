# XGBoost

Python 3.11: przypięty `xgboost-cpu==3.2.0` z oficjalnego [wydania CPU](https://pypi.org/project/xgboost-cpu/3.2.0/); nowsze 3.4 wymagają Pythona 3.12. Sklearn 1.7.2. Wejście to wyłącznie `subject-body-v1`; TF-IDF (słowa i dwugramy Unicode, bez usuwania polskich znaków) dopasowuje słownik oraz IDF tylko na treningu. Stan cech zapisywany jako kontrolowany JSON, bez pickle i joblib.

Brak zweryfikowanego korpusu zawierającego wiarygodne metadane obu klas. Nie uzupełniamy ich sztucznie. Wariant tekstowy jest jedynym wariantem planowanym do treningu w obecnym badaniu. Nie wykonano właściwego treningu XGBoost.

Ustalono przed treningiem: wspólny zatwierdzony podział (EN A/B/C albo jeden odrębny profil). Dopasowanie TF-IDF na całym jego treningu. Dwie głębokości drzewa (4, 6), 150 estymatorów, learning rate 0.1, hist/CPU, jawne ziarno 42/43/44. Progi F2/F1 oraz wybór na walidacji: najmniej nieukończonych analiz, następnie najmniejszy koszt FP + 4*FN, wyższy recall, mniejsza głębokość. Pusta reprezentacja wejścia jest błędem analizy. Przebieg nie czyta końcowego testu. Artefakt zapisuje model `.ubj` zgodnie z [Model IO](https://xgboost.readthedocs.io/en/release_3.2.0/tutorials/saving_model.html), wektoryzator JSON oraz metadane i sumy kontrolne; trening nie zapisuje aktywnego wskaźnika. Wybór powstaje nawet przy wyniku negatywnym, z jawnym kryterium jakości pilotażu z `docs/keras-experiment.md`.

Uruchamianie: `train_xgboost.py --dataset <zatwierdzony-katalog> --seed 42` (opcjonalnie `--profile <profil>`). Bez zaakceptowanego zbioru skrypt odmawia treningu.

Artefakty trafiają do `models/xgboost/<id>`. Wybór badawczy nie zmienia `models/current.json` ani `models/xgboost/current.json`. `analyze(raw, engine="xgboost", bundle_id="<id>")` i `compare(..., engines=["keras", "xgboost", "qwen"], bundles={"xgboost": "<id>"})` używają zapisanego modelu bez nadpisywania konfiguracji. Domyślne `[xgboost] bundle = "current"` oznacza oczekiwanie na jawnie wybrany, zapisany model. Brak pliku lub niezgodność sum/wymaganych wersji oznacza niedostępność, a nie fikcyjny werdykt.
