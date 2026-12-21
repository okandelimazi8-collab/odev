import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.preprocessing import (
    StandardScaler, OneHotEncoder,
    FunctionTransformer, PolynomialFeatures
)
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge

from core.yardimci import veri_yukle, taban_olc, cv_olc, model_kaydet

MODUL = "sehim"

PARAMETRELER = {
    "Ridge + log hedef": {
        "alpha": 0.2,
        "log_girdi": False,
        "polinom": False,
        "log_hedef": True
    },
    "Geometri logaritmali Ridge": {
        "alpha": 0.1,
        "log_girdi": True,
        "polinom": False,
        "log_hedef": True
    },
    "Logaritmik polinomlu Ridge": {
        "alpha": 0.7,
        "log_girdi": True,
        "polinom": True,
        "polinom_derecesi": 2,
        "log_hedef": True
    }
}

X, y, gruplar = veri_yukle(MODUL)

sayisal = [
    "aciklik_m",
    "yayili_yuk_kNm",
    "noktasal_yuk_kN",
    "kesit_genislik_m",
    "kesit_yukseklik_m"
]

kategorik = ["malzeme", "kesit_tipi"]

pozitif = [
    a for a in sayisal
    if a != "noktasal_yuk_kN"
]

taban = taban_olc(MODUL, X, y, gruplar)
sonuclar = []

for ad, ayar in PARAMETRELER.items():

    if ayar["log_girdi"]:
        parcalar = [
            ("pozitif_log", Pipeline([
                ("log", FunctionTransformer(np.log)),
                ("scale", StandardScaler())
            ]), pozitif),

            ("noktasal_log", Pipeline([
                ("log1p", FunctionTransformer(np.log1p)),
                ("scale", StandardScaler())
            ]), ["noktasal_yuk_kN"])
        ]
    else:
        parcalar = [
            ("sayisal", StandardScaler(), sayisal)
        ]

    parcalar.append((
        "kategorik",
        OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ),
        kategorik
    ))

    on_isleme = ColumnTransformer(parcalar)

    regresor = TransformedTargetRegressor(
        regressor=Ridge(alpha=ayar["alpha"]),
        func=np.log,
        inverse_func=np.exp
    )

    adimlar = [("on_isleme", on_isleme)]

    if ayar["polinom"]:
        adimlar.append((
            "polinom",
            PolynomialFeatures(
                degree=ayar["polinom_derecesi"],
                include_bias=False
            )
        ))

    adimlar.append(("model", regresor))

    model = Pipeline(adimlar)

    print("\nModel:", ad)
    cv = cv_olc(MODUL, model, X, y, gruplar)

    sonuclar.append((ad, model, cv, ayar))

ad, model, cv, ayar = max(
    sonuclar,
    key=lambda sonuc: sonuc[2]["r2"]
)

model.fit(X, y)

sinirlar = [
    "Egitim araligi disindaki aciklik, kesit ve yuklerde tahmin yanilabilir.",
    "Mesnet kosullari, catlama ve uzun sureli deformasyonlar dogrudan modellenmemistir.",
    "Model kesin mukavemet hesaplari ve yapisal guvenlik kontrollerinin yerine gecmez."
]

print("\nSecilen model:", ad)
print("R2:", cv["r2"])

model_kaydet(
    MODUL, model, X, y, cv, taban,
    ad, ayar, sinirlar
)
