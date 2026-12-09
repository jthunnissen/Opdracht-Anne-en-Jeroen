"""Genereer synthetische CABG-data volgens de NHR-variabelenlijst.

De waarden zijn uitsluitend bedoeld voor softwareontwikkeling en testen.
De gegenereerde EuroSCORE-II is een synthetische proxy, geen klinische score.
"""

import argparse
import math

import numpy as np
import pandas as pd


KOLOMMEN = [
    "NHRpersonID",
    "jaar",
    "leeftijd",
    "geslacht",
    "lengte",
    "gewicht",
    "BMI",
    "kreatinine_gehalte",
    "eGFR",
    "nierinsuff",
    "diabetes",
    "LVEF",
    "PA_druk",
    "chr_longziekte",
    "art_vaatpathologie",
    "cardiochir_eerder",
    "endocarditis",
    "krit_preop_toestand",
    "recent_MI",
    "thorac_aortachir",
    "dialyse",
    "slechte_mobiliteit",
    "NYHA",
    "CCS_IV",
    "urgentie",
    "interv_gewicht",
    "EuroscoreII",
    "overltijd_dag",
    "centrum_anoniem",
    "DSWI_30d",
]

ANOMALIE_WAARDEN = {
    "leeftijd": 150,
    "geslacht": 7,
    "lengte": 999,
    "gewicht": 999,
    "BMI": 999,
    "kreatinine_gehalte": 9999,
    "eGFR": -100,
    "nierinsuff": 9,
    "diabetes": 999,
    "LVEF": 150,
    "PA_druk": 999,
    "chr_longziekte": 9,
    "art_vaatpathologie": 9,
    "cardiochir_eerder": 9,
    "endocarditis": 9,
    "krit_preop_toestand": 9,
    "recent_MI": 999,
    "thorac_aortachir": 9,
    "dialyse": 9,
    "slechte_mobiliteit": 9,
    "NYHA": 9,
    "CCS_IV": 9,
    "urgentie": 99,
    "interv_gewicht": 99,
    "EuroscoreII": 150,
    "overltijd_dag": 99999,
    "DSWI_30d": 9,
}


def _keuze(rng, waarden, kansen):
    return int(rng.choice(waarden, p=kansen))


def _vlag(rng, kans_ja, kans_onbekend=0.03):
    return _keuze(
        rng,
        [0, 1, -1],
        [1 - kans_ja - kans_onbekend, kans_ja, kans_onbekend],
    )


def _voeg_datakwaliteitsproblemen_toe(dataframe, rng, aantal_per_type):
    """Voeg ontbrekende waarden en ongeldige waarden toe aan testkolommen."""
    kolommen = [
        kolom for kolom in dataframe.columns
        if kolom not in {"NHRpersonID", "jaar", "centrum_anoniem"}
    ]
    aantal = min(aantal_per_type, len(dataframe) // 2)

    for kolom in kolommen:
        if aantal == 0:
            continue
        rijen = rng.choice(dataframe.index.to_numpy(), size=2 * aantal, replace=False)
        dataframe.loc[rijen[:aantal], kolom] = np.nan
        dataframe.loc[rijen[aantal:], kolom] = ANOMALIE_WAARDEN[kolom]


def genereer_cabg_data(
    aantal=100,
    seed=None,
    datakwaliteitsfouten_per_kolom=2,
    overlijdenskans=0.95,
):
    """Genereer synthetische CABG-data; standaard is 95% sterfte voor testdoeleinden."""
    if aantal < 0:
        raise ValueError("aantal moet 0 of groter zijn")
    if datakwaliteitsfouten_per_kolom < 0:
        raise ValueError("datakwaliteitsfouten_per_kolom moet 0 of groter zijn")
    if not 0 <= overlijdenskans <= 1:
        raise ValueError("overlijdenskans moet tussen 0 en 1 liggen")

    rng = np.random.default_rng(seed)
    records = []

    for patient_nr in range(aantal):
        leeftijd = int(np.clip(round(rng.normal(68, 11)), 18, 95))
        geslacht = _keuze(rng, [1, 2, -1], [0.72, 0.27, 0.01])

        lengte = (
            int(np.clip(round(rng.normal(178 if geslacht == 1 else 165, 8)), 145, 200))
            if rng.random() > 0.02
            else -1
        )
        gewicht = (
            round(float(np.clip(rng.normal(27, 5), 17, 42) * (lengte / 100) ** 2), 1)
            if lengte != -1 and rng.random() > 0.03
            else -1.0
        )
        bmi = (
            int(round(gewicht / (lengte / 100) ** 2))
            if lengte != -1 and gewicht != -1
            else -1
        )

        diabetes = _keuze(
            rng, [0, 1, 2, 10, 20, 30, 90, -1],
            [0.58, 0.02, 0.03, 0.08, 0.13, 0.12, 0.01, 0.03],
        )
        dialyse = _vlag(rng, 0.025, 0.02)
        creatinine = (
            int(np.clip(round(rng.lognormal(math.log(90 if geslacht == 1 else 75), 0.35)), 30, 400))
            if dialyse != 1 and rng.random() > 0.05
            else (-1 if dialyse != 1 else np.nan)
        )
        if creatinine != -1 and not pd.isna(creatinine) and leeftijd > 0 and geslacht in (1, 2):
            egfr = 175 * ((creatinine / 88.4) ** -1.154) * (leeftijd ** -0.203)
            if geslacht == 2:
                egfr *= 0.742
            egfr = int(round(egfr))
            nierinsuff = 1 if egfr < 15 else 2 if egfr < 30 else 3 if egfr < 60 else 4
        else:
            egfr = -1
            nierinsuff = -1

        lvef = _keuze(rng, [20, 25, 30, 35, 40, 45, 50, 55, 60, 65, -1],
                      [0.01, 0.02, 0.04, 0.07, 0.12, 0.15, 0.18, 0.18, 0.13, 0.06, 0.04])
        pa_druk = _keuze(rng, [20, 25, 30, 35, 40, 50, 60, 70, -1],
                         [0.10, 0.22, 0.18, 0.15, 0.14, 0.10, 0.06, 0.01, 0.04])
        chr_longziekte = _vlag(rng, 0.12)
        art_vaatpathologie = _vlag(rng, 0.18)
        cardiochir_eerder = _vlag(rng, 0.08)
        endocarditis = _vlag(rng, 0.015)
        krit_preop_toestand = _vlag(rng, 0.04)
        thorac_aortachir = _vlag(rng, 0.03)
        slechte_mobiliteit = _vlag(rng, 0.06)
        nyha = _keuze(rng, [1, 2, 3, 4, -1], [0.08, 0.35, 0.39, 0.14, 0.04])
        ccs_iv = _vlag(rng, 0.10)

        urgentie = _keuze(rng, [10, 20, 30, 40, -1], [0.66, 0.25, 0.07, 0.01, 0.01])
        recent_mi = _keuze(
            rng, [0, 1, 10, 20, -1],
            [0.69, 0.08, 0.08, 0.10, 0.05] if urgentie >= 30 else
            [0.81, 0.07, 0.05, 0.03, 0.04],
        )
        interv_gewicht = _keuze(rng, [10, 11, 20, 30, -1], [0.76, 0.04, 0.17, 0.02, 0.01])

        risicofactoren = (
            (leeftijd - 65) / 20
            + (diabetes in (20, 30))
            + (lvef != -1 and lvef < 40)
            + (nierinsuff in (1, 2, 3))
            + (urgentie >= 30)
            + (krit_preop_toestand == 1)
        )
        score = 100 / (1 + math.exp(-(-3.5 + 0.45 * risicofactoren)))
        euroscore = round(float(np.clip(score, 0.49, 99.99)), 2)

        overleden = rng.random() < overlijdenskans
        overl_dagen = int(rng.integers(1, 366)) if overleden else np.nan

        records.append({
            "NHRpersonID": f"SYN{patient_nr + 1:07d}",
            "jaar": int(rng.integers(2015, 2027)),
            "leeftijd": leeftijd,
            "geslacht": geslacht,
            "lengte": lengte,
            "gewicht": gewicht,
            "BMI": bmi,
            "kreatinine_gehalte": creatinine,
            "eGFR": egfr,
            "nierinsuff": nierinsuff,
            "diabetes": diabetes,
            "LVEF": lvef,
            "PA_druk": pa_druk,
            "chr_longziekte": chr_longziekte,
            "art_vaatpathologie": art_vaatpathologie,
            "cardiochir_eerder": cardiochir_eerder,
            "endocarditis": endocarditis,
            "krit_preop_toestand": krit_preop_toestand,
            "recent_MI": recent_mi,
            "thorac_aortachir": thorac_aortachir,
            "dialyse": dialyse,
            "slechte_mobiliteit": slechte_mobiliteit,
            "NYHA": nyha,
            "CCS_IV": ccs_iv,
            "urgentie": urgentie,
            "interv_gewicht": interv_gewicht,
            "EuroscoreII": euroscore,
            "DSWI_30d": _vlag(rng, 0.025),
            "overltijd_dag": overl_dagen,
            "centrum_anoniem": int(rng.integers(1, 31)),
        })

    dataframe = pd.DataFrame.from_records(records, columns=KOLOMMEN)
    _voeg_datakwaliteitsproblemen_toe(
        dataframe, rng, datakwaliteitsfouten_per_kolom
    )
    positieve_dswi = dataframe["DSWI_30d"].eq(1).sum()
    geldige_dswi = dataframe["DSWI_30d"].isin([0, 1]).sum()
    minimaal_positief = min(3, geldige_dswi)
    if positieve_dswi < minimaal_positief:
        kandidaten = dataframe.index[dataframe["DSWI_30d"].eq(0)]
        gekozen = rng.choice(
            kandidaten.to_numpy(),
            size=minimaal_positief - positieve_dswi,
            replace=False,
        )
        dataframe.loc[gekozen, "DSWI_30d"] = 1
    return dataframe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aantal", type=int, default=100, help="Aantal patiënten (standaard: 100)")
    parser.add_argument("--seed", type=int, default=None, help="Seed voor reproduceerbare randomisatie")
    parser.add_argument("--output", default="cabg_synthetische_data.csv", help="CSV-uitvoerbestand")
    parser.add_argument(
        "--overlijdenskans",
        type=float,
        default=0.95,
        help="Kans op overlijden per patiënt van 0 t/m 1 (standaard: 0.95)",
    )
    args = parser.parse_args()

    dataframe = genereer_cabg_data(
        aantal=args.aantal,
        seed=args.seed,
        overlijdenskans=args.overlijdenskans,
    )
    dataframe.to_csv(args.output, index=False)
    print(f"{len(dataframe)} synthetische records opgeslagen in {args.output}")
    print(dataframe.head())


if __name__ == "__main__":
    main()
