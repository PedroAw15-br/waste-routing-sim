"""Quanto tempo de pesagem basta para estimar o CV diário da geração?

Sorteia a geração diária de m contêineres com o ruído Gama do modelo (média 1, CV dado),
estima o CV de cada contêiner com n dias de pesagem e tira a média entre os contêineres.
Também registra os quantis da geração diária com CV de 0,30 e 0,90, para dar ao leitor
uma leitura concreta do CV.

Uso:  python -m wrsim.cv_amostral --out results_zmatch/summary_cv_amostral.json
"""
import argparse, json
import numpy as np
from scipy import stats

CVS = (0.30, 0.45, 0.60, 0.90)
DIAS = (7, 14, 28)
CORTES = (0.47, 0.62)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results_zmatch/summary_cv_amostral.json")
    ap.add_argument("--m", type=int, default=10)
    ap.add_argument("--sims", type=int, default=20000)
    a = ap.parse_args()
    rng = np.random.default_rng(2026)
    out = {"m": a.m, "quantis": {}, "estimativa": []}
    for cv in (0.30, 0.90):
        k = 1 / cv ** 2
        q = stats.gamma(k, scale=1 / k).ppf([0.10, 0.25, 0.50, 0.75, 0.90])
        out["quantis"][str(cv)] = [float(x) for x in q]
    for n in DIAS:
        for cv in CVS:
            k = 1 / cv ** 2
            x = rng.gamma(k, 1 / k, size=(a.sims, a.m, n))
            est = (x.std(axis=2, ddof=1) / x.mean(axis=2)).mean(axis=1)
            lo, hi = np.percentile(est, [5, 95])
            row = {"dias": n, "cv": cv, "ic90": [float(lo), float(hi)], "mediana": float(np.median(est))}
            row.update({f"p_acima_{c}": float(np.mean(est > c)) for c in CORTES})
            out["estimativa"].append(row)
            print(row)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
