"""Limiar de CV no mesmo nível de serviço (resposta à crítica do conselho sobre a v15).

Na varredura original (experiments_real), P0 e P2 usam z = 2,33 em todo CV e transbordam
menos que B2, de modo que "P0 gasta mais horas que B2" compara níveis de serviço diferentes.
Aqui P0 e P2 são rodadas com uma grade de z em cada CV; a análise (analysis_zmatch) interpola
as horas de cada política no nível de transbordos de B2 (mesmas replicações 1..R, números
aleatórios comuns com a varredura original).

Uso:  python -m wrsim.experiments_zmatch --out results_zmatch --workers 16
"""
import argparse, json, os, time
from dataclasses import replace
from multiprocessing import Pool

from .experiments import _task
from .experiments_real import CASES, CVS, case_params

Z_P0 = (-1.0, -0.5, 0.0, 0.5, 1.0, 1.645)
Z_P2 = (0.5, 1.28, 1.645)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results_zmatch")
    ap.add_argument("--data", default="results")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--cvs", default=",".join(map(str, CVS)))
    ap.add_argument("--cases", default=",".join(CASES))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cvs = [float(c) for c in a.cvs.split(",")]
    tasks = []
    for name in a.cases.split(","):
        base = case_params(name, a.data)
        for cv in cvs:
            b = replace(base, cv_res=cv, cv_cen=min(1.5 * cv, 1.35))
            for pol, zs in (("P0", Z_P0), ("P2", Z_P2)):
                for z in zs:
                    tasks += [(f"{name}|cv={cv}|z={z}", replace(b, z_service=z).to_dict(), pol, r, False)
                              for r in range(1, a.reps + 1)]
    t0 = time.time()
    print(f"{len(tasks)} simulações", flush=True)
    res = []
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(_task, tasks, chunksize=2)):
            res.append(r)
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(tasks)}  {time.time() - t0:.0f}s", flush=True)
                json.dump(res, open(os.path.join(a.out, "sim_results.partial.json"), "w"))
    json.dump(res, open(os.path.join(a.out, "sim_results.json"), "w"))
    print(f"concluído em {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
