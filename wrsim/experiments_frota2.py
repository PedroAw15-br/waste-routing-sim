"""P0 com limite de dois turnos por dia nos casos reais, no mesmo nível de serviço de B2.

Na v16, a Seção 5.5 recomenda limitar P0 a dois turnos por dia porque, sem calendário de
setores, P0 concentra coletas antes do domingo e dos feriados e paga horas extras. Aqui P0 é
rodada com fleet_max_shifts = 2 na mesma grade de z de experiments_zmatch, com as replicações
1..20 (números aleatórios comuns), e a análise compara P0 limitada com B2 no nível de
transbordos de B2, como na Tabela S4.

Uso:  python -m wrsim.experiments_frota2 --workers 8          (simulação)
      python -m wrsim.experiments_frota2 --analyse            (resumo)
"""
import argparse, json, os, time
from dataclasses import replace
from multiprocessing import Pool

import numpy as np

from .experiments import _task
from .experiments_real import CASES, case_params
from .experiments_zmatch import Z_P0

CVS_F = (0.30, 0.90)
OUT = "results_zmatch/sim_results_frota2.json"


def run(workers, reps):
    tasks = []
    for name in CASES:
        base = case_params(name)
        for cv in CVS_F:
            b = replace(base, cv_res=cv, cv_cen=min(1.5 * cv, 1.35), fleet_max_shifts=2)
            for z in Z_P0 + (2.33,):
                tasks += [(f"{name}|cv={cv}|z={z}", replace(b, z_service=z).to_dict(), "P0", r, False)
                          for r in range(1, reps + 1)]
    t0 = time.time()
    print(f"{len(tasks)} simulações", flush=True)
    with Pool(workers) as pool:
        res = list(pool.imap_unordered(_task, tasks, chunksize=2))
    json.dump(res, open(OUT, "w"))
    print(f"concluído em {time.time() - t0:.0f}s", flush=True)


def analyse(boot):
    from .analysis_zmatch import load, analyse as an
    reps = {**{n: range(1, 21) for n in CASES}, "cal_syn": range(1, 31)}
    base_files = ["results_real/sim_results.json", "results_zmatch/sim_results.json", "results_rigor/sim_results.json"]
    G = load(base_files, reps)
    F = load([OUT], reps)
    rng = np.random.default_rng(12)
    out = {"nota": "P0 com no máximo dois turnos por dia, interpolada no nível de transbordos de B2"}
    for name in CASES:
        out[name] = []
        for cv in CVS_F:
            grp = f"{name}|cv={cv}"
            H = {k: v for k, v in G.items() if not (k[0] == grp and k[1] == "P0")}
            H.update({k: v for k, v in F.items() if k[0] == grp})
            p = replace(case_params(name), cv_res=cv, cv_cen=min(1.5 * cv, 1.35))
            s = an(H, grp, p, boot, rng)
            s0 = an(G, grp, p, 0, rng)
            row = {"cv": cv, "h_P0_B2": s["h_P0_B2"], "h_P0_B2_ci": s.get("h_P0_B2_ci"),
                   "lam_P0_B2_hour": s["lam_P0_B2_hour"], "lam_P0_B2_hour_ci": s.get("lam_P0_B2_hour_ci"),
                   "h_P0_B2_sem_limite": s0["h_P0_B2"], "lam_P0_B2_hour_sem_limite": s0["lam_P0_B2_hour"]}
            out[name].append(row)
            print(name, row, flush=True)
    json.dump(out, open("results_zmatch/summary_frota2.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--analyse", action="store_true")
    ap.add_argument("--boot", type=int, default=500)
    a = ap.parse_args()
    if a.analyse:
        analyse(a.boot)
    else:
        run(a.workers, a.reps)
