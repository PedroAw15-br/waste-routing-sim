"""Grade de z na cidade sintética calibrada com Wyndham (complementa experiments_rigor, grupo cal_syn).

Uso:  python -m wrsim.experiments_zmatch_cal --out results_zmatch --workers 16
"""
import argparse, json, os, time
from dataclasses import replace
from multiprocessing import Pool

from .params import Params
from .experiments import _task

CAL = dict(cv_res=0.88, cv_cen=0.88, weekend_factor=1.0)
Z_P0 = (-1.0, -0.5, 0.0, 0.5, 1.0)
Z_P2 = (0.5, 1.0, 1.28)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results_zmatch")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--reps", type=int, default=30)
    a = ap.parse_args()
    b = replace(Params(), **CAL)
    tasks = []
    for pol, zs in (("P0", Z_P0), ("P2", Z_P2)):
        for z in zs:
            tasks += [(f"cal_syn|z={z}", replace(b, z_service=z).to_dict(), pol, r, False) for r in range(1, a.reps + 1)]
    t0 = time.time()
    print(f"{len(tasks)} simulações", flush=True)
    with Pool(a.workers) as pool:
        res = list(pool.imap_unordered(_task, tasks, chunksize=2))
    json.dump(res, open(os.path.join(a.out, "sim_results_cal.json"), "w"))
    print(f"concluído em {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
