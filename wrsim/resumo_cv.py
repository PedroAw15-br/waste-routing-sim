"""Resumo da varredura de CV existente: horas e transbordos médios por política (z = 2,33)."""
import json, collections, sys
import numpy as np
from .params import Params
from .analysis import metrics
from .experiments_real import case_params

R = []
for f in sys.argv[1:]:
    R += json.load(open(f))
G = collections.defaultdict(list)
for r in R:
    if "|cv=" in r["tag"]:
        G[(r["tag"], r["policy"])].append(r)
for (tag, pol), v in sorted(G.items()):
    p = case_params(tag.split("|")[0])
    m = [metrics(x, p) for x in v]
    print(f"{tag:22s} {pol:3s} n={len(v):3d} h/d={np.mean([x['crew_h_d'] for x in m]):6.2f} ovf/mês={np.mean([x['ovf_month'] for x in m]):7.2f}")
