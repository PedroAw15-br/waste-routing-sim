"""Comparação no mesmo nível de serviço: horas e λ∗ de P0 e P2 interpolados no nível de transbordos de B2.

Na varredura de CV da v15, P0 e P2 usavam z = 2,33 em todo CV e transbordavam menos que B2, de modo que
"P0 gasta mais horas que B2" comparava níveis de serviço diferentes. Aqui, em cada configuração, as
quantidades anuais de P0 e P2 (horas, turnos, horas extras, diesel, km) são interpoladas, em log dos
transbordos, ao longo da grade de z, no nível de transbordos de B2. O bootstrap reamostra as replicações
de forma pareada (números aleatórios comuns).

Uso:  python -m wrsim.analysis_zmatch --fig figures
      (lê results_real, results_zmatch e results_rigor; grava results_zmatch/summary_zmatch.json)
"""
import argparse, collections, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dataclasses import replace

from .params import Params
from .city import build_city
from .economics import Costs, breakeven_labor_share
from .analysis import metrics, C, INK, INK2
from .experiments_real import CASES, CVS, case_params
from .experiments_zmatch_cal import CAL

NOME = {"santa_helena": "Santa Helena", "sao_miguel": "São Miguel do Iguaçu"}
KEYS = ("crew_h_t", "shifts_t", "ot_h_t", "fuel_t", "km_t", "crew_h_d")


def load(files, reps):
    """(grupo, política, z) -> {rep: métricas}; grupo = 'caso|cv=x' ou 'cal_syn'."""
    G = collections.defaultdict(dict)
    base = Params()
    for f in files:
        if not os.path.exists(f):
            continue
        for r in json.load(open(f)):
            parts = r["tag"].split("|")
            if parts[0] in CASES and len(parts) >= 2 and parts[1].startswith("cv="):
                grp = "|".join(parts[:2]); zt = parts[2] if len(parts) > 2 else None
            elif parts[0] == "cal_syn":
                grp = "cal_syn"; zt = parts[1]
            else:
                continue
            if r["rep"] not in reps[grp.split("|")[0]]:
                continue
            z = None if r["policy"] == "B2" else (float(zt[2:]) if zt else 2.33)
            G[(grp, r["policy"], z)][r["rep"]] = metrics(r, base)
    return G


def interp(pts, target):
    """pts: lista (ovf, valor); interpolação linear em log(ovf); None fora da faixa."""
    pts = sorted(pts)
    xs = np.log([p[0] for p in pts]); t = np.log(target)
    if t < xs[0] or t > xs[-1]:
        return None
    return float(np.interp(t, xs, [p[1] for p in pts]))


def matched(G, grp, pol, sel, target):
    zs = sorted(z for (g, p, z) in G if g == grp and p == pol)
    out = {}
    ovf = [np.mean([G[(grp, pol, z)][r]["ovf_month"] for r in sel]) for z in zs]
    for k in KEYS:
        v = interp([(o, np.mean([G[(grp, pol, z)][r][k] for r in sel])) for o, z in zip(ovf, zs)], target)
        if v is None:
            return None
        out[k] = v
    return out


def annual(d, annual_t):
    return {"fuel_l": d["fuel_t"] * annual_t, "km": d["km_t"] * annual_t, "crew_h": d["crew_h_t"] * annual_t,
            "shifts": d["shifts_t"] * annual_t, "ot_h": d["ot_h_t"] * annual_t}


def analyse(G, grp, p, boot, rng):
    city = build_city(p)
    annual_t = float(city.mean_kg.sum()) * 365 / 1000; n_nodes = int(city.n_cont.sum())
    costs = Costs()
    reps = np.array(sorted(G[(grp, "B2", None)]))
    sels = [reps] + [rng.choice(reps, len(reps)) for _ in range(boot)]
    head, boots = None, collections.defaultdict(list)
    for k, sel in enumerate(sels):
        b2 = {kk: np.mean([G[(grp, "B2", None)][r][kk] for r in sel]) for kk in KEYS + ("ovf_month",)}
        m0 = matched(G, grp, "P0", sel, b2["ovf_month"]); m2 = matched(G, grp, "P2", sel, b2["ovf_month"])
        row = {"B2_ovf": b2["ovf_month"], "B2_h": b2["crew_h_d"]}
        for pol, m in (("P0", m0), ("P2", m2)):
            row[f"h_{pol}_B2"] = np.nan if m is None else 100 * (m["crew_h_d"] / b2["crew_h_d"] - 1)
        A = {"B2": annual(b2, annual_t)}
        if m0: A["P0"] = annual(m0, annual_t)
        if m2: A["P2"] = annual(m2, annual_t)
        lam = lambda a, b, s, u="hour", c=costs: breakeven_labor_share(c, n_nodes, A[a], A[b], u, s) if a in A and b in A else None
        row.update({"lam_P0_B2_hour": lam("B2", "P0", "p0"), "lam_P2_B2_hour": lam("B2", "P2", "iot"),
                    "lam_sens_hour": lam("P0", "P2", "sensors")})
        if k == 0:
            row.update({"lam_sens_shift": lam("P0", "P2", "sensors", "shift"),
                        "lam_P0_B2_shift": lam("B2", "P0", "p0", "shift"), "lam_P2_B2_shift": lam("B2", "P2", "iot", "shift"),
                        "crew_h_ano": {pol: a["crew_h"] for pol, a in A.items()}})
            # preço do nó (hardware, R$) que zera o VPL com a conversão integral das horas:
            # λ* = need/s1 é afim no preço do nó, então basta avaliar em dois preços
            for key, (a, b, s) in {"node_be_P2_B2": ("B2", "P2", "iot"), "node_be_sens": ("P0", "P2", "sensors")}.items():
                l0 = lam(a, b, s, "hour", replace(costs, node_hw_rs=0.0)); l1 = lam(a, b, s, "hour", replace(costs, node_hw_rs=100.0))
                if l0 is None or not np.isfinite(l0) or not np.isfinite(l1) or l1 == l0:
                    row[key] = None
                else:
                    row[key] = float(100.0 * (1.0 - l0) / (l1 - l0))
            row["curvas"] = {pol: sorted((z, float(np.mean([G[(grp, pol, z)][r]["ovf_month"] for r in sel])),
                                          float(np.mean([G[(grp, pol, z)][r]["crew_h_d"] for r in sel])))
                                         for (g, pp, z) in G if g == grp and pp == pol) for pol in ("P0", "P2")}
            head = row
        else:
            for kk in ("h_P0_B2", "h_P2_B2", "lam_P0_B2_hour", "lam_P2_B2_hour", "lam_sens_hour"):
                boots[kk].append(np.nan if row.get(kk) is None else row[kk])
    for kk, v in boots.items():
        v = np.array(v); ok = np.isfinite(v)
        head[f"{kk}_ci"] = [float(np.percentile(v[ok], 5)), float(np.percentile(v[ok], 95))] if ok.any() else None
        if kk.startswith("lam"):
            head[f"{kk}_p_lt1"] = float(np.mean(v[ok] < 1)) if ok.any() else None
            continue
        head[f"{kk}_frac_neg"] = float(np.mean(v[ok] < 0)) if ok.any() else None
    head["n_reps"] = int(len(reps))
    return head


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fig", default="figures")
    ap.add_argument("--out", default="results_zmatch/summary_zmatch.json")
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    reps = {"santa_helena": range(1, 21), "sao_miguel": range(1, 21), "cal_syn": range(1, 31)}
    G = load(["results_real/sim_results.json", "results_zmatch/sim_results.json",
              "results_rigor/sim_results.json", "results_zmatch/sim_results_cal.json"], reps)
    rng = np.random.default_rng(11)
    out = {"nota": "P0 e P2 interpolados no nível de transbordos de B2 (log), grade de z; λ∗ por hora salvo indicação"}
    for name in CASES:
        out[name] = {"sweep": []}
        for cv in CVS:
            p = replace(case_params(name), cv_res=cv, cv_cen=min(1.5 * cv, 1.35))
            s = analyse(G, f"{name}|cv={cv}", p, a.boot, rng); s["cv"] = cv
            out[name]["sweep"].append(s)
    if ("cal_syn", "B2", None) in G:
        out["cal_syn"] = analyse(G, "cal_syn", replace(Params(), **CAL), a.boot, rng)

    # figura: horas no mesmo nível de serviço e λ∗ dos sensores sobre P0
    cal = json.load(open("results/calibracao.json"))
    cv_w = cal["cv"]["mediana"]
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.0))
    for ax in axes:
        ax.axvline(0.30, color=INK2, lw=0.8, ls=":", zorder=1)
        ax.axvline(cv_w, color=INK, lw=0.9, ls="--", zorder=1)
    axes[1].text(0.31, 0.03, "cenário-base", transform=axes[1].get_xaxis_transform(), fontsize=5.8, color=INK2, va="bottom", ha="left")
    axes[1].text(cv_w - 0.01, 0.03, "Wyndham", transform=axes[1].get_xaxis_transform(), fontsize=5.8, color=INK, ha="right", va="bottom")
    for j, name in enumerate(CASES):
        sw = out[name]["sweep"]; x = [s["cv"] for s in sw]; col = C[[3, 0][j]]
        for pol, mk, ls in (("P0", "v", "--"), ("P2", "o", "-")):
            axes[0].fill_between(x, [s[f"h_{pol}_B2_ci"][0] for s in sw], [s[f"h_{pol}_B2_ci"][1] for s in sw], color=col, alpha=0.15, lw=0)
            axes[0].plot(x, [s[f"h_{pol}_B2"] for s in sw], marker=mk, color=col, lw=1.4, ls=ls, label=f"{pol} × B2, {NOME[name]}")
        axes[1].plot(x, [100 * min(s["lam_sens_hour"], 3) for s in sw], marker="o", color=col, lw=1.6)
    axes[0].axhline(0, color=INK2, lw=0.8); axes[0].set_xlabel("CV diário da geração"); axes[0].set_ylabel("Horas de equipe × B2 (%)")
    axes[0].set_title("Horas no nível de transbordos de B2", fontsize=8)
    axes[1].axhline(100, color=INK2, lw=0.8, ls=":"); axes[1].set_ylim(0, 300)
    axes[1].set_xlabel("CV diário da geração"); axes[1].set_ylabel("λ∗ dos sensores sobre P0 (%)")
    axes[1].set_title("Fração mínima de conversão das horas", fontsize=8)
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, [s.replace(" × B2, ", " × B2 – ") for s in l_], loc="lower center", ncol=2, fontsize=6.5, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.13, 1, 1)); os.makedirs(a.fig, exist_ok=True)
    fig.savefig(os.path.join(a.fig, "fig11_mesmo_nivel.png"), bbox_inches="tight", facecolor="white"); plt.close(fig)

    json.dump(out, open(a.out, "w"), indent=1, default=float)
    f = lambda v: "  n.d." if v is None else f"{100 * min(v, 99):6.0f}%"
    for name in CASES:
        print("==", name)
        for s in out[name]["sweep"]:
            print(f"  cv {s['cv']:.2f}  hP0 {s['h_P0_B2']:+6.1f} {[round(x, 1) for x in s['h_P0_B2_ci']]}  hP2 {s['h_P2_B2']:+6.1f}"
                  f"  λP0×B2 {f(s['lam_P0_B2_hour'])}  λP2×B2 {f(s['lam_P2_B2_hour'])}  λsens {f(s['lam_sens_hour'])}  λsens/turno {f(s['lam_sens_shift'])}"
                  "\n           "
                  f"IC λP2×B2 {s.get('lam_P2_B2_hour_ci')}  IC λsens {s.get('lam_sens_hour_ci')}  IC λP0 {s.get('lam_P0_B2_hour_ci')}"
                  f"  nó P2×B2 {s.get('node_be_P2_B2')}  nó sens {s.get('node_be_sens')}")
    if "cal_syn" in out:
        s = out["cal_syn"]
        print(f"== cal_syn  hP0 {s['h_P0_B2']:+.1f} {s['h_P0_B2_ci']}  hP2 {s['h_P2_B2']:+.1f}  λP0×B2 {f(s['lam_P0_B2_hour'])}"
              f"  λP2×B2 {f(s['lam_P2_B2_hour'])}  λsens {f(s['lam_sens_hour'])}  B2 {s['B2_ovf']:.1f}"
              "\n           "
              f"IC λP2×B2 {s.get('lam_P2_B2_hour_ci')}  IC λsens {s.get('lam_sens_hour_ci')}  nó P2×B2 {s.get('node_be_P2_B2')}  nó sens {s.get('node_be_sens')}")


if __name__ == "__main__":
    main()
