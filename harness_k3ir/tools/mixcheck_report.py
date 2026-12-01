#!/usr/bin/env python3
"""k3-mixcheck report tables: per network sensitivity table, predictor validation, margins, Pareto counts, and
whether a mixed build beats both pure builds.  mixcheck_report.py [--gran group|chain] > REPORT_tables.md"""
import argparse
import json
import os

import numpy as np

import mixcheck as X

A9 = "/scratch2/dima/vsros_sweep/a9_k3"


def task_key(m):
    k = X.net_kind(m)
    return {"yolo": ("mAP50_95", "mAP"), "fd": ("d1", "d1"), "dronet_a21": ("steer_rmse", "steer RMSE")}.get(k, (None, None))


def fmt(v, n=4):
    return "-" if v is None else (f"{v:.{n}f}" if isinstance(v, float) else str(v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gran", default="group")
    a = ap.parse_args()
    P = json.load(open(f"{A9}/work/profile.json"))
    mf = X.OUT / ("model.json" if a.gran == "group" else f"model_{a.gran}.json")
    model = json.load(open(mf)) if mf.exists() else {"validation": {}, "margins": {}}
    nets = [m for m in ("yolov8_nano_sc yolov8_nano yolov8_nano_se yolov8_nano_sf yolov8_nano_sh fastdepth dronet dronet_sb "
                        "dronet_sc dronet_sd dronet_sf dronet_sg mlp_control mlp_control_sa mlp_control_sd mlp_control_sf").split()
            if (X.OUT / m / f"sens_{a.gran}.json").exists()]
    summary = []
    for m in nets:
        S = X.load_sens(m, a.gran)
        print(f"\n### {m} ({a.gran})\n")
        if not S["units"]:
            print(f"- {S.get('note')}\n")
            summary.append((m, "n/a (no dc16 chains)"))
            continue
        tk, tl = task_key(m)
        terms = list(S["budgets"])
        sv, src = X.speed(m, S, "1")
        ir = X.load_ir_m(m)
        macs = [X.unit_macs(ir, u) for u in S["units"]]
        b, al = S["base"], S["all"]
        print(f"fp32 {json.dumps({k: round(v, 4) for k, v in S['fp32'].items()})}; budgets {S['budgets']}; "
              f"{S['n']} inputs; straddling chains (assigned to their linear op's group): "
              f"{[(s['linear'], s['im2col_group'], s['linear_group']) for s in S['straddle']] or 'none'}\n")
        hdr = "| unit | dc chains | MMAC share | default A1 ms | est. dc16 saving A1 ms | rel-L2 | d(rel-L2^2) x1e4 |"
        hdr += "".join(f" {t} | d {t} |" for t in terms)
        print(hdr)
        print("|" + "---|" * (hdr.count("|") - 1))
        tot = sum(macs) or 1
        a1 = P.get(m, {}).get("A", {}).get("1")

        def row(lab, e, nch, mac, t1, s):
            r = f"| {lab} | {nch} | {mac} | {t1} | {s} | {e['rel_l2']:.5f} | {1e4 * (e['rel_l2'] ** 2 - b['rel_l2'] ** 2):+.3f} |"
            for t in terms:
                r += f" {e['loss'][t]:+.4f} | {e['loss'][t] - b['loss'][t]:+.4f} |"
            print(r)
        row("all int8 (base)", b, 0, "-", fmt(sum(a1), 2) if a1 else "-", "-")
        row("all dc16", al, sum(len(u["ops"]) for u in S["units"]), "1.00", "-", fmt(sum(sv), 3) if sv else "-")
        for i, (u, e) in enumerate(zip(S["units"], S["single"])):
            t1 = fmt(a1[u["group"]], 3) if (a1 and a.gran == "group") else "-"
            row(u["label"], e, len(u["ops"]), f"{macs[i] / tot:.2f}", t1, fmt(sv[i], 3) if sv else "-")
        print(f"\nspeed: {src}\n")
        # task-metric values
        if tk:
            print(f"{tl}: base {b[tk]:.4f}, all dc16 {al[tk]:.4f}, fp32 {S['fp32'].get(tk, float('nan')):.4f}\n")
        if S.get("gram_action"):
            ga = np.asarray(S["gram_action"])
            print(f"steering action MSE vs fp32 (rad^2/s^2): base {ga[0, 0]:.3e}; single-unit and all-dc16 from the "
                  f"Gram (P2) in the action-error section\n")
        # validation
        vf = X.OUT / m / f"valid_{a.gran}.json"
        best_note = ""
        if vf.exists():
            V = json.load(open(vf))["mixes"]
            ex = [b, al] + S["single"] + V
            bt = min(ex, key=lambda e: e["rel_l2"])
            pure = min(b["rel_l2"], al["rel_l2"])
            best_note = (f"lowest exact rel-L2 over {len(ex)} evaluated mixes: {bt['mix']} {bt['rel_l2']:.5f} vs best pure "
                         f"{pure:.5f} ({100 * (bt['rel_l2'] / pure - 1):+.1f} %)")
            if tk:
                sgn = -1 if tk in ("mAP50_95", "d1") else 1     # larger is better for mAP / d1
                bt2 = min(ex, key=lambda e: sgn * e[tk])
                pure2 = min((b, al), key=lambda e: sgn * e[tk])
                best_note += (f"; best exact {tl}: {bt2['mix']} {bt2[tk]:.4f} vs best pure {pure2[tk]:.4f} "
                              f"({bt2[tk] - pure2[tk]:+.4f})")
            print(f"validation: {len(V)} joint mixes ({sum(e['set'] == 'random' for e in V)} random, "
                  f"{sum(e['set'] != 'random' for e in V)} greedy)\n")
            print("| predictor | rel-L2 mean abs rel err | max under-prediction | max over-prediction |")
            print("|---|---|---|---|")
            mv = model["validation"].get(m, {})
            for kind in ("P0", "P1", "PL", "PI", "P2"):
                r = mv.get("rel_l2", {}).get(kind)
                if r:
                    print(f"| {kind} | {100 * r['mae_rel']:.2f} % | {100 * r['max_under']:.2f} % | {100 * r['max_over']:.2f} % |")
            for t, r in mv.get("loss", {}).items():
                mg = model["margins"].get(m, {}).get("loss", {}).get(t)
                print(f"\nbar term {t} (budget {r['budget']}; spread of the exact values over the joint mixes "
                      f"{r['noise_floor']:.4f}; PT slope {r['slope']:.1f} per unit squared rel-L2):")
                for k in ("PA", "PT"):
                    x = r[k]
                    print(f"- {k}: MAE {x['mae']:.4f}, RMSE {x['rmse']:.4f}, max under-prediction {x['max_under']:.4f}, "
                          f"max over-prediction {x['max_over']:.4f}")
                print(f"- declared margin (PT): {fmt(mg)}")
            mg = model["margins"].get(m, {})
            if mg:
                G = X.gate_linear(S, mg)
                print(f"\nlinear gate row: sum_u d_u x_u <= {G['rhs']:.3e} (binding: {G['binding']}; E_ref {G['e_ref']:.5f}; "
                      f"envelope factor {mg.get('rel_l2_factor_p1', 1):.4f})")
            print()
        pf = X.pareto(m, a.gran, speed=sv)
        if "n_allowed" in pf:
            print(f"Pareto: {pf['n_allowed']} of {pf['n_mixes']} mixes pass the predicted bar with margin; "
                  f"front {len(pf['front'])} mixes (saving vs predicted rel-L2)\n")
        print(best_note + "\n")
        summary.append((m, best_note))
    print("\n### summary\n")
    for m, s in summary:
        print(f"- {m}: {s}")


if __name__ == "__main__":
    main()
