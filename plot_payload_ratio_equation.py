"""
Closed-form payload-ratio bound: give a payload, get PF vs reach.

    PF(m, L) = A · m^b · L^c        (m = payload kg, L = reach m)

A, b, c are regressed on the actuator-only sizing model (arm_mass_model,
6-DOF, pooled "all" gearbox + motor, SF 1.0, off-chain joints at 50 %).
A more exact log-quadratic form is printed too.

Usage:
    pixi run pf-equation                      # default payloads 1 2 5 10 20
    pixi run pf-equation --payload 7.5        # one curve
    pixi run python plot_payload_ratio_equation.py --payload 3 8 --reach 0.3 2.5

Output: robot_arm_payload_ratio_equation.png (or --out)
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import analyze_arm_geometry as geo
import arm_mass_model as am

PALETTE = am.SWEEP_COLORS
BG, FG, MUTED = "#0a1628", "#e8f4fc", "#6b8ba4"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--payload", type=float, nargs="+", default=list(am.SWEEP_PAYLOADS), help="payload(s) in kg")
    ap.add_argument("--reach", type=float, nargs=2, default=(0.25, 3.5), metavar=("MIN", "MAX"))
    ap.add_argument("--form", choices=("power", "logquad"), default="power", help="equation to draw")
    ap.add_argument("--no-model", action="store_true", help="hide the full sizing-model check points")
    ap.add_argument("--no-arms", action="store_true", help="hide published arms")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                  "robot_arm_payload_ratio_equation.png"))
    args = ap.parse_args()

    fits = {f: am.fit_payload_ratio_equation(f) for f in ("power", "logquad")}
    for f in fits.values():
        print(f"{f['form']:8s} {am.equation_string(f)}   (rms {f['rms_pct']:.1f} %, max {f['max_pct']:.1f} %)")
    fit = fits[args.form]

    reaches = np.linspace(*args.reach, 200)
    check_reaches = np.linspace(*args.reach, 9)
    payloads = sorted(args.payload)

    fig, ax = plt.subplots(figsize=(13, 8))
    fig.patch.set_facecolor(BG)
    geo._style(ax)

    # Published arms nearest each requested payload (log-midpoint bands)
    if not args.no_arms:
        arms = am.load_arm_catalog()
        edges = am.payload_bin_edges(tuple(payloads)) if len(payloads) > 1 else \
            np.array([payloads[0] / np.sqrt(2), payloads[0] * np.sqrt(2)])
        for i, p in enumerate(payloads):
            near = arms[arms["Payload_kg"].between(edges[i], edges[i + 1], inclusive="left")]
            for typ, marker in am.ARM_TYPE_MARKERS.items():
                d = near[near["Type"] == typ]
                ax.scatter(d["Reach_m"], d["Payload_Ratio"], s=26, marker=marker, c=PALETTE[i % len(PALETTE)],
                           alpha=0.45, linewidths=0, zorder=2)

    handles = []
    for i, p in enumerate(payloads):
        color = PALETTE[i % len(PALETTE)]
        ax.plot(reaches, am.payload_ratio_equation(p, reaches, fit), color=color, lw=2.6, zorder=4)
        if not args.no_model:
            sw = am.payload_ratio_sweep(payloads=(p,), reaches=tuple(check_reaches))
            ax.scatter(sw["reach_m"], sw["payload_ratio"], s=40, facecolors=BG, edgecolors=color,
                       linewidths=1.6, zorder=5)
        handles.append(Line2D([0], [0], color=color, lw=2.6, label=f"{p:g} kg"))

    handles += [Line2D([0], [0], color="none", label=" ")]
    if not args.no_model:
        handles.append(Line2D([0], [0], marker="o", linestyle="None", markerfacecolor=BG,
                              markeredgecolor=FG, label="full sizing model (check)"))
    if not args.no_arms:
        handles += [Line2D([0], [0], marker=mk, linestyle="None", color=MUTED, alpha=0.7,
                           label=f"{t} (nearest payload band)") for t, mk in am.ARM_TYPE_MARKERS.items()]
    leg = ax.legend(handles=handles, loc="upper right", fontsize=9.5, facecolor="#121f36",
                    edgecolor="#2a4060", labelcolor=FG, framealpha=0.92, title="Payload", title_fontsize=10)
    leg.get_title().set_color("#00d4ff")

    lo, hi = fit["payload_range"]
    ax.text(0.02, 0.97,
            f"{am.equation_string(fit)}\n"
            f"m = payload (kg), L = reach (m)  ·  fit rms {fit['rms_pct']:.1f} %, max {fit['max_pct']:.1f} % "
            f"over {lo:g}–{hi:g} kg, {fit['reach_range'][0]:g}–{fit['reach_range'][1]:g} m",
            transform=ax.transAxes, va="top", ha="left", fontsize=12, color=FG, family="monospace",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#121f36", edgecolor="#2a4060"))
    ax.set_xlabel("Reach (m)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Payload factor  (payload / actuator mass)", fontsize=12, fontweight="bold")
    ax.set_title("Best-case payload ratio  |  closed-form fit to the actuator-only model",
                 fontsize=14, fontweight="bold")
    ax.set_xlim(0, args.reach[1] * 1.03)
    ymax = float(am.payload_ratio_equation(max(payloads), args.reach[0], fit)) * 1.1
    ax.set_ylim(0, min(ymax, 6))
    out_of_range = [p for p in payloads if not lo * 0.95 <= p <= hi * 1.05]
    if out_of_range:
        print(f"warning: {out_of_range} kg is outside the fitted {lo:g}–{hi:g} kg range (extrapolating)")

    plt.tight_layout()
    fig.savefig(args.out, dpi=150, facecolor=BG, bbox_inches="tight")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
