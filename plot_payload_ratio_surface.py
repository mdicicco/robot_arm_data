"""
3-D view of the actuator-only bound: payload (m) × reach (L) → payload factor.

Left:  PF(m, L) surface — best-case payload / actuator mass.
Right: the same surface as actuator mass M = m / PF, which keeps payload off
       the output axis (PF = m / M shares m with the x-axis, so real-arm PF vs
       payload carries a built-in correlation; M vs payload does not).

Surfaces come from the full sizing model (6-DOF, pooled "all" actuators); the
power-law equation is printed for reference. Published arms (whole-robot mass)
are overlaid and sit below the bound because they include structure.

Output: robot_arm_payload_ratio_surface.html (interactive, rotate / zoom)
"""

import os

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import arm_mass_model as am

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "robot_arm_payload_ratio_surface.html")
BG, FG, GRID = "#0a1628", "#e8f4fc", "#2a4060"
TYPE_COLORS = {"collaborative": "#199e70", "industrial": "#d95926", "research": "#a78bfa", "hobby": "#3987e5"}

PAYLOADS = tuple(np.geomspace(1.0, 20.0, 15))
REACHES = tuple(np.round(np.linspace(0.25, 3.5, 27), 3))


def main():
    sweep = am.payload_ratio_sweep(payloads=PAYLOADS, reaches=REACHES)
    grid = sweep.pivot(index="reach_m", columns="payload_kg", values="payload_ratio")
    L, m = grid.index.to_numpy(), grid.columns.to_numpy()
    pf = grid.to_numpy()
    mass = m[None, :] / pf

    fit = am.fit_payload_ratio_equation()
    c = fit["coef"]
    eq = am.equation_string(fit)
    eq_m = f"M = {1/np.exp(c[0]):.3f} · m^{1-c[1]:.3f} · L^{-c[2]:.3f}"
    print(eq, "\n" + eq_m)

    arms = am.load_arm_catalog()
    arms = arms[arms["Payload_kg"].between(0.7, 28) & (arms["Reach_m"] <= 3.6)]

    fig = make_subplots(rows=1, cols=2, specs=[[{"type": "scene"}, {"type": "scene"}]],
                        subplot_titles=(f"Payload factor  ·  {eq}", f"Actuator mass  ·  {eq_m}"),
                        horizontal_spacing=0.02)
    hover = "m %{x:.1f} kg<br>L %{y:.2f} m<br>%{z:.2f}<extra>bound</extra>"
    fig.add_trace(go.Surface(x=m, y=L, z=pf, colorscale="Viridis", opacity=0.9, showscale=False,
                             hovertemplate=hover, contours=dict(z=dict(show=True, color="#ffffff", width=1,
                             start=0.25, end=5, size=0.25))), 1, 1)
    fig.add_trace(go.Surface(x=m, y=L, z=mass, colorscale="Plasma", opacity=0.9, showscale=False,
                             hovertemplate=hover.replace("%{z:.2f}", "%{z:.1f} kg"),
                             contours=dict(z=dict(show=True, color="#ffffff", width=1))), 1, 2)

    for typ, color in TYPE_COLORS.items():
        d = arms[arms["Type"] == typ]
        txt = d["MFG"].astype(str) + " " + d["Name"].astype(str)
        for col, z, unit in ((1, d["Payload_Ratio"], ""), (2, d["Weight_kg"], " kg")):
            fig.add_trace(go.Scatter3d(
                x=d["Payload_kg"], y=d["Reach_m"], z=z, mode="markers", name=typ, legendgroup=typ,
                showlegend=col == 1, marker=dict(size=3, color=color, opacity=0.8), text=txt,
                hovertemplate="%{text}<br>m %{x:g} kg · L %{y:.2f} m<br>%{z:.2f}" + unit + "<extra></extra>"),
                1, col)

    axis = dict(backgroundcolor=BG, gridcolor=GRID, color=FG, showbackground=True)
    for i, ztitle in ((1, "payload factor"), (2, "mass (kg)  ·  arms = whole robot")):
        fig.update_layout(**{f"scene{'' if i == 1 else i}": dict(
            xaxis=dict(axis, title="payload m (kg)", type="log"),
            yaxis=dict(axis, title="reach L (m)"),
            zaxis=dict(axis, title=ztitle, type="log" if i == 2 else "linear"),
            camera=dict(eye=dict(x=-1.6, y=-1.6, z=0.9)), aspectmode="cube")})
    fig.update_layout(
        title=dict(text="Actuator-only bound in 3-D  ·  6-DOF, pooled actuators, SF 1.0  ·  "
                        "dots = published arms (0.7–28 kg)", x=0.5, font=dict(color="#00d4ff", size=16)),
        paper_bgcolor=BG, font=dict(color=FG), height=760, margin=dict(l=0, r=0, t=80, b=0),
        legend=dict(bgcolor="#121f36", bordercolor=GRID, borderwidth=1, x=0.01, y=0.02))
    fig.update_annotations(font=dict(color=FG, size=13))
    fig.write_html(OUT, include_plotlyjs="cdn")
    print(f"Wrote {OUT}")
    plot_static(m, L, pf, mass, arms, eq, eq_m)


def plot_static(m, L, pf, mass, arms, eq, eq_m):
    """Matplotlib snapshot of the same two surfaces (log10 payload axis)."""
    import matplotlib.pyplot as plt

    out = OUT.replace(".html", ".png")
    X, Y = np.meshgrid(np.log10(m), L)
    fig = plt.figure(figsize=(17, 7.5), facecolor=BG)
    panels = ((pf, arms["Payload_Ratio"], "payload factor", eq, "viridis", False),
              (mass, arms["Weight_kg"], "log10 mass (kg)", eq_m, "plasma", True))
    for i, (Z, za, zlabel, title, cmap, logz) in enumerate(panels, 1):
        ax = fig.add_subplot(1, 2, i, projection="3d", facecolor=BG)
        Zp, zap = (np.log10(Z), np.log10(za)) if logz else (Z, za)
        ax.plot_surface(X, Y, Zp, cmap=cmap, alpha=0.75, linewidth=0, antialiased=True)
        ax.contour(X, Y, Zp, levels=10, colors="white", linewidths=0.6, alpha=0.7)
        for typ, color in TYPE_COLORS.items():
            sel = arms["Type"] == typ
            ax.scatter(np.log10(arms.loc[sel, "Payload_kg"]), arms.loc[sel, "Reach_m"],
                       zap[sel], s=7, c=color, depthshade=False, label=typ if i == 1 else None)
        ax.set_xticks(np.log10([1, 2, 5, 10, 20]), ["1", "2", "5", "10", "20"])
        if logz:
            ticks = [1, 3, 10, 30, 100, 300]
            ax.set_zticks(np.log10(ticks), [str(t) for t in ticks])
            zlabel = "mass (kg, log)"
        ax.set_xlabel("payload m (kg, log)", color=FG)
        ax.set_ylabel("reach L (m)", color=FG)
        ax.set_zlabel(zlabel, color=FG)
        ax.set_title(title, color="#00d4ff", fontsize=12, family="monospace")
        ax.view_init(elev=22, azim=-40)
        ax.tick_params(colors="#6b8ba4")
        for a in (ax.xaxis, ax.yaxis, ax.zaxis):
            a.set_pane_color((0.07, 0.12, 0.21, 1))
            a._axinfo["grid"]["color"] = GRID
    fig.legend(loc="lower center", ncol=4, facecolor="#121f36", edgecolor=GRID, labelcolor=FG, markerscale=2.5)
    fig.suptitle("Actuator-only bound in 3-D  ·  6-DOF, pooled actuators, SF 1.0  ·  dots = published arms "
                 "(whole-robot mass)", color="#00d4ff", fontsize=14, fontweight="bold")
    plt.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(out, dpi=130, facecolor=BG)
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
