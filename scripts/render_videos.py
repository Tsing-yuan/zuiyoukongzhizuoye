"""Generate 4 publication-grade physics animations (HD MP4 + optimized GitHub GIFs).

Videos produced under `videos/`:
1. `01_slip_nominal_orbit.{mp4,gif}`   — Articulated SLIP monopod hopping 4 nominal strides with
                                         helical spring, animated GRF vector & friction cone,
                                         Poincare apex markers, and live energy conservation.
2. `02_adfc_mpc_friction_cone.{mp4,gif}` — Split-screen race under large acceleration (dv0=-0.8, mu=0.45):
                                           Static-Cone MPC breaches liftoff friction cone (0.517 > 0.45)
                                           while Proposed ADFC-MPC stays strictly feasible (0.360 <= 0.45).
3. `03_active_stiffness_terrain.{mp4,gif}` — Split-screen -5 cm terrain drop + live (y_a, v_x) phase plane:
                                             Passive 1-input trapped on E*+4.905 J vs Proposed Active 2-input
                                             stiffness modulation crossing energy manifolds orthogonally.
4. `04_care_zoh_vs_dare_instability.{mp4,gif}` — Animated sampling-period sweep Ts in [0.006, 0.092] s:
                                                 complex z-plane pole migration piercing z=-1 at Ts,crit=0.05635 s
                                                 paired with live closed-loop time-domain response.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.animation import FuncAnimation, FFMpegWriter
import numpy as np
from scipy.linalg import expm, solve_discrete_are

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import slip_model  # noqa: E402

DATA_PATH = ROOT / "data" / "all_results.json"
VID_DIR = ROOT / "videos"
VID_DIR.mkdir(parents=True, exist_ok=True)

# IEEE / MIT-studio clean academic palette
BG = "#FAFBFD"
PANEL_BG = "#FFFFFF"
NAVY = "#1B365D"
TEAL = "#0E9F6E"
CORAL = "#DC2626"
AMBER = "#D97706"
SLATE = "#475569"
LIGHT_GRID = "#E2E8F0"
GROUND_FILL = "#E2E8F0"
GROUND_EDGE = "#334155"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "Liberation Sans", "Nimbus Sans", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "axes.facecolor": PANEL_BG,
    "figure.facecolor": BG,
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "text.color": "#0F172A",
})


def make_helical_spring(
    x_foot: float, y_foot: float, x_hip: float, y_hip: float, n_coils: int = 8, width: float = 0.028
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (xs, ys) coordinates of a clean 2D coiled helical leg spring from foot to CoM."""
    dx, dy = x_hip - x_foot, y_hip - y_foot
    L = float(np.hypot(dx, dy))
    if L < 1e-6:
        return np.array([x_foot, x_hip]), np.array([y_foot, y_hip])
    ux, uy = dx / L, dy / L
    nx, ny = -uy, ux

    # Straight end rods (16% each end) + zig-zag coils in middle 68%
    pts_s = [0.0, 0.16]
    pts_w = [0.0, 0.0]
    for k in range(n_coils):
        s_a = 0.16 + 0.68 * (k + 0.25) / n_coils
        s_b = 0.16 + 0.68 * (k + 0.75) / n_coils
        pts_s.extend([s_a, s_b])
        pts_w.extend([width, -width])
    pts_s.extend([0.84, 1.0])
    pts_w.extend([0.0, 0.0])

    s_arr = np.array(pts_s) * L
    w_arr = np.array(pts_w)
    xs = x_foot + ux * s_arr + nx * w_arr
    ys = y_foot + uy * s_arr + ny * w_arr
    return xs, ys


def build_multistep_continuous_trace(
    p: slip_model.SLIPParams,
    y_apex_0: float,
    vx_0: float,
    alphas_rad: List[float],
    dks: List[float] | None = None,
    dy_grounds: List[float] | None = None,
    dt: float = 0.0004,
) -> dict:
    """Stitch continuous-time RK4 SLIP steps into a single world-coordinate trajectory."""
    n_steps = len(alphas_rad)
    if dks is None:
        dks = [0.0] * n_steps
    if dy_grounds is None:
        dy_grounds = [0.0] * n_steps

    t_all, x_all, y_all, vx_all, vy_all = [], [], [], [], []
    fx_all, fz_all, fr_all, l_all, ph_all, e_all = [], [], [], [], [], []
    xf_all, yg_all, alpha_all, dk_all, step_idx_all = [], [], [], [], []
    apex_pts: List[Tuple[float, float, float]] = []
    ground_segments: List[Tuple[float, float, float]] = []

    t_off = 0.0
    x_off = 0.0
    y_g_abs = 0.0
    y_a = y_apex_0
    vx = vx_0

    for k in range(n_steps):
        dyg = float(dy_grounds[k])
        dk = float(dks[k])
        alpha = float(alphas_rad[k])

        res = slip_model.simulate_step_rk4(
            y_a, vx, alpha, p, dk=dk, dy_ground=dyg, dt=dt, record_traj=True
        )
        if not res["ok"]:
            break
        tr = res["traj"]
        t_seg = np.asarray(tr["t"], dtype=float) + t_off
        x_seg = np.asarray(tr["x"], dtype=float) + x_off
        y_seg = np.asarray(tr["y"], dtype=float) + y_g_abs
        xf_abs = float(res["x_foot"]) + x_off
        yg_step_abs = y_g_abs + dyg

        # Downsample stride mildly (~160 samples/step) for smooth interpolation
        idx = np.linspace(0, len(t_seg) - 1, min(len(t_seg), 240)).astype(int)
        t_all.append(t_seg[idx])
        x_all.append(x_seg[idx])
        y_all.append(y_seg[idx])
        vx_all.append(np.asarray(tr["vx"], dtype=float)[idx])
        vy_all.append(np.asarray(tr["vy"], dtype=float)[idx])
        fx_all.append(np.asarray(tr["Fx"], dtype=float)[idx])
        fz_all.append(np.asarray(tr["Fz"], dtype=float)[idx])
        fr_all.append(np.asarray(tr["friction_ratio"], dtype=float)[idx])
        l_all.append(np.asarray(tr["l"], dtype=float)[idx])
        ph_all.append(np.asarray(tr["phase"], dtype=int)[idx])
        e_all.append(np.asarray(tr["E"], dtype=float)[idx])
        xf_all.append(np.full(len(idx), xf_abs))
        yg_all.append(np.full(len(idx), yg_step_abs))
        alpha_all.append(np.full(len(idx), alpha))
        dk_all.append(np.full(len(idx), dk))
        step_idx_all.append(np.full(len(idx), k, dtype=int))

        apex_pts.append((float(x_seg[0]), float(y_seg[0]), float(vx)))
        ground_segments.append((float(x_seg[0]), float(x_seg[-1]), yg_step_abs))

        t_off = float(t_seg[-1])
        x_off = float(x_seg[-1])
        y_g_abs = yg_step_abs
        # Next apex height relative to new ground surface
        y_a = float(res["y_apex_next"])
        vx = float(res["vx_next"])

    apex_pts.append((float(x_all[-1][-1]), float(y_all[-1][-1]), float(vx)))

    return {
        "t": np.concatenate(t_all),
        "x": np.concatenate(x_all),
        "y": np.concatenate(y_all),
        "vx": np.concatenate(vx_all),
        "vy": np.concatenate(vy_all),
        "Fx": np.concatenate(fx_all),
        "Fz": np.concatenate(fz_all),
        "fr": np.concatenate(fr_all),
        "l": np.concatenate(l_all),
        "phase": np.concatenate(ph_all),
        "E": np.concatenate(e_all),
        "xf": np.concatenate(xf_all),
        "yg": np.concatenate(yg_all),
        "alpha": np.concatenate(alpha_all),
        "dk": np.concatenate(dk_all),
        "step": np.concatenate(step_idx_all),
        "apex_pts": apex_pts,
        "ground_segments": ground_segments,
    }


def save_mp4_and_gif(anim: FuncAnimation, base_name: str, fps: int = 24, gif_width: int = 960) -> None:
    mp4_path = VID_DIR / f"{base_name}.mp4"
    gif_path = VID_DIR / f"{base_name}.gif"
    writer = FFMpegWriter(
        fps=fps,
        codec="libx264",
        bitrate=2400,
        extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
    )
    anim.save(str(mp4_path), writer=writer, dpi=120)
    # Convert MP4 -> crisp high-quality palette-optimized GIF for GitHub README auto-play
    pal = VID_DIR / f"_pal_{base_name}.png"
    vf_scale = f"fps={min(fps, 18)},scale={gif_width}:-1:flags=lanczos"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(mp4_path), "-vf", f"{vf_scale},palettegen=stats_mode=diff", str(pal)],
        check=True,
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error", "-i", str(mp4_path), "-i", str(pal),
            "-lavfi", f"{vf_scale}[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=3",
            str(gif_path),
        ],
        check=True,
    )
    pal.unlink(missing_ok=True)
    print(f"[ok] {mp4_path.name} ({mp4_path.stat().st_size/1024:.0f} KB) | {gif_path.name} ({gif_path.stat().st_size/1024:.0f} KB)")


def sample_at_times(tr: dict, t_grid: np.ndarray) -> dict:
    """Nearest/linear resampling of stitched trace onto uniform animation frame times."""
    t_src = tr["t"]
    idxs = np.searchsorted(t_src, t_grid, side="left")
    idxs = np.clip(idxs, 0, len(t_src) - 1)
    out = {"t": t_grid}
    for k in ["x", "y", "vx", "vy", "Fx", "Fz", "fr", "l", "E", "xf", "yg", "alpha", "dk"]:
        out[k] = np.interp(t_grid, t_src, tr[k])
    out["phase"] = tr["phase"][idxs]
    out["step"] = tr["step"][idxs]
    return out


# ==============================================================================
# VIDEO 1: Nominal SLIP Periodic Orbit + GRF / Friction Cone / Energy
# ==============================================================================
def render_video_1(data: dict, p: slip_model.SLIPParams) -> None:
    po = data["exp1_periodic_orbit"]["periodic_orbit"]
    a_star = float(po["alpha_star_rad"])
    mu_req = float(po["mu_req"])
    E_star = float(p.m * p.g * p.y_apex_star + 0.5 * p.m * p.vx_star ** 2)

    tr = build_multistep_continuous_trace(p, p.y_apex_star, p.vx_star, [a_star] * 4)
    n_frames = 144  # 6 seconds at 24 fps (slow-mo ~0.3x real time so spring dynamics shine!)
    t_grid = np.linspace(0.0, float(tr["t"][-1]), n_frames)
    S = sample_at_times(tr, t_grid)

    fig = plt.figure(figsize=(11.5, 5.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.45, 1.0], height_ratios=[1.05, 0.95], wspace=0.25, hspace=0.34)
    ax_s = fig.add_subplot(gs[:, 0])
    ax_g = fig.add_subplot(gs[0, 1])
    ax_e = fig.add_subplot(gs[1, 1])

    # Static styling for Stage
    ax_s.set_title("Hybrid SLIP Periodic Hopping (Slow-Motion 0.3x)", fontsize=11.5, fontweight="bold", pad=8)
    ax_s.set_xlabel("World Horizontal Position x [m]", fontsize=9.5)
    ax_s.set_ylabel("Height y [m]", fontsize=9.5)
    ax_s.set_ylim(-0.08, 0.74)
    ax_s.grid(True, color=LIGHT_GRID, linewidth=0.7)
    ax_s.spines["top"].set_visible(False)
    ax_s.spines["right"].set_visible(False)
    ax_s.axhline(0.0, color=GROUND_EDGE, linewidth=2.0, zorder=2)
    ax_s.axhspan(-0.08, 0.0, color=GROUND_FILL, alpha=0.75, zorder=1)
    ax_s.axhline(p.y_apex_star, color=SLATE, linestyle="--", linewidth=0.9, alpha=0.55)

    trail_line, = ax_s.plot([], [], color=NAVY, linewidth=2.0, alpha=0.85, zorder=3)
    spring_line, = ax_s.plot([], [], color=NAVY, linewidth=2.3, solid_capstyle="round", zorder=5)
    foot_dot, = ax_s.plot([], [], "o", color=GROUND_EDGE, markersize=6.5, zorder=6)
    com_circle = patches.Circle((0, 0), 0.038, facecolor=NAVY, edgecolor="#FFFFFF", linewidth=1.8, zorder=7)
    ax_s.add_patch(com_circle)
    cone_poly = patches.Polygon([[0, 0], [0, 0], [0, 0]], closed=True, facecolor=TEAL, alpha=0.14, edgecolor=TEAL, linestyle="--", linewidth=1.0, zorder=2)
    ax_s.add_patch(cone_poly)
    grf_line, = ax_s.plot([], [], color=CORAL, linewidth=2.8, zorder=8)
    grf_head, = ax_s.plot([], [], "^", color=CORAL, markersize=7, zorder=8)
    apex_scatter, = ax_s.plot([], [], "*", color=AMBER, markersize=10, markeredgecolor=NAVY, markeredgewidth=0.6, zorder=8)
    phase_badge = ax_s.text(
        0.025, 0.94, "", transform=ax_s.transAxes, fontsize=9.2, fontweight="bold",
        va="top", bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFFFFF", edgecolor="#CBD5E1", alpha=0.92),
    )

    # Top-right: GRF Fz & |Fx/Fz|
    ax_g.set_title("Ground Reaction Force & Friction Ratio", fontsize=10.5, fontweight="bold", pad=6)
    ax_g.set_xlim(0, float(t_grid[-1]))
    ax_g.set_ylim(-15, 510)
    ax_g.set_ylabel(r"$F_z$ [N]", fontsize=9, color=NAVY)
    ax_g.grid(True, color=LIGHT_GRID, linewidth=0.6)
    ax_g.spines["top"].set_visible(False)
    ax_gt = ax_g.twinx()
    ax_gt.set_ylim(-0.02, 0.45)
    ax_gt.set_ylabel(r"$|F_x/F_z|$", fontsize=9, color=CORAL)
    ax_gt.spines["top"].set_visible(False)
    ax_gt.axhline(mu_req, color=CORAL, linestyle="--", linewidth=1.0, alpha=0.75)
    ax_gt.text(float(t_grid[-1]) * 0.98, mu_req + 0.015, rf"$\mu_{{\mathrm{{req}}}}={mu_req:.3f}=\tan\alpha^*$",
               ha="right", fontsize=8.0, color=CORAL)
    fz_line, = ax_g.plot([], [], color=NAVY, linewidth=1.8, label=r"$F_z(t)$")
    fr_line, = ax_gt.plot([], [], color=CORAL, linewidth=1.7, label=r"$|F_x/F_z|$")

    # Bottom-right: Mechanical Energy Conservation
    ax_e.set_title("Mechanical Energy Conservation", fontsize=10.5, fontweight="bold", pad=6)
    ax_e.set_xlim(0, float(t_grid[-1]))
    ax_e.set_ylim(75.5, 78.3)
    ax_e.set_xlabel("Time t [s]", fontsize=9.5)
    ax_e.set_ylabel("Total Energy E [J]", fontsize=9)
    ax_e.grid(True, color=LIGHT_GRID, linewidth=0.6)
    ax_e.spines["top"].set_visible(False)
    ax_e.spines["right"].set_visible(False)
    ax_e.axhline(E_star, color=SLATE, linestyle=":", linewidth=1.0)
    e_line, = ax_e.plot([], [], color=TEAL, linewidth=2.0)
    e_txt = ax_e.text(0.97, 0.14, "", transform=ax_e.transAxes, ha="right", fontsize=8.5,
                      color=TEAL, fontweight="bold")

    ax_pts_x = [pt[0] for pt in tr["apex_pts"]]
    ax_pts_y = [pt[1] for pt in tr["apex_pts"]]

    def update(i: int):
        x, y = float(S["x"][i]), float(S["y"][i])
        ph = int(S["phase"][i])
        xf = float(S["xf"][i])
        al = float(S["alpha"][i])
        fz, fx, fr = float(S["Fz"][i]), float(S["Fx"][i]), float(S["fr"][i])

        # Scrolling camera centered smoothly on CoM
        win = 1.45
        cx = max(0.55, x)
        ax_s.set_xlim(cx - win * 0.45, cx + win * 0.55)
        ax_s.set_aspect("equal", adjustable="box")

        trail_line.set_data(S["x"][: i + 1], S["y"][: i + 1])
        com_circle.center = (x, y)

        if ph == 1:
            # Stance: spring anchored to foot, GRF & friction cone visible
            comp = max(0.0, (p.l0 - float(S["l"][i])) / (p.l0 - 0.39))
            sx, sy = make_helical_spring(xf, 0.0, x, y, n_coils=8, width=0.026)
            spring_line.set_data(sx, sy)
            spring_line.set_color(CORAL if comp > 0.65 else (AMBER if comp > 0.25 else NAVY))
            foot_dot.set_data([xf], [0.0])

            # Friction cone wedge of height 0.28 m at mu_req
            h_c = 0.26
            cone_poly.set_xy([[xf, 0.0], [xf - mu_req * h_c, h_c], [xf + mu_req * h_c, h_c]])
            cone_poly.set_visible(True)

            # Scaled GRF arrow (435 N -> 0.30 m)
            sc = 0.30 / 440.0
            gx, gy = xf + fx * sc, fz * sc
            grf_line.set_data([xf, gx], [0.0, gy])
            grf_head.set_data([gx], [gy])
            phase_badge.set_text(f"STANCE  |  t = {S['t'][i]:.3f} s  |  Fz = {fz:.0f} N ({fz/(p.m*p.g):.2f} BW)")
            phase_badge.set_color(CORAL if comp > 0.65 else NAVY)
        else:
            # Flight: leg pre-positioned at touchdown angle alpha*
            fx_virt = x + p.l0 * np.sin(al)
            fy_virt = y - p.l0 * np.cos(al)
            sx, sy = make_helical_spring(fx_virt, fy_virt, x, y, n_coils=8, width=0.022)
            spring_line.set_data(sx, sy)
            spring_line.set_color(SLATE)
            foot_dot.set_data([fx_virt], [fy_virt])
            cone_poly.set_visible(False)
            grf_line.set_data([], [])
            grf_head.set_data([], [])
            phase_badge.set_text(f"FLIGHT  |  t = {S['t'][i]:.3f} s  |  vx = {S['vx'][i]:.2f} m/s")
            phase_badge.set_color(NAVY)

        vis_ax = [(ax_pts_x[k], ax_pts_y[k]) for k in range(len(ax_pts_x)) if ax_pts_x[k] <= x + 0.01]
        if vis_ax:
            apex_scatter.set_data([v[0] for v in vis_ax], [v[1] for v in vis_ax])

        fz_line.set_data(S["t"][: i + 1], S["Fz"][: i + 1])
        fr_line.set_data(S["t"][: i + 1], S["fr"][: i + 1])
        e_line.set_data(S["t"][: i + 1], S["E"][: i + 1])
        rel_e = abs(float(S["E"][i]) - E_star) / E_star
        e_txt.set_text(f"E* = {E_star:.3f} J  |  |ΔE|/E* = {rel_e:.1e}")
        return trail_line, spring_line, foot_dot, com_circle, cone_poly, grf_line, grf_head, apex_scatter, fz_line, fr_line, e_line, phase_badge, e_txt

    fig.subplots_adjust(left=0.06, right=0.93, top=0.91, bottom=0.11)
    anim = FuncAnimation(fig, update, frames=n_frames, blit=False)
    save_mp4_and_gif(anim, "01_slip_nominal_orbit", fps=24, gif_width=940)
    plt.close(fig)


# ==============================================================================
# VIDEO 2: Split-Screen ADFC-MPC vs Static-Cone MPC (Liftoff Slip Prevention)
# ==============================================================================
def render_video_2(data: dict, p: slip_model.SLIPParams) -> None:
    rows = data["exp6_friction_cone_adfc_mpc"]["five_controller_comparison"]
    base_row = next(r for r in rows if abs(r["mu"] - 0.45) < 1e-6 and r["dv0"] < 0 and r["controller"] == "4_static_cone_mpc")
    ours_row = next(r for r in rows if abs(r["mu"] - 0.45) < 1e-6 and r["dv0"] < 0 and r["controller"] == "5_adfc_mpc_ours")

    mu_lim = 0.45
    n_hops = 5
    y0, vx0 = float(base_row["y_apex_0"]), float(base_row["vx_0"])
    tr_base = build_multistep_continuous_trace(p, y0, vx0, [np.deg2rad(a) for a in base_row["alpha_deg"][:n_hops]])
    tr_ours = build_multistep_continuous_trace(p, y0, vx0, [np.deg2rad(a) for a in ours_row["alpha_deg"][:n_hops]])

    t_end = min(float(tr_base["t"][-1]), float(tr_ours["t"][-1]))
    n_frames = 144
    t_grid = np.linspace(0.0, t_end, n_frames)
    Sb = sample_at_times(tr_base, t_grid)
    So = sample_at_times(tr_ours, t_grid)

    fig = plt.figure(figsize=(12.0, 6.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 0.85], wspace=0.22, hspace=0.34)
    ax_b = fig.add_subplot(gs[0, 0])
    ax_o = fig.add_subplot(gs[0, 1])
    ax_fr = fig.add_subplot(gs[1, 0])
    ax_vx = fig.add_subplot(gs[1, 1])

    def setup_stage(ax, title, col):
        ax.set_title(title, fontsize=11.0, fontweight="bold", color=col, pad=7)
        ax.set_ylim(-0.08, 0.82)
        ax.set_ylabel("Height y [m]", fontsize=9)
        ax.grid(True, color=LIGHT_GRID, linewidth=0.65)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.axhline(0.0, color=GROUND_EDGE, linewidth=2.0, zorder=2)
        ax.axhspan(-0.08, 0.0, color=GROUND_FILL, alpha=0.75, zorder=1)

    setup_stage(ax_b, "Baseline: Static-Cone MPC (Liftoff Slip Breach)", CORAL)
    setup_stage(ax_o, "Proposed: ADFC-MPC (Zero Violations, Lower Cost)", TEAL)

    def make_hopper_artists(ax, accent):
        trail, = ax.plot([], [], color=accent, linewidth=2.0, alpha=0.82, zorder=3)
        spr, = ax.plot([], [], color=NAVY, linewidth=2.2, zorder=5)
        ft, = ax.plot([], [], "o", color=GROUND_EDGE, markersize=6, zorder=6)
        com = patches.Circle((0, 0), 0.036, facecolor=accent, edgecolor="#FFFFFF", linewidth=1.6, zorder=7)
        ax.add_patch(com)
        cone = patches.Polygon([[0, 0], [0, 0], [0, 0]], closed=True, facecolor=TEAL, alpha=0.14, edgecolor=TEAL, linestyle="--", linewidth=1.0, zorder=2)
        ax.add_patch(cone)
        grf, = ax.plot([], [], color=NAVY, linewidth=2.6, zorder=8)
        badge = ax.text(
            0.025, 0.94, "", transform=ax.transAxes, fontsize=8.8, fontweight="bold", va="top",
            bbox=dict(boxstyle="round,pad=0.32", facecolor="#FFFFFF", edgecolor="#CBD5E1", alpha=0.94),
        )
        return dict(trail=trail, spr=spr, ft=ft, com=com, cone=cone, grf=grf, badge=badge)

    ab = make_hopper_artists(ax_b, CORAL)
    ao = make_hopper_artists(ax_o, TEAL)

    # Bottom-left: Instantaneous friction ratio |Fx/Fz|
    ax_fr.set_title(r"Instantaneous Friction Ratio $|F_x(t)/F_z(t)|$ vs. $\mu = 0.45$", fontsize=10.2, fontweight="bold", pad=6)
    ax_fr.set_xlim(0, t_end)
    ax_fr.set_ylim(-0.02, 0.60)
    ax_fr.set_xlabel("Time t [s]", fontsize=9)
    ax_fr.set_ylabel(r"$|F_x/F_z|$", fontsize=9)
    ax_fr.grid(True, color=LIGHT_GRID, linewidth=0.6)
    ax_fr.spines["top"].set_visible(False)
    ax_fr.spines["right"].set_visible(False)
    ax_fr.axhspan(mu_lim, 0.60, color=CORAL, alpha=0.10)
    ax_fr.axhline(mu_lim, color=CORAL, linestyle="--", linewidth=1.3, label=r"Friction limit $\mu=0.45$")
    fr_b_line, = ax_fr.plot([], [], color=CORAL, linewidth=1.9, label="Static-Cone MPC (peak 0.517)")
    fr_o_line, = ax_fr.plot([], [], color=TEAL, linewidth=2.1, label="ADFC-MPC (peak 0.360)")
    ax_fr.legend(loc="upper right", fontsize=8.0, frameon=True, framealpha=0.92)

    # Bottom-right: Horizontal velocity tracking
    ax_vx.set_title(r"Horizontal Velocity Tracking ($\delta v_0 = -0.8\,\mathrm{m/s} \to v_x^* = 2.0\,\mathrm{m/s}$)", fontsize=10.2, fontweight="bold", pad=6)
    ax_vx.set_xlim(0, t_end)
    ax_vx.set_ylim(1.10, 2.38)
    ax_vx.set_xlabel("Time t [s]", fontsize=9)
    ax_vx.set_ylabel(r"$v_x(t)$ [m/s]", fontsize=9)
    ax_vx.grid(True, color=LIGHT_GRID, linewidth=0.6)
    ax_vx.spines["top"].set_visible(False)
    ax_vx.spines["right"].set_visible(False)
    ax_vx.axhline(p.vx_star, color=SLATE, linestyle="--", linewidth=1.0, label=r"Target $v_x^*=2.0$ m/s")
    vx_b_line, = ax_vx.plot([], [], color=CORAL, linewidth=1.9, label=f"Static-Cone MPC (J={base_row['J_total']:.3f})")
    vx_o_line, = ax_vx.plot([], [], color=TEAL, linewidth=2.1, label=f"ADFC-MPC (J={ours_row['J_total']:.3f})")
    ax_vx.legend(loc="lower right", fontsize=8.0, frameon=True, framealpha=0.92)

    slip_seen_b = [False]

    def draw_one(ax, art, S, i, is_base):
        x, y = float(S["x"][i]), float(S["y"][i])
        ph = int(S["phase"][i])
        xf = float(S["xf"][i])
        al = float(S["alpha"][i])
        fz, fx, fr = float(S["Fz"][i]), float(S["Fx"][i]), float(S["fr"][i])

        win = 1.38
        cx = max(0.50, x)
        ax.set_xlim(cx - win * 0.45, cx + win * 0.55)
        ax.set_aspect("equal", adjustable="box")

        art["trail"].set_data(S["x"][: i + 1], S["y"][: i + 1])
        art["com"].center = (x, y)

        if ph == 1:
            sx, sy = make_helical_spring(xf, 0.0, x, y, n_coils=8, width=0.025)
            art["spr"].set_data(sx, sy)
            art["ft"].set_data([xf], [0.0])
            h_c = 0.28
            art["cone"].set_xy([[xf, 0.0], [xf - mu_lim * h_c, h_c], [xf + mu_lim * h_c, h_c]])
            art["cone"].set_visible(True)
            breach = fr > mu_lim
            if breach and is_base:
                slip_seen_b[0] = True
            art["cone"].set_facecolor(CORAL if breach else TEAL)
            art["cone"].set_edgecolor(CORAL if breach else TEAL)
            art["cone"].set_alpha(0.28 if breach else 0.14)
            art["spr"].set_color(CORAL if breach else NAVY)

            sc = 0.30 / 480.0
            art["grf"].set_data([xf, xf + fx * sc], [0.0, fz * sc])
            art["grf"].set_color(CORAL if breach else (NAVY if is_base else TEAL))

            if breach:
                art["badge"].set_text(f"LIFTOFF SLIP!  |Fx/Fz| = {fr:.3f} > {mu_lim:.2f}")
                art["badge"].set_color(CORAL)
                art["badge"].get_bbox_patch().set_facecolor("#FEF2F2")
                art["badge"].get_bbox_patch().set_edgecolor(CORAL)
            else:
                lbl = "SLIPPED ON STEP 0" if (is_base and slip_seen_b[0]) else "INSIDE CONE"
                art["badge"].set_text(f"{lbl}  |  |Fx/Fz| = {fr:.3f} <= {mu_lim:.2f}")
                art["badge"].set_color(AMBER if (is_base and slip_seen_b[0]) else TEAL)
                art["badge"].get_bbox_patch().set_facecolor("#FFFFFF")
                art["badge"].get_bbox_patch().set_edgecolor("#CBD5E1")
        else:
            fx_v = x + p.l0 * np.sin(al)
            fy_v = y - p.l0 * np.cos(al)
            sx, sy = make_helical_spring(fx_v, fy_v, x, y, n_coils=8, width=0.022)
            art["spr"].set_data(sx, sy)
            art["spr"].set_color(SLATE)
            art["ft"].set_data([fx_v], [fy_v])
            art["cone"].set_visible(False)
            art["grf"].set_data([], [])
            status = "SLIPPED ON STEP 0" if (is_base and slip_seen_b[0]) else ("FEASIBLE (0 SLIPS)" if not is_base else "FLIGHT")
            art["badge"].set_text(f"{status}  |  vx = {S['vx'][i]:.2f} m/s")
            art["badge"].set_color(CORAL if (is_base and slip_seen_b[0]) else (TEAL if not is_base else NAVY))
            art["badge"].get_bbox_patch().set_facecolor("#FFFFFF")
            art["badge"].get_bbox_patch().set_edgecolor("#CBD5E1")

    def update(i: int):
        if i == 0:
            slip_seen_b[0] = False
        draw_one(ax_b, ab, Sb, i, True)
        draw_one(ax_o, ao, So, i, False)
        fr_b_line.set_data(t_grid[: i + 1], Sb["fr"][: i + 1])
        fr_o_line.set_data(t_grid[: i + 1], So["fr"][: i + 1])
        vx_b_line.set_data(t_grid[: i + 1], Sb["vx"][: i + 1])
        vx_o_line.set_data(t_grid[: i + 1], So["vx"][: i + 1])
        return fr_b_line, fr_o_line, vx_b_line, vx_o_line

    fig.subplots_adjust(left=0.06, right=0.97, top=0.92, bottom=0.09)
    anim = FuncAnimation(fig, update, frames=n_frames, blit=False)
    save_mp4_and_gif(anim, "02_adfc_mpc_friction_cone", fps=24, gif_width=960)
    plt.close(fig)


# ==============================================================================
# VIDEO 3: Terrain Step Drop (-5 cm) — Passive Trapped vs Active Stiffness
# ==============================================================================
def render_video_3(data: dict, p: slip_model.SLIPParams) -> None:
    e8 = data["exp8_terrain_passive_vs_actuated"]["experiment_1_single_step_down"]
    pas = e8["passive_1input"]
    act = e8["actuated_2input"]
    k_step = int(e8["step_at_index"])
    dyg = float(e8["dy_ground_m"])
    n_hops = 10

    dy_seq = [dyg if k == k_step else 0.0 for k in range(n_hops)]
    tr_p = build_multistep_continuous_trace(
        p, p.y_apex_star, p.vx_star,
        [np.deg2rad(a) for a in pas["alpha_deg"][:n_hops]],
        dks=[0.0] * n_hops,
        dy_grounds=dy_seq,
    )
    tr_a = build_multistep_continuous_trace(
        p, p.y_apex_star, p.vx_star,
        [np.deg2rad(a) for a in act["alpha_deg"][:n_hops]],
        dks=list(act["dk_N_per_m"][:n_hops]),
        dy_grounds=dy_seq,
    )

    t_end = min(float(tr_p["t"][-1]), float(tr_a["t"][-1]))
    n_frames = 156
    t_grid = np.linspace(0.0, t_end, n_frames)
    Sp = sample_at_times(tr_p, t_grid)
    Sa = sample_at_times(tr_a, t_grid)

    # Step x location
    x_drop_p = tr_p["ground_segments"][k_step][0]
    x_drop_a = tr_a["ground_segments"][k_step][0]

    fig = plt.figure(figsize=(12.0, 6.0))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.45, 1.0], wspace=0.22, hspace=0.34)
    ax_p = fig.add_subplot(gs[0, 0])
    ax_a = fig.add_subplot(gs[1, 0])
    ax_ph = fig.add_subplot(gs[:, 1])

    def draw_step_ground(ax, x_drop):
        xs_g = [-1.0, x_drop, x_drop, 14.0]
        ys_g = [0.0, 0.0, dyg, dyg]
        ax.plot(xs_g, ys_g, color=GROUND_EDGE, linewidth=2.0, zorder=2)
        ax.fill_between(xs_g, -0.15, ys_g, color=GROUND_FILL, alpha=0.80, zorder=1)
        ax.plot([x_drop, 14.0], [p.y_apex_star + dyg, p.y_apex_star + dyg], color=SLATE, linestyle="--", linewidth=0.9, alpha=0.65)
        ax.plot([-1.0, x_drop], [p.y_apex_star, p.y_apex_star], color=SLATE, linestyle="--", linewidth=0.9, alpha=0.65)
        ax.text(x_drop + 0.04, dyg - 0.055, "Step Drop -5 cm", fontsize=8.0, color=CORAL, fontweight="bold")
        ax.set_ylim(-0.14, 0.72)
        ax.set_ylabel("Height y [m]", fontsize=9)
        ax.grid(True, color=LIGHT_GRID, linewidth=0.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    ax_p.set_title("Passive 1-Input SLIP (Trapped on Shifted Energy Manifold)", fontsize=10.5, fontweight="bold", color=CORAL, pad=6)
    ax_a.set_title("Proposed Active 2-Input SLIP (Extension Stiffness Modulation Δk)", fontsize=10.5, fontweight="bold", color=TEAL, pad=6)
    ax_a.set_xlabel("World Horizontal Position x [m]", fontsize=9.2)
    draw_step_ground(ax_p, x_drop_p)
    draw_step_ground(ax_a, x_drop_a)

    def make_artists(ax, col):
        tr_l, = ax.plot([], [], color=col, linewidth=2.0, alpha=0.85, zorder=3)
        sp_l, = ax.plot([], [], color=NAVY, linewidth=2.2, zorder=5)
        ft_d, = ax.plot([], [], "o", color=GROUND_EDGE, markersize=5.5, zorder=6)
        cm = patches.Circle((0, 0), 0.036, facecolor=col, edgecolor="#FFFFFF", linewidth=1.6, zorder=7)
        ax.add_patch(cm)
        bd = ax.text(
            0.02, 0.92, "", transform=ax.transAxes, fontsize=8.5, fontweight="bold", va="top",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFFFFF", edgecolor="#CBD5E1", alpha=0.93),
        )
        return dict(tr=tr_l, sp=sp_l, ft=ft_d, cm=cm, bd=bd)

    ap = make_artists(ax_p, CORAL)
    aa = make_artists(ax_a, TEAL)

    # Right panel: (y_a, v_x) Phase-Plane Energy Manifolds
    ax_ph.set_title(r"Phase Plane $(y_a,\ v_x)$ & Orthogonal Energy Crossing", fontsize=10.8, fontweight="bold", pad=8)
    ax_ph.set_xlabel(r"Relative Apex Height $y_a$ [m]", fontsize=9.5)
    ax_ph.set_ylabel(r"Apex Horizontal Velocity $v_x$ [m/s]", fontsize=9.5)
    ax_ph.set_xlim(0.555, 0.655)
    ax_ph.set_ylim(1.93, 2.09)
    ax_ph.grid(True, color=LIGHT_GRID, linewidth=0.65)
    ax_ph.spines["top"].set_visible(False)
    ax_ph.spines["right"].set_visible(False)

    E_star = p.m * p.g * p.y_apex_star + 0.5 * p.m * p.vx_star ** 2
    E_shift = E_star + p.m * p.g * abs(dyg)
    vy_grid = np.linspace(1.92, 2.10, 200)
    ya_nom = (E_star - 0.5 * p.m * vy_grid ** 2) / (p.m * p.g)
    ya_sh = (E_shift - 0.5 * p.m * vy_grid ** 2) / (p.m * p.g)
    ax_ph.plot(ya_nom, vy_grid, color=NAVY, linestyle="--", linewidth=1.3, label=rf"Nominal $E^*={E_star:.2f}$ J")
    ax_ph.plot(ya_sh, vy_grid, color=CORAL, linestyle=":", linewidth=1.5, label=rf"Shifted $E^*+4.91$ J")
    ax_ph.plot([p.y_apex_star], [p.vx_star], "*", color=AMBER, markersize=14, markeredgecolor=NAVY, markeredgewidth=0.8, zorder=9, label="Nominal Fixed Point")

    ph_p_line, = ax_ph.plot([], [], "-o", color=CORAL, markersize=5.5, linewidth=1.8, label="Passive 1-Input (trapped)")
    ph_a_line, = ax_ph.plot([], [], "-s", color=TEAL, markersize=5.5, linewidth=2.1, label="Active 2-Input (returns)")
    ph_p_cur, = ax_ph.plot([], [], "o", color=CORAL, markersize=10, markeredgecolor="#FFFFFF", markeredgewidth=1.4, zorder=10)
    ph_a_cur, = ax_ph.plot([], [], "s", color=TEAL, markersize=10, markeredgecolor="#FFFFFF", markeredgewidth=1.4, zorder=10)
    ax_ph.legend(loc="upper right", fontsize=8.0, frameon=True, framealpha=0.94)

    pas_ya = np.array(pas["y_apex"][: n_hops + 1])
    pas_vx = np.array(pas["vx"][: n_hops + 1])
    act_ya = np.array(act["y_apex"][: n_hops + 1])
    act_vx = np.array(act["vx"][: n_hops + 1])

    def update(i: int):
        for ax, art, S, is_act in [(ax_p, ap, Sp, False), (ax_a, aa, Sa, True)]:
            x, y = float(S["x"][i]), float(S["y"][i])
            ph = int(S["phase"][i])
            xf, yg = float(S["xf"][i]), float(S["yg"][i])
            al, dk = float(S["alpha"][i]), float(S["dk"][i])
            k_now = int(S["step"][i])

            win = 2.0
            cx = max(0.75, x)
            ax.set_xlim(cx - win * 0.40, cx + win * 0.60)
            ax.set_aspect("equal", adjustable="box")

            art["tr"].set_data(S["x"][: i + 1], S["y"][: i + 1])
            art["cm"].center = (x, y)

            if ph == 1:
                sx, sy = make_helical_spring(xf, yg, x, y, n_coils=8, width=0.025)
                art["sp"].set_data(sx, sy)
                # Highlight active extension stiffness modulation visually!
                ldot_pos = (i > 0 and S["l"][i] > S["l"][i - 1])
                if is_act and abs(dk) > 20.0 and ldot_pos:
                    art["sp"].set_color("#00B4D8")
                    art["sp"].set_linewidth(3.4)
                else:
                    art["sp"].set_color(NAVY)
                    art["sp"].set_linewidth(2.2)
                art["ft"].set_data([xf], [yg])
            else:
                fx_v = x + p.l0 * np.sin(al)
                fy_v = y - p.l0 * np.cos(al)
                sx, sy = make_helical_spring(fx_v, fy_v, x, y, n_coils=8, width=0.021)
                art["sp"].set_data(sx, sy)
                art["sp"].set_color(SLATE)
                art["sp"].set_linewidth(2.0)
                art["ft"].set_data([fx_v], [fy_v])

            if is_act:
                dy_err = act_ya[min(k_now, n_hops)] - p.y_apex_star
                art["bd"].set_text(f"Step {k_now}  |  Δy_a = {dy_err*100:+.2f} cm  |  Δk = {dk:+.0f} N/m")
                art["bd"].set_color(TEAL if abs(dy_err) < 0.015 else AMBER)
            else:
                dy_err = pas_ya[min(k_now, n_hops)] - p.y_apex_star
                art["bd"].set_text(f"Step {k_now}  |  Δy_a = {dy_err*100:+.2f} cm  (LOCKED AT +5.55 cm)" if k_now > k_step else f"Step {k_now}  |  Δy_a = {dy_err*100:+.2f} cm")
                art["bd"].set_color(CORAL if k_now > k_step else NAVY)

        kp = min(int(Sp["step"][i]) + 1, n_hops)
        ka = min(int(Sa["step"][i]) + 1, n_hops)
        ph_p_line.set_data(pas_ya[: kp + 1], pas_vx[: kp + 1])
        ph_a_line.set_data(act_ya[: ka + 1], act_vx[: ka + 1])
        ph_p_cur.set_data([pas_ya[kp]], [pas_vx[kp]])
        ph_a_cur.set_data([act_ya[ka]], [act_vx[ka]])
        return ph_p_line, ph_a_line, ph_p_cur, ph_a_cur

    fig.subplots_adjust(left=0.06, right=0.97, top=0.92, bottom=0.09)
    anim = FuncAnimation(fig, update, frames=n_frames, blit=False)
    save_mp4_and_gif(anim, "03_active_stiffness_terrain", fps=24, gif_width=960)
    plt.close(fig)


# ==============================================================================
# VIDEO 4: CARE/ZOH Emulation vs Exact DARE — Sampling Period Instability Sweep
# ==============================================================================
def render_video_4(data: dict) -> None:
    e9 = data["exp9_discrete_vs_continuous_lqr"]
    Ac = np.array(e9["setup"]["Ac"], dtype=float)
    Bc = np.array(e9["setup"]["Bc"], dtype=float)
    Qc = np.array(e9["setup"]["Qc"], dtype=float)
    Rc = np.array(e9["setup"]["Rc"], dtype=float)
    x0 = np.array(e9["setup"]["x0"], dtype=float)
    Kc = np.array(e9["continuous_care"]["K_c"], dtype=float)
    Ts_crit = float(e9["critical_sampling_period"]["Ts_crit_s"])

    # Smooth sweep of Ts from 0.006 s to 0.092 s (slowing slightly around Ts_crit = 0.05635 s)
    Ts_vals = np.concatenate([
        np.linspace(0.006, 0.046, 36),
        np.linspace(0.0465, 0.068, 48),
        np.linspace(0.069, 0.092, 36),
    ])
    n_frames = len(Ts_vals)

    # Precompute exact ZOH Ad, Bd, CARE/ZOH poles & exact DARE poles + 2.5s trajectories
    poles_c, poles_d, rho_c, rho_d = [], [], [], []
    trajs_c, trajs_d, times_list = [], [], []
    for Ts in Ts_vals:
        M = np.zeros((3, 3))
        M[:2, :2] = Ac * Ts
        M[:2, 2:3] = Bc * Ts
        EM = expm(M)
        Ad, Bd = EM[:2, :2], EM[:2, 2:3]

        Qd, Rd = Qc * Ts, Rc * Ts
        Pd = solve_discrete_are(Ad, Bd, Qd, Rd)
        Kd = np.linalg.solve(Rd + Bd.T @ Pd @ Bd, Bd.T @ Pd @ Ad)

        Acl_c = Ad - Bd @ Kc
        Acl_d = Ad - Bd @ Kd
        ec = np.linalg.eigvals(Acl_c)
        ed = np.linalg.eigvals(Acl_d)
        poles_c.append(ec)
        poles_d.append(ed)
        rho_c.append(float(np.max(np.abs(ec))))
        rho_d.append(float(np.max(np.abs(ed))))

        n_steps = max(12, int(round(2.4 / Ts)))
        xc = np.zeros((n_steps + 1, 2))
        xd = np.zeros((n_steps + 1, 2))
        xc[0], xd[0] = x0, x0
        for k in range(n_steps):
            xc[k + 1] = np.clip(Acl_c @ xc[k], -1e4, 1e4)
            xd[k + 1] = Acl_d @ xd[k]
        trajs_c.append(xc[:, 0])
        trajs_d.append(xd[:, 0])
        times_list.append(np.arange(n_steps + 1) * Ts)

    fig, (ax_z, ax_t) = plt.subplots(1, 2, figsize=(11.8, 5.2), gridspec_kw={"width_ratios": [1.0, 1.2], "wspace": 0.26})

    # Left: Complex z-plane
    ax_z.set_title("Closed-Loop Pole Migration (Complex z-Plane)", fontsize=11.0, fontweight="bold", pad=8)
    ax_z.set_xlabel("Re(z)", fontsize=9.5)
    ax_z.set_ylabel("Im(z)", fontsize=9.5)
    ax_z.set_xlim(-2.65, 1.35)
    ax_z.set_ylim(-1.45, 1.45)
    ax_z.set_aspect("equal", adjustable="box")
    ax_z.grid(True, color=LIGHT_GRID, linewidth=0.65)
    ax_z.spines["top"].set_visible(False)
    ax_z.spines["right"].set_visible(False)
    th = np.linspace(0, 2 * np.pi, 200)
    ax_z.fill(np.cos(th), np.sin(th), color=TEAL, alpha=0.07)
    ax_z.plot(np.cos(th), np.sin(th), color=SLATE, linestyle="--", linewidth=1.3, label="|z| = 1 Stability Boundary")
    ax_z.axhline(0, color="#CBD5E1", linewidth=0.8)
    ax_z.axvline(0, color="#CBD5E1", linewidth=0.8)
    ax_z.plot([-1.0], [0.0], "x", color=CORAL, markersize=9, markeredgewidth=2.0, zorder=4)
    ax_z.text(-1.0, -0.22, "z = -1\n(Flip Boundary)", ha="center", fontsize=8.0, color=CORAL)

    tr_pc, = ax_z.plot([], [], ".", color=CORAL, markersize=3.5, alpha=0.45)
    tr_pd, = ax_z.plot([], [], ".", color=NAVY, markersize=3.5, alpha=0.45)
    cur_pc, = ax_z.plot([], [], "o", color=CORAL, markersize=9.5, markeredgecolor="#FFFFFF", markeredgewidth=1.4, label="CARE/ZOH Emulation")
    cur_pd, = ax_z.plot([], [], "s", color=NAVY, markersize=8.5, markeredgecolor="#FFFFFF", markeredgewidth=1.4, label="Exact Discrete DARE")
    ax_z.legend(loc="upper left", fontsize=8.2, frameon=True, framealpha=0.92)

    # Right: Time-domain position response x(t)
    ax_t.set_title("Closed-Loop Position Response x(t)", fontsize=11.0, fontweight="bold", pad=8)
    ax_t.set_xlabel("Time t [s]", fontsize=9.5)
    ax_t.set_ylabel("Position x(t) [m]", fontsize=9.5)
    ax_t.set_xlim(0, 2.4)
    ax_t.set_ylim(-0.35, 0.35)
    ax_t.grid(True, color=LIGHT_GRID, linewidth=0.65)
    ax_t.spines["top"].set_visible(False)
    ax_t.spines["right"].set_visible(False)
    ax_t.axhline(0.0, color="#94A3B8", linewidth=0.8)
    line_xc, = ax_t.plot([], [], "-o", color=CORAL, linewidth=2.0, markersize=3.2, label="CARE/ZOH Emulation")
    line_xd, = ax_t.plot([], [], "-s", color=NAVY, linewidth=2.1, markersize=3.0, label="Exact Discrete DARE")
    ax_t.legend(loc="upper right", fontsize=8.5, frameon=True, framealpha=0.92)

    status_box = ax_t.text(
        0.03, 0.94, "", transform=ax_t.transAxes, fontsize=9.2, fontweight="bold", va="top",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#FFFFFF", edgecolor="#CBD5E1", alpha=0.95),
    )

    def update(i: int):
        Ts = float(Ts_vals[i])
        rc, rd = rho_c[i], rho_d[i]
        pc_hist = np.concatenate(poles_c[: i + 1])
        pd_hist = np.concatenate(poles_d[: i + 1])
        tr_pc.set_data(pc_hist.real, pc_hist.imag)
        tr_pd.set_data(pd_hist.real, pd_hist.imag)
        cur_pc.set_data(poles_c[i].real, poles_c[i].imag)
        cur_pd.set_data(poles_d[i].real, poles_d[i].imag)

        line_xc.set_data(times_list[i], trajs_c[i])
        line_xd.set_data(times_list[i], trajs_d[i])

        if Ts > Ts_crit:
            status_box.set_text(
                f"Ts = {Ts*1000:.1f} ms  (> Ts,crit = {Ts_crit*1000:.2f} ms)\n"
                f"CARE/ZOH: UNSTABLE FLIP DIVERGENCE (ρ = {rc:.2f})\n"
                f"Exact DARE: STABLE (ρ = {rd:.3f})"
            )
            status_box.set_color(CORAL)
            status_box.get_bbox_patch().set_facecolor("#FEF2F2")
            status_box.get_bbox_patch().set_edgecolor(CORAL)
            ax_t.set_facecolor("#FFFBFB")
        elif Ts > 0.042:
            status_box.set_text(
                f"Ts = {Ts*1000:.1f} ms  (Approaching Ts,crit = {Ts_crit*1000:.2f} ms)\n"
                f"CARE/ZOH: Stable but Severe Cost Degradation (ρ = {rc:.3f})\n"
                f"Exact DARE: Optimal & Smooth (ρ = {rd:.3f})"
            )
            status_box.set_color(AMBER)
            status_box.get_bbox_patch().set_facecolor("#FFFBEB")
            status_box.get_bbox_patch().set_edgecolor(AMBER)
            ax_t.set_facecolor(PANEL_BG)
        else:
            status_box.set_text(
                f"Ts = {Ts*1000:.1f} ms  (Ts << Ts,crit = {Ts_crit*1000:.2f} ms)\n"
                f"CARE/ZOH: Stable (ρ = {rc:.3f})\n"
                f"Exact DARE: Optimal (ρ = {rd:.3f})"
            )
            status_box.set_color(TEAL)
            status_box.get_bbox_patch().set_facecolor("#FFFFFF")
            status_box.get_bbox_patch().set_edgecolor("#CBD5E1")
            ax_t.set_facecolor(PANEL_BG)
        return tr_pc, tr_pd, cur_pc, cur_pd, line_xc, line_xd, status_box

    fig.subplots_adjust(left=0.07, right=0.97, top=0.89, bottom=0.12)
    anim = FuncAnimation(fig, update, frames=n_frames, blit=False)
    save_mp4_and_gif(anim, "04_care_zoh_vs_dare_instability", fps=20, gif_width=940)
    plt.close(fig)


def main() -> None:
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    p = slip_model.SLIPParams()
    print("=== Rendering 4 HD physics showcase animations (MP4 + GIF) ===")
    render_video_1(data, p)
    render_video_2(data, p)
    render_video_3(data, p)
    render_video_4(data)
    print("=== All 4 physics showcase animations completed! ===")


if __name__ == "__main__":
    main()
