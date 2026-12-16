<div align="center">

# Discrete-Time LQR and Dynamic Friction-Cone MPC<br/>for Quadrupedal Single-Leg Footstep Planning

### Exact Hybrid Linearization · Energy-Manifold Obstructions · Active Stiffness Modulation

**Xuji Zhang** (`SA24010064`) · **Qingyuan Liu** (`SA26010030`) · equal contribution<br/>
University of Science and Technology of China (USTC)

<p>
  <a href="https://xujizhang.github.io/view/"><img alt="Project Page" src="https://img.shields.io/badge/Project%20Page-online-1F5FBF?style=flat-square&logo=githubpages&logoColor=white"></a>
  <a href="https://www.python.org/downloads/release/python-3120/"><img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white"></a>
  <a href="tests/"><img alt="Tests 66/66 passing" src="https://img.shields.io/badge/tests-66%2F66%20passing-2EA043?style=flat-square&logo=pytest&logoColor=white"></a>
  <a href="data/symbolic_derivation_report.txt"><img alt="SymPy 93/93 verified" src="https://img.shields.io/badge/SymPy-93%2F93%20verified-3B5526?style=flat-square&logo=sympy&logoColor=white"></a>
  <a href="submission/%E9%99%84%E5%8A%A02_%E8%8B%B1%E6%96%87%E8%AE%BA%E6%96%87.pdf"><img alt="Paper PDF" src="https://img.shields.io/badge/Paper-PDF%20%C2%B7%2033%20pages-B31B1B?style=flat-square&logo=adobeacrobatreader&logoColor=white"></a>
  <a href="#license"><img alt="License MIT" src="https://img.shields.io/badge/License-MIT-F7DF1E?style=flat-square"></a>
</p>

<p>
  <a href="https://xujizhang.github.io/view/"><b>🌐 Project Page</b></a> &nbsp;·&nbsp;
  <a href="submission/%E9%99%84%E5%8A%A02_%E8%8B%B1%E6%96%87%E8%AE%BA%E6%96%87.pdf"><b>📄 Paper</b></a> &nbsp;·&nbsp;
  <a href="#-demos"><b>🎬 Demos</b></a> &nbsp;·&nbsp;
  <a href="#-key-results"><b>📊 Results</b></a> &nbsp;·&nbsp;
  <a href="#-figure-gallery"><b>🖼️ Gallery</b></a> &nbsp;·&nbsp;
  <a href="#-reproducibility-quickstart"><b>⚡ Quickstart</b></a> &nbsp;·&nbsp;
  <a href="#-citation"><b>📚 Cite</b></a>
</p>

<a href="videos/02_adfc_mpc_friction_cone.mp4">
  <img src="videos/02_adfc_mpc_friction_cone.gif" width="94%" alt="Static-cone MPC versus ADFC-MPC under hard acceleration"/>
</a>

<sub><b>Hard acceleration (δv₀ = −0.8 m/s, μ = 0.45).</b> Static-cone MPC is safe at touchdown (|F<sub>x</sub>/F<sub>z</sub>| = 0.067) and then <b>breaches the friction cone at lift-off (0.517 &gt; 0.45)</b>. ADFC-MPC records <b>zero violations</b> (peak 0.360) at a <b>lower closed-loop cost (6.856 vs 7.137)</b>. <a href="videos/02_adfc_mpc_friction_cone.mp4">▶ HD MP4</a></sub>

</div>

<br/>

> [!IMPORTANT]
> **TL;DR.** The lossless SLIP's own energy conservation makes the textbook 2-D footstep LQR **impossible**: there is an uncontrollable unit-circle mode, and a general-purpose DARE solver may **silently** return a wrong answer with residual `1.005` (on Linux SciPy raises an error instead). We characterize this obstruction exactly, reduce the problem along the iso-energy manifold, and build two controllers on top of the reduction. **ADFC-MPC** uses the full saltation gradient to remove a lift-off slip that static constraints cannot see. **Extension-phase stiffness modulation** adds a work-producing input that moves the robot *across* energy manifolds. Every number below is checked three ways: analytical derivation, **93/93 SymPy checks**, and **46/46 unit tests**.

---

## 🤝 Two-Author Version

This repository holds the joint version submitted by both authors (equal contribution). On top of the original work it adds:

| Part | Where | What it does |
|:--|:--|:--|
| Independent second implementation | [`slip_lqr/`](slip_lqr), [`extra/crosscheck.py`](extra/crosscheck.py) | Re-implements the model with the foot offset s = l₀ sin α as input. Eighteen quantities (orbit, A<sub>P</sub>, B<sub>P</sub>, DARE solution and gain) agree with `src/` to a relative difference of 8 × 10⁻¹¹. |
| MuJoCo validation | [`extra/mujoco_hopper.py`](extra/mujoco_hopper.py) | Planar hopper with leg mass, impacts, compliant contact and friction: push recovery with the SLIP-designed gain, integral action (LQI), single-change ablations and energy injection. |
| Method comparison (e) | [`extra/method_compare.py`](extra/method_compare.py) | One stance-phase optimal control problem solved by indirect shooting, multiple shooting, trapezoidal and Hermite–Simpson collocation, and LGR pseudospectral methods. |
| Chinese report | [`report/main.tex`](report/main.tex) | Two-author report with a task map, the cross-check and a MuJoCo chapter. |
| English paper | [`paper/`](paper) | arXiv-style article; replaces the earlier `report/main_en.tex`. |
| Submitted materials | [`submission/`](submission) | The PDFs handed in with the homework. |
| Project page | [xujizhang.github.io/view](https://xujizhang.github.io/view/) | Interactive demos and videos (access code required); the same page is also built into [`docs/`](docs). |

`python run_all.py` reproduces every number, figure and test; install [`requirements-extra.txt`](requirements-extra.txt) for the MuJoCo and CasADi parts. The version before the merge is kept at the tag [`liu-2026-12-16`](https://github.com/Tsing-yuan/zuiyoukongzhizuoye/tree/liu-2026-12-16).

---

## ✨ Highlights

<table>
<tr>
<td width="33%" valign="top">

### 🧭 Energy-manifold obstruction
For the lossless SLIP, conservation forces the Poincaré linearization to have $\lambda_1 = 1$ (measured deviation `4.00e-15`), and this mode is **uncontrollable**. An exact iso-energy reduction yields the controllable scalar plant $(a_P, b_P) = (1.8883,\,-6.1666)$.

</td>
<td width="33%" valign="top">

### 🦶 ADFC-MPC
An **asymmetric dynamic friction-cone MPC** that builds state-dependent, two-sided safe-angle constraints from the full saltation gradient. It gives **0 violations**, a **+51.7 %** wider violation-free ROA (`1.179 → 1.788 m/s`), and a **lower** cost.

</td>
<td width="33%" valign="top">

### 🌀 Active stiffness modulation
A second, **work-producing** input during the extension phase that is **95.89 %** aligned with the energy normal. It raises rough-terrain success from **90 % → 100 %** and cuts apex-height RMSE by **52.16 %**.

</td>
</tr>
<tr>
<td valign="top">

### ✂️ The two faces of saltation
The lift-off saltation correction vanishes *identically* on the apex map, yet it is $O(1)$ in itself ($\lVert E_s-\Phi\rVert_F = 4.410$). Dropping it from lift-off-angle sensitivities causes a **21.37 %** error.

</td>
<td valign="top">

### 🔺 Three-way optimality certificate
Dynamic programming, Pontryagin multiple shooting and the direct QP-KKT method agree on the optimal control sequence to **`6.11e-16`**.

</td>
<td valign="top">

### ⏱️ Emulation stability boundary
A ZOH-deployed continuous-time (CARE) gain flips through $z=-1$ at $T_{s,\mathrm{crit}} = \mathbf{0.05635\ s}$. Exact discrete DARE stays inside the unit circle for every tested $T_s$.

</td>
</tr>
</table>

---

## 🎬 Demos

Every animation is rendered directly from the simulation data in [`data/all_results.json`](data/all_results.json). Click any GIF for the **HD MP4**.

<table>
<tr>
<td width="50%" align="center" valign="top">
<a href="videos/01_slip_nominal_orbit.mp4"><img src="videos/01_slip_nominal_orbit.gif" width="100%" alt="SLIP nominal periodic orbit"/></a>
<br/><b>① Nominal hybrid SLIP orbit</b><br/>
<sub>Periodic hopping with a helical leg spring. The live ground-reaction-force vector stays inside the Coulomb friction cone, apex Poincaré markers are shown, and the energy drift is <b>1.33 × 10⁻¹⁴</b>.</sub><br/>
<a href="videos/01_slip_nominal_orbit.mp4">▶ HD MP4</a>
</td>
<td width="50%" align="center" valign="top">
<a href="videos/02_adfc_mpc_friction_cone.mp4"><img src="videos/02_adfc_mpc_friction_cone.gif" width="100%" alt="ADFC-MPC friction cone race"/></a>
<br/><b>② Static-cone MPC vs ADFC-MPC</b><br/>
<sub>δv₀ = −0.8 m/s, μ = 0.45. The baseline is safe at touchdown (0.067) but slips at lift-off (<b>0.517 &gt; 0.45</b>). ADFC-MPC has <b>0 violations</b> (peak 0.360) and a cost of <b>6.856 &lt; 7.137</b>.</sub><br/>
<a href="videos/02_adfc_mpc_friction_cone.mp4">▶ HD MP4</a>
</td>
</tr>
<tr>
<td width="50%" align="center" valign="top">
<a href="videos/03_active_stiffness_terrain.mp4"><img src="videos/03_active_stiffness_terrain.gif" width="100%" alt="Active stiffness modulation on terrain step"/></a>
<br/><b>③ −5 cm step-down: passive vs active stiffness</b><br/>
<sub>Passive single-input SLIP stays trapped on <b>E* + 4.905 J</b> (+5.55 cm height error). Two-input stiffness modulation (<b>95.89 %</b> normal-aligned) crosses energy manifolds orthogonally back to <b>(0.58 m, 2.0 m/s)</b>.</sub><br/>
<a href="videos/03_active_stiffness_terrain.mp4">▶ HD MP4</a>
</td>
<td width="50%" align="center" valign="top">
<a href="videos/04_care_zoh_vs_dare_instability.mp4"><img src="videos/04_care_zoh_vs_dare_instability.gif" width="100%" alt="CARE-ZOH vs DARE pole migration"/></a>
<br/><b>④ CARE + ZOH vs exact DARE</b><br/>
<sub>Sampling-period sweep T<sub>s</sub>: 0.006 → 0.092 s. The emulated poles pierce <b>z = −1</b> at <b>T<sub>s,crit</sub> = 0.05635 s</b> (flip divergence). The exact discrete DARE stays strictly inside the unit circle.</sub><br/>
<a href="videos/04_care_zoh_vs_dare_instability.mp4">▶ HD MP4</a>
</td>
</tr>
</table>

<p align="center"><b>MuJoCo hopper:</b> <a href="videos/mujoco_push.mp4">▶ push recovery</a> · <a href="videos/mujoco_energy.mp4">▶ with vs without energy injection</a></p>

---

## 📝 Abstract

Footstep placement is the cheapest and most direct control authority available to a dynamically running legged robot. Discrete-time LQR design around the periodic orbit of a hybrid **spring-loaded inverted pendulum (SLIP)** with an unactuated point foot nevertheless hides several structural obstructions that have not been fully characterized. For a quadrupedal single-leg SLIP ($m = 10$ kg, $l_0 = 0.5$ m, $k = 4000$ N/m, $v_x^\ast = 2.0$ m/s), we build a complete design chain on the **apex-to-apex Poincaré map**. It runs from exact hybrid linearization and discrete LQR synthesis to friction-cone constraints and terrain disturbances.

We prove that conservation of mechanical energy necessarily induces an **uncontrollable unit-circle mode**. The 2-D footstep LQR is therefore not stabilizable. An exact reduction along the **iso-energy manifold** restores a controllable scalar plant. We also prove that the lift-off saltation correction vanishes identically on the apex section even though it is $O(1)$ in itself.

Building on these results, we propose **ADFC-MPC**, which eliminates the lift-off push-off slip that all four baselines exhibit, and **extension-phase active stiffness modulation**, which rejects terrain-induced energy offsets that the passive SLIP cannot remove. A continuous-time emulation study gives the critical ZOH sampling period $T_{s,\mathrm{crit}} = 0.05635$ s and shows that the stability boundary lags far behind the performance boundary.

---

## 🏗️ Method Pipeline

```mermaid
flowchart LR
    subgraph M["① Hybrid SLIP Model"]
        direction TB
        M1["Flight ↔ Stance<br/>touchdown / lift-off events"]
        M2["Apex-to-apex<br/>Poincaré map P(z, α)"]
        M3["Nominal periodic orbit<br/>brentq shooting"]
        M1 --> M2 --> M3
    end

    subgraph R["② Exact Linearization & Reduction"]
        direction TB
        R1["Variational flow Φ +<br/>rank-one saltation E_s"]
        R2["Energy obstruction<br/>λ₁ = 1, uncontrollable"]
        R3["Iso-energy reduction<br/>(a_P, b_P) = (1.8883, −6.1666)"]
        R1 --> R2 --> R3
    end

    subgraph C["③ Control Synthesis"]
        direction TB
        C1["1-D DLQR<br/>3-level DARE"]
        C2["ADFC-MPC<br/>saltation-gradient<br/>friction-cone constraints"]
        C3["Active stiffness Δk<br/>work-producing 2nd input"]
        C1 --> C2
        C1 --> C3
    end

    subgraph V["④ 3-Tier Verification"]
        direction TB
        V1["Analytical derivations<br/>7 pages"]
        V2["SymPy<br/>93 / 93 checks"]
        V3["Numerics + pytest<br/>46 / 46 · DP = PMP = QP"]
        V1 --> V2 --> V3
    end

    M --> R --> C --> V

    classDef model fill:#E8F1FB,stroke:#2F6EBA,stroke-width:1.5px,color:#0B2545;
    classDef lin fill:#FFF4E0,stroke:#D98E04,stroke-width:1.5px,color:#4A2C00;
    classDef ctrl fill:#E7F6EC,stroke:#2E8B57,stroke-width:1.5px,color:#0F3D24;
    classDef ver fill:#F3E8FA,stroke:#7B3FA0,stroke-width:1.5px,color:#2E0F45;
    class M1,M2,M3 model;
    class R1,R2,R3 lin;
    class C1,C2,C3 ctrl;
    class V1,V2,V3 ver;
```

---

## 🧮 Core Theory at a Glance

**Exact hybrid linearization.** Passing from the fixed-duration stance flow to variations that land on the lift-off surface $g_{\mathrm{lo}}(s) = l - l_0 = 0$ requires a rank-one event-time (saltation) correction:

```math
E_s \;=\; \Phi \;-\; f_{\mathrm{lo}}\,\frac{\nabla g_{\mathrm{lo}}^{\top}\Phi}{\nabla g_{\mathrm{lo}}^{\top} f_{\mathrm{lo}}},
\qquad
A_P = D\,E_s\,S_{0z},
\qquad
B_P = D\,E_s\,S_{0u}.
```

**Proposition (two faces of saltation).** On the apex section, $D f_{\mathrm{lo}} \equiv 0$, so $D E_s \equiv D\Phi$. The correction is nevertheless $O(1)$ in itself, and any lift-off-state quantity, such as the lift-off angle $\theta_{\mathrm{lo}}$ that sets the friction demand, **must** use the full $E_s$.

**Proposition (energy-manifold obstruction).** With $E(h,v) = mgh + \tfrac12 mv^2$ and energy gradient $w_E^{\top} = [\,mg,\ mv_x^\ast\,]$:

```math
w_E^{\top} A_P = w_E^{\top}, \qquad w_E^{\top} B_P = 0
\;\;\Longrightarrow\;\;
\lambda_1 = 1 \ \text{is uncontrollable, and the 2-D DARE has no stabilizing solution.}
```

Reducing along the iso-energy tangent $p_{\mathrm{tan}} = [-v_x^\ast/g,\ 1]^{\top}$ gives the controllable scalar system

```math
\delta v_{k+1} = a_P\,\delta v_k + b_P\,\delta\alpha_k,
\qquad a_P = \operatorname{tr}A_P - 1 = \det A_P = 1.8883,
\qquad b_P = -6.1666 .
```

**Friction demand.** Inside stance, the ground-reaction-force ratio equals the tangent of the leg inclination, $|F_x|/F_z = |\tan\theta(t)|$. Under hard acceleration the binding constraint therefore sits at **lift-off**, not at touchdown, which is exactly where static touchdown-angle constraints are blind.

---

## 📊 Key Results

### Headline numbers

| Claim | Metric | Value |
|:--|:--|:--:|
| Energy obstruction | unit-circle eigenvalue deviation $\lvert\lambda_1 - 1\rvert$ | `4.00e-15` |
| | spurious 2-D DARE residual (general-purpose solver) | `1.005` |
| Saltation | lift-off-angle sensitivity error without $E_s$ | **21.37 %** |
| Riccati solvers | analytical / value-iteration / Kleinman / SciPy agreement | `1.78e-15` |
| Optimality certificate | DP ≡ PMP multiple shooting ≡ direct QP-KKT | **`6.11e-16`** |
| ADFC-MPC | closed-loop cost vs unconstrained DLQR (μ = 0.45) | **6.856** vs 7.137 |
| | violation-free ROA width ($N_p \le 5$) | **1.788** vs 1.179 m/s (**+51.7 %**) |
| Active stiffness | energy-normal fraction of the Δk channel | **95.89 %** |
| | rough-terrain Monte Carlo success (20 trials) | 90 % → **100 %** |
| | mean apex-height RMSE | **−52.16 %** |
| Emulation | critical ZOH sampling period of CARE gain | $T_{s,\mathrm{crit}}$ = **0.05635 s** |
| Verification | SymPy symbolic checks · unit tests | **93/93 · 66/66** |

### Friction-cone benchmark: five controllers under hard acceleration

12-step rollouts on the full nonlinear SLIP, $\delta v_0 = -0.8$ m/s, iso-energy initial state.

| μ | Controller | Violating steps ↓ | max $\lvert F_x/F_z\rvert$ ↓ | Cost $J$ ↓ |
|:--:|:--|:--:|:--:|:--:|
| **0.45** | Unconstrained DLQR | 1 | 0.5166 | 7.137 |
| | Saturated DLQR | 1 | 0.5166 | 7.137 |
| | Re-weighted DLQR | 1 | 0.4897 | 6.831 |
| | Static-cone MPC | 1 | 0.5166 | 7.137 |
| | **ADFC-MPC (ours)** | **0** | **0.3598** | **6.856** |
| **0.38** | Best baseline | 1–2 | 0.4897–0.5166 | 6.831–7.316 |
| | **ADFC-MPC (ours)** | **0** | **0.3367** | 7.957 |
| **0.60** | Best baseline | 0 | 0.4897 | 6.831 |
| | **ADFC-MPC (ours)** | **0** | **0.4642** | **6.623** |

> At μ = 0.45, ADFC-MPC removes the slip **and** costs less than the unconstrained DLQR, so slip avoidance and tracking performance do not conflict here.

### Violation-free region of attraction (μ = 0.45)

| Horizon $N_p$ | Baseline ROA (m/s) | **ADFC-MPC ROA (m/s)** | Width | Gain | ADFC time / step |
|:--:|:--:|:--:|:--:|:--:|:--:|
| 1  | [−0.579, +0.600] | **[−1.200, +0.588]** | 1.179 → **1.788** | **+51.7 %** | 16.46 ms |
| 5  | [−0.579, +0.600] | **[−1.200, +0.588]** | 1.179 → **1.788** | **+51.7 %** | 16.44 ms |
| 10 | [−0.579, +0.600] | **[−0.954, +0.588]** | 1.179 → **1.542** | **+30.8 %** | 16.92 ms |
| 20 | [−0.579, +0.600] | **[−0.952, +0.588]** | 1.179 → **1.540** | **+30.6 %** | 17.89 ms |

A solve takes under 18 ms in plain Python, about **4 %** of the 455.9 ms gait period, which leaves roughly a **25×** real-time margin.

### Terrain rejection: passive single input vs active two inputs

| Metric | Passive ($\alpha$) | **Active ($\alpha + \Delta k$)** | Change |
|:--|:--:|:--:|:--:|
| *−5 cm step-down (20 steps)* | | | |
| Final apex-height error | +0.05545 m | **7.78 × 10⁻⁶ m** | **−99.99 %** |
| Post-step energy offset | 4.905 J (constant) | **4.905 → 2.417 → ⋯ → 0** | exponentially removed |
| Peak \|Δk\| | 0 | 326.8 N/m | 40.9 % of limit |
| *Random rough terrain, 20 Monte Carlo trials* | | | |
| Success rate | 90 % (18/20) | **100 % (20/20)** | **+10 pp** |
| Mean height RMSE | 0.04384 m | **0.02097 m** | **−52.16 %** |
| Mean max energy drift | 7.171 J | **4.263 J** | **−40.55 %** |

### Input-channel decoupling along the energy normal

| Input channel | Normal component | Tangential component | Normal fraction |
|:--|:--:|:--:|:--:|
| δα, touchdown angle (conservative) | −1.37 × 10⁻¹³ | −6.293 | 2.17 × 10⁻¹⁴ |
| **δk, stiffness modulation (work-producing)** | **0.05918** | −0.01751 | **95.89 %** |

### Continuous-gain emulation vs exact discrete design

| $T_s$ (s) | $\rho$ CARE + ZOH | $\rho$ exact DARE | Cost degradation |
|:--:|:--:|:--:|:--:|
| 0.00500 | 0.9885 | 0.9886 | +0.27 % |
| 0.03923 | 0.9130 | 0.9138 | +56.28 % |
| 0.05064 | 0.8889 | 0.8904 | +278.7 % |
| **0.05635** | **— critical: pole crosses z = −1 —** | | |
| 0.06205 | **1.219** ⚠️ | 0.8676 | 5.56 × 10⁸ × |
| 0.4500 | **38.29** ⚠️ | 0.4477 | 1.81 × 10¹⁹ × |

---

## 🖼️ Figure Gallery

<table>
<tr>
<td width="50%" align="center"><img src="figures_en/fig01_slip_schematic_and_orbit.png" width="100%" alt="SLIP schematic and nominal orbit"/><br/><sub><b>Fig. 1.</b> Hybrid SLIP cycle, CoM trajectory, stance GRFs with friction ratio (peak 0.3214 = tan α*), and energy conservation (RK4 1.33 × 10⁻¹⁴).</sub></td>
<td width="50%" align="center"><img src="figures_en/fig02_linearization_and_passive_stability.png" width="100%" alt="Linearization accuracy and passive stability"/><br/><sub><b>Fig. 2.</b> Linearization accuracy (variational vs FD 2.97 × 10⁻⁹), the saltation mechanism, and the passive-stability map |a<sub>P</sub>| over (k, v<sub>x</sub>*).</sub></td>
</tr>
<tr>
<td align="center"><img src="figures_en/fig03_dual_track_and_riccati_convergence.png" width="100%" alt="Dual-track verification and Riccati convergence"/><br/><sub><b>Fig. 3.</b> DARE convergence (Kleinman, 6 quadratic steps), DP ≡ PMP ≡ QP-KKT controls and costates, and the collapse mechanism of symplectic shooting.</sub></td>
<td align="center"><img src="figures_en/fig07_friction_cone_adfc_mpc_L2b.png" width="100%" alt="Friction cone and ADFC-MPC"/><br/><sub><b>Fig. 7.</b> Lift-off push-off slip: baselines touch down at 0.0668 but reach 0.5166 at lift-off, while ADFC-MPC stays ≤ 0.3598 with zero violations at every μ.</sub></td>
</tr>
<tr>
<td align="center"><img src="figures_en/fig08_constrained_lqr_vs_mpc_L3_2.png" width="100%" alt="Constrained LQR vs MPC"/><br/><sub><b>Fig. 8.</b> MPC ≡ LQR equivalence with a DARE terminal cost, the violation-free region of attraction (+51.7 %), and per-step solve time against the 455.9 ms gait period.</sub></td>
<td align="center"><img src="figures_en/fig09_terrain_step_active_energy_L3_3.png" width="100%" alt="Terrain step and active energy regulation"/><br/><sub><b>Fig. 9.</b> −5 cm step-down and rough-terrain Monte Carlo: active stiffness modulation removes the energy offset that traps the passive SLIP.</sub></td>
</tr>
<tr>
<td colspan="2" align="center"><img src="figures_en/fig10_minicase_a_care_vs_dare.png" width="85%" alt="CARE emulation vs exact DARE"/><br/><sub><b>Fig. 10.</b> Continuous-time emulation vs exact discrete design: spectral radius, pole migration along the negative real axis beyond T<sub>s,crit</sub> = 0.05635 s, and time responses.</sub></td>
</tr>
</table>

<details>
<summary><b>📈 Additional figures (Figs. 4–6)</b></summary>
<br/>

<table>
<tr>
<td width="50%" align="center"><img src="figures_en/fig04_extreme_parameter_degeneration.png" width="100%" alt="Extreme-weight degeneration"/><br/><sub><b>Fig. 4.</b> Extreme-weight degeneration over 12 decades of r/q: the unstable branch saturates at |K*| = 0.2203 and the mirror pole 1/a<sub>P</sub> = 0.5296.</sub></td>
<td width="50%" align="center"><img src="figures_en/fig05_sampling_time_gramian_L3_1.png" width="100%" alt="Sampling time and Gramian"/><br/><sub><b>Fig. 5.</b> U-shaped controllability-Gramian condition number in T<sub>s</sub> (κ<sub>min</sub> = 472.8 at 0.03792 s), gains, cost, and leg-length realizability.</sub></td>
</tr>
<tr>
<td colspan="2" align="center"><img src="figures_en/fig06_nonlinear_slip_closed_loop_and_L2a.png" width="85%" alt="Nonlinear SLIP closed loop"/><br/><sub><b>Fig. 6.</b> Nonlinear SLIP closed loop: 1–2 step convergence along iso-energy parabolas to (0.58 m, 2.0 m/s). The exact reduced-SLIP law succeeds where the LIP law (input gain underestimated 2.92×) saturates.</sub></td>
</tr>
</table>

</details>

<details>
<summary><b>✍️ Analytical derivation pages (7 pages)</b></summary>
<br/>

Every symbolic result in the paper is derived step by step on these pages and then re-verified item by item with SymPy ([`data/symbolic_derivation_report.txt`](data/symbolic_derivation_report.txt)).

<table>
<tr>
<td width="50%" align="center"><img src="figures/handwritten_derivation_p1.jpg" width="100%" alt="Derivation page 1"/><br/><sub><b>p.1</b> Stance dynamics, conservative potential, stiffness Jacobian.</sub></td>
<td width="50%" align="center"><img src="figures/handwritten_derivation_p2.jpg" width="100%" alt="Derivation page 2"/><br/><sub><b>p.2</b> Touchdown partials S<sub>0z</sub>, S<sub>0u</sub>, saltation matrix E<sub>s</sub>, proof of D f<sub>lo</sub> ≡ 0.</sub></td>
</tr>
<tr>
<td align="center"><img src="figures/handwritten_derivation_p3.jpg" width="100%" alt="Derivation page 3"/><br/><sub><b>p.3</b> Unit-circle uncontrollable mode, PBH test, iso-energy reduction.</sub></td>
<td align="center"><img src="figures/handwritten_derivation_p4.jpg" width="100%" alt="Derivation page 4"/><br/><sub><b>p.4</b> SLIP-LIP matrix exponential, Raibert neutral point, Gramian leading order.</sub></td>
</tr>
<tr>
<td align="center"><img src="figures/handwritten_derivation_p5.jpg" width="100%" alt="Derivation page 5"/><br/><sub><b>p.5</b> Closed-form scalar DARE, unique positive root, degenerate limits.</sub></td>
<td align="center"><img src="figures/handwritten_derivation_p6.jpg" width="100%" alt="Derivation page 6"/><br/><sub><b>p.6</b> Discrete minimum principle ⇔ backward Riccati recursion (sweep method).</sub></td>
</tr>
<tr>
<td colspan="2" align="center"><img src="figures/handwritten_derivation_p7.jpg" width="50%" alt="Derivation page 7"/><br/><sub><b>p.7</b> ADFC-MPC lift-off chain rule, energy-normal decomposition, CARE-ZOH flip instability.</sub></td>
</tr>
</table>

</details>

---

## ✅ Four-Tier Verification

| Tier | What is checked | Evidence |
|:--|:--|:--|
| **1 · Analytical** | Step-by-step derivations of every proposition | 7 handwritten derivation pages (photographed in the report), plus proofs in the [paper](submission/%E9%99%84%E5%8A%A02_%E8%8B%B1%E6%96%87%E8%AE%BA%E6%96%87.pdf) |
| **2 · Symbolic** | 79 formulas across 7 modules, re-derived in SymPy | **93/93 checks passed** → [`symbolic_derivation_report.txt`](data/symbolic_derivation_report.txt) |
| **3 · Numerical** | Boundary conditions, energy conservation, DARE / PMP / HJB residuals, extreme degeneration, constraint satisfaction | **66/66 pytest** → [`tests/`](tests) |
| **4 · Independent** | The same quantities from a second code base | 18 quantities agree to `8e-11` → [`extra/crosscheck.py`](extra/crosscheck.py) |

<details>
<summary><b>SymPy module breakdown</b></summary>

| # | Symbolic derivation | Formulas | Checks | Numerical alignment |
|:--:|:--|:--:|:--:|:--|
| 1 | Stance Jacobian, touchdown variation, lift-off saltation | 20 | 15 | variational vs FD `2.97e-9` |
| 2 | SLIP-LIP matrix exponential $A_d(T_s)$, $B_d(T_s)$ | 8 | 11 | vs `expm`: `2.22e-16` |
| 3 | Relative-footstep decoupling and Raibert neutral point | 9 | 10 | residuals ≤ `8.88e-15` |
| 4 | Unique positive root of scalar DARE, gain, closed-loop pole | 9 | 17 | four DARE solvers agree to `1.78e-15` |
| 5 | Degenerate limits $r \to 0^+$ and $r \to \infty$ | 12 | 15 | limit errors ≤ `2.02e-5` |
| 6 | Two-step controllability matrix and Gramian as $T_s \to 0^+$ | 11 | 13 | U-shaped Gramian condition number |
| 7 | Discrete minimum principle ⇔ backward Riccati recursion | 10 | 12 | three tracks agree to `6.11e-16` |
| | **Total** | **79** | **93** | |

</details>

---

## ⚡ Reproducibility Quickstart

All randomness is seeded (`SEED = 20261214`) and dependencies are pinned in [`requirements.txt`](requirements.txt).

```bash
git clone https://github.com/Tsing-yuan/zuiyoukongzhizuoye.git
cd zuiyoukongzhizuoye

# 1 · Environment (uv recommended)
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
#   or: python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt

# 2 · Symbolic verification            -> data/symbolic_derivation.{json,txt}   (93/93)
.venv/bin/python src/symbolic_derivation.py

# 3 · Full experiment pipeline         -> data/all_results.json
.venv/bin/python src/experiments.py

# 4 · Unit tests                                                               (66/66)
.venv/bin/pytest -q tests/

# 5 · Publication figures              -> figures_en/fig01..fig10.{pdf,png}
.venv/bin/python scripts/plot_figures_en.py

# 6 · Physics animations (needs ffmpeg) -> videos/*.mp4 + *.gif
.venv/bin/python scripts/render_videos.py

# 7 · Paper and report                 -> paper/main.pdf, report/main.pdf
(cd paper && tectonic -X compile main.tex) && (cd report && tectonic -X compile main.tex)

# All steps at once, including the cross-check, method comparison (e) and MuJoCo
.venv/bin/pip install -r requirements-extra.txt
.venv/bin/python run_all.py          # run_all.py --list shows the steps
```

> [!TIP]
> Steps 5–6 read only `data/all_results.json`, so after step 3 every figure and animation can be regenerated without rerunning the simulations.

---

## 📁 Repository Structure

```text
zuiyoukongzhizuoye/
├── src/
│   ├── slip_model.py            # Nonlinear hybrid SLIP (custom RK4 + event bisection, SciPy DOP853),
│   │                            #   periodic orbit, saltation variational linearization, passive stability
│   ├── lqr_solvers.py           # 3-level DARE (analytical / value iteration / Kleinman / SciPy), Gramians,
│   │                            #   DP · PMP single & multiple shooting · direct QP-KKT, constrained MPC, FISTA
│   ├── symbolic_derivation.py   # SymPy derivations and the 93-item symbolic verification suite
│   └── experiments.py           # End-to-end experiment pipeline (orbit → LQR → ADFC-MPC → terrain → emulation)
├── slip_lqr/                    # Independent second implementation (foot-offset input)
├── extra/
│   ├── crosscheck.py            # 18-quantity comparison of the two implementations
│   ├── method_compare.py        # Method comparison (e): shooting, collocation, pseudospectral
│   └── mujoco_hopper.py · mujoco_figs.py   # MuJoCo hopper experiments and figures
├── tests/                       # 66 pytest cases (test_optimal_control.py + second implementation + method comparison)
├── scripts/
│   ├── plot_figures_en.py       # 10 publication figures (vector PDF + 300-DPI PNG)
│   ├── plot_figures.py          # Chinese-captioned figure set (figures/)
│   ├── render_videos.py         # 4 physics animations (HD MP4 + GIF)
│   └── package_reproducible.py  # Reproducible-archive packaging
├── data/                        # all_results.json, symbolic derivation, cross-check, method comparison, MuJoCo
├── figures_en/                  # fig01–fig10 and MuJoCo figures (PDF + PNG)
├── figures/                     # Chinese-captioned figures, method comparison (e), MuJoCo
├── videos/                      # 4 animations (MP4 + GIF) and 2 MuJoCo videos
├── report/                      # Chinese report (main.tex), method comparison (e), contributions, handwritten pages
├── paper/                       # English paper (arXiv-style article)
├── submission/                  # PDFs handed in with the homework
├── docs/                        # Project page (GitHub Pages, access code required)
├── ai_logs/                     # Archived auxiliary-tool query logs and independent 7-error technical audit
├── run_all.py                   # Runs every step in order
├── requirements.txt             # Pinned Python 3.12 environment
└── requirements-extra.txt       # Optional: MuJoCo, CasADi, imageio-ffmpeg
```

---

## 📚 Citation

If this work is useful in your research, please cite:

```bibtex
@misc{zhang2026slipfootstep,
  title        = {Discrete-Time {LQR} and Dynamic Friction-Cone {MPC} for Quadrupedal Single-Leg
                  Footstep Planning: Exact Hybrid Linearization, Energy-Manifold Obstructions,
                  and Active Stiffness Modulation},
  author       = {Zhang, Xuji and Liu, Qingyuan},
  year         = {2026},
  institution  = {University of Science and Technology of China},
  howpublished = {\url{https://github.com/Tsing-yuan/zuiyoukongzhizuoye}}
}
```

## License

Released under the **MIT License**.

<div align="center">
<br/>
<sub>Built with NumPy · SciPy · SymPy · Matplotlib · pytest · Tectonic</sub><br/>
<sub>© 2026 Xuji Zhang · Qingyuan Liu · USTC</sub>
</div>
