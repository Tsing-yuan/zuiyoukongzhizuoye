"""MuJoCo 平面单腿跳跃机：同一组 SLIP 参数（slip_lqr.model.Params），
再加上 SLIP 忽略的因素：腿与足的质量、触地冲击、柔顺接触和库仑摩擦。

控制（全部沿用 SLIP 上的设计，不为 MuJoCo 重新调）：
- 顶点：按 SLIP 的离散 LQR（含能量前馈）由 (y, v_x) 定落脚量 s，换成触地角 asin(s / l0)；
- 腾空相：髋关节 PD 把腿摆到触地角；支撑相髋关节不出力（SLIP 的无力矩铰）；
- 腿：沿腿方向的弹簧力 k·压缩量；可选「伸展段刚度调节」：在最大压缩处把刚度换成 k_ext，
  使弹簧多储存的能量 ½(k_ext − k)c² 恰好补上实测的机械能缺口（对应报告第 9 章的能量注入）。
  落脚量序列也可以直接回放（用于摩擦锥工况：把报告里 LQR 与 MPC-SQP 的落脚序列放进 MuJoCo，看足底是否真的打滑）。
对照实验（稳态速度偏差从哪来）：同一冲击工况，每次只改一处 SLIP 忽略的物理设定——摩擦系数、接触刚度、腿与足的质量。
LQI：等能量面标量模型加离散积分器，同一套 DARE 设计（code/slip_lqr/sim.py 的 lqi_policy），看积分项能否消掉稳态偏差。

用法（项目根目录下）：
    python sim/hopper.py                     # 只仿真，打印各场景的顶点状态与打滑量
    python sim/hopper.py --render            # 另外用 EGL 离屏渲染 MP4 到 website/media/（需要显卡）
"""
import argparse
import json
import math
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from slip_lqr.model import Params, energy_apex, y_on_level  # noqa: E402
from slip_lqr.sim import design_weights, lqi_policy, lqi_gains, lqr_policy, nominal  # noqa: E402

P = Params()
M_THIGH, M_SHIN, M_FOOT = 0.15, 0.10, 0.10          # 腿与足（SLIP 里为零），总质量仍为 m
R_FOOT = 0.015
KP_HIP, KD_HIP = 167.0, 7.0
# 对照实验的配置：腿与足质量的倍数（髋 PD 增益随腿的转动惯量同比缩放）、摩擦系数、接触时间常数 [s]
BASE = dict(leg=1.0, mu=P.mu, solref=0.004)
ABLATION = [("base", BASE), ("mu5", {**BASE, "mu": 5.0}), ("stiff", {**BASE, "solref": 0.001}),
            ("leg0.3", {**BASE, "leg": 0.3}), ("leg0.1", {**BASE, "leg": 0.1}), ("leg0.03", {**BASE, "leg": 0.03})]


def xml(y0, cfg=BASE):
    lm, mu, sr = cfg["leg"], cfg["mu"], cfg["solref"]
    m_thigh, m_shin, m_foot = M_THIGH * lm, M_SHIN * lm, M_FOOT * lm
    m_body = P.m - m_thigh - m_shin - m_foot
    return f"""
<mujoco model="planar_hopper">
  <compiler angle="radian"/>
  <option timestep="0.0002" gravity="0 0 -{P.g}" integrator="implicitfast" cone="elliptic"/>
  <visual>
    <global offwidth="1280" offheight="720"/>
    <quality shadowsize="4096" offsamples="8"/>
    <headlight ambient="0.38 0.38 0.40" diffuse="0.5 0.5 0.5" specular="0.1 0.1 0.1"/>
  </visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" width="512" height="512" rgb1="0.93 0.94 0.96" rgb2="0.85 0.87 0.90"/>
    <material name="grid" texture="grid" texrepeat="60 3" reflectance="0.04"/>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.98 0.99 1.0" rgb2="0.86 0.90 0.96" width="256" height="256"/>
    <material name="body" rgba="0.12 0.37 0.75 1" specular="0.5" shininess="0.6"/>
    <material name="leg" rgba="0.22 0.24 0.27 1"/>
  </asset>
  <worldbody>
    <light pos="0 -2.5 4" dir="0 0.5 -1" diffuse="0.65 0.65 0.65" castshadow="true"/>
    <geom name="floor" type="plane" size="300 1.5 0.1" material="grid" friction="{mu} 0.005 0.0001"
          solref="{sr} 1" solimp="0.95 0.99 0.001" condim="3"/>
    <body name="torso" pos="0 0 {y0:.6f}">
      <joint name="x" type="slide" axis="1 0 0"/>
      <joint name="z" type="slide" axis="0 0 1"/>
      <geom type="sphere" size="0.055" mass="{m_body}" material="body" contype="0" conaffinity="0"/>
      <geom type="box" size="0.10 0.035 0.02" mass="0.0001" material="body" contype="0" conaffinity="0"/>
      <body name="thigh">
        <joint name="hip" type="hinge" axis="0 1 0"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.13" size="0.017" mass="{m_thigh}" material="leg" contype="0" conaffinity="0"/>
        <body name="shin">
          <joint name="leg" type="slide" axis="0 0 -1" range="-0.15 0" limited="true" armature="0.001"/>
          <geom type="capsule" fromto="0 0 -0.10 0 0 -{P.l0 - R_FOOT}" size="0.010" mass="{m_shin}" rgba="0.62 0.64 0.67 1"
                contype="0" conaffinity="0"/>
          <geom name="foot" type="sphere" pos="0 0 -{P.l0 - R_FOOT}" size="{R_FOOT}" mass="{m_foot}" rgba="0.86 0.33 0.18 1"
                friction="{mu} 0.005 0.0001" solref="{sr} 1" solimp="0.95 0.99 0.001" condim="3"/>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="hip_tau" joint="hip" ctrllimited="true" ctrlrange="-60 60"/>
    <motor name="leg_f" joint="leg" ctrllimited="true" ctrlrange="-5000 5000"/>
  </actuator>
</mujoco>"""


def run(policy, y0, vx0, n_steps, push=None, inject=True, render=None, max_t=8.0, cfg=BASE):
    """policy(k, y, vx, E) -> s；render = (输出路径, 标题)；返回逐步顶点状态、每步打滑量与跌倒时刻。"""
    import mujoco
    m = mujoco.MjModel.from_xml_string(xml(y0, cfg))
    kp_hip, kd_hip = KP_HIP * cfg["leg"], KD_HIP * cfg["leg"]
    d = mujoco.MjData(m)
    foot = m.geom("foot").id
    d.qvel[0] = vx0
    nom = nominal(P)
    th = math.asin(nom["s"] / P.l0)
    d.qpos[2] = -th                                            # 开始时腿已在标称触地角
    mujoco.mj_forward(m, d)

    def energy():                                              # 机械能：动能 + 重力势能 + 腿弹簧势能
        mujoco.mj_energyPos(m, d); mujoco.mj_energyVel(m, d)
        c = max(0.0, -d.qpos[3])
        return float(d.energy[0] + d.energy[1] + 0.5 * P.k * c * c)
    E_ref = energy()
    phase, k, th_cmd, vz_prev = "flight", 0, th, 1.0
    k_leg, comp_prev, dcomp_prev = P.k, 0.0, 0.0
    apex, slips, stance_x0, x_mid, ratio_lo = [], [], None, None, 0.0
    f6 = np.zeros(6)
    fell, frames, meta, t_push = None, [], [], None
    if render:
        H, W = render
        r = mujoco.Renderer(m, H, W)
        cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING; cam.trackbodyid = m.body("torso").id
        cam.distance, cam.azimuth, cam.elevation = 3.6 * P.l0, 90, -4
        every = int(round(1.0 / 50 / m.opt.timestep))
    i = 0
    while k <= n_steps and d.time < max_t:
        vz = d.qvel[1]
        y, vx = d.qpos[1] + y0, d.qvel[0]                     # slide 关节以初始位置为零点
        if phase == "flight" and vz <= 0.0 < vz_prev:          # 顶点：定落脚量
            if push and k in push:
                d.qvel[0] += push[k]; vx = d.qvel[0]; t_push = float(d.time)
            s = float(policy(k, y, vx, energy_apex(y, vx, P)))
            th_cmd = math.asin(max(-0.95, min(0.95, s / P.l0)))
            apex.append(dict(k=k, t=float(d.time), x=float(d.qpos[0]), y=float(y), vx=float(vx), s=s, E=energy()))
            k += 1
        vz_prev = vz
        touching = d.ncon > 0
        comp = max(0.0, -d.qpos[3])
        if phase == "flight" and touching and vz < 0:
            phase, stance_x0, k_leg, x_mid, ratio_lo = "stance", float(d.geom_xpos[foot][0]), P.k, None, 0.0
        elif phase == "stance" and not touching and comp < 1e-5 and vz > 0:
            xf = float(d.geom_xpos[foot][0]); xm = x_mid if x_mid is not None else xf
            slips.append(dict(td=abs(xm - stance_x0), lo=abs(xf - xm), ratio_lo=ratio_lo))
            phase = "flight"
        if phase == "stance":
            dcomp = comp - comp_prev
            if dcomp <= 0.0 < dcomp_prev and comp > 1e-3 and x_mid is None:
                x_mid = float(d.geom_xpos[foot][0])
            if x_mid is not None and d.ncon > 0:                         # 离地侧：接触力的切向/法向比
                mujoco.mj_contactForce(m, d, 0, f6)
                if f6[0] > 0.05 * P.m * P.g:
                    ratio_lo = max(ratio_lo, float(np.hypot(f6[1], f6[2]) / f6[0]))
            if inject and dcomp <= 0.0 < dcomp_prev and comp > 1e-3:     # 最大压缩：换伸展段刚度
                gap = E_ref - energy()
                k_leg = float(np.clip(P.k + 2.0 * gap / (comp * comp), 0.7 * P.k, 1.6 * P.k))
            dcomp_prev = dcomp
            d.ctrl[0] = 0.0
        else:
            dcomp_prev = 0.0
            d.ctrl[0] = kp_hip * (-th_cmd - d.qpos[2]) - kd_hip * d.qvel[2]
        comp_prev = comp
        d.ctrl[1] = k_leg * comp if comp > 0 else -30.0 * d.qvel[3]
        mujoco.mj_step(m, d)
        i += 1
        if d.qpos[1] + y0 < 0.12:
            fell = float(d.time); break
        if render and i % every == 0:
            r.update_scene(d, camera=cam); frames.append(r.render().copy())
            meta.append(dict(t=float(d.time), vx=float(d.qvel[0]), k=k, stance=phase == "stance",
                             push=t_push is not None and 0 <= d.time - t_push < 0.35, kleg=k_leg / P.k))
    res = dict(apex=apex, slip=slips, fell=fell)
    if render:
        res["frames"], res["meta"] = frames, meta
    return res


FONT_B = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
FONT_R = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"


def annotate(frame, title, mt, fell_t=None, slow=0.5):
    """在画面左上角叠标题与读数（时间、当前水平速度、第几步、冲击、跌倒）。"""
    from PIL import Image, ImageDraw, ImageFont
    im = Image.fromarray(frame).convert("RGBA")
    W = im.size[0]
    fb = ImageFont.truetype(FONT_B, max(15, W // 34)); fr = ImageFont.truetype(FONT_R, max(12, W // 46))
    lay = Image.new("RGBA", im.size, (0, 0, 0, 0)); dr = ImageDraw.Draw(lay)
    dr.rounded_rectangle([10, 10, 10 + int(W * 0.62), 10 + int(fb.size * 2.9)], radius=8, fill=(255, 255, 255, 205))
    dr.text((20, 14), title, font=fb, fill=(29, 36, 48, 255))
    info = f"t = {mt['t']:.2f} s   水平速度 {mt['vx']:.2f} m/s   第 {max(0, mt['k'] - 1)} 步   {slow:g} 倍速"
    dr.text((20, 18 + fb.size * 1.35), info, font=fr, fill=(74, 85, 102, 255))
    if mt.get("push"):
        dr.text((int(W * 0.55), int(im.size[1] * 0.30)), "+0.3 m/s 水平冲击 →", font=fb, fill=(224, 138, 0, 255))
    if fell_t is not None and mt["t"] >= fell_t - 0.02:
        dr.text((int(W * 0.30), int(im.size[1] * 0.42)), "✕ 跌倒", font=ImageFont.truetype(FONT_B, max(22, W // 18)), fill=(211, 58, 44, 255))
    return np.asarray(Image.alpha_composite(im, lay).convert("RGB"))


def encode(path, frames, fps):
    import imageio_ffmpeg
    path = pathlib.Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    wr = imageio_ffmpeg.write_frames(str(path), (w, h), fps=fps, codec="libx264", pix_fmt_out="yuv420p",
                                     output_params=["-crf", "26", "-preset", "slow", "-movflags", "+faststart"])
    wr.send(None)
    for f in frames:
        wr.send(np.ascontiguousarray(f))
    wr.close()


def side_by_side(A, B, ta, tb, t_max):
    """两段并排：短的一段停在最后一帧（跌倒时保留「跌倒」字样），总长截到 t_max 秒（仿真时间）。"""
    n = min(int(t_max * 50), max(len(A["frames"]), len(B["frames"])))
    out = []
    for i in range(n):
        fa = annotate(A["frames"][min(i, len(A["frames"]) - 1)], ta, A["meta"][min(i, len(A["meta"]) - 1)], A["fell"])
        fb = annotate(B["frames"][min(i, len(B["frames"]) - 1)], tb, B["meta"][min(i, len(B["meta"]) - 1)], B["fell"])
        sep = np.full((fa.shape[0], 4, 3), 255, np.uint8)
        out.append(np.concatenate([fa, sep, fb], axis=1))
    return out


def scenarios(render_dir=None):
    nom = nominal(P)
    pol = lqr_policy(nom, *design_weights(nom))
    big, half = ((540, 960), (360, 640)) if render_dir else (None, None)
    out = {}
    out["push_lqr"] = run(pol, nom["y"], nom["vx"], 14, push={4: 0.3}, inject=True, render=big)
    q, r = design_weights(nom)
    out["push_lqi"] = run(lqi_policy(nom, q, r, q / 10), nom["y"], nom["vx"], 14, push={4: 0.3}, inject=True)
    for name, cfg in ABLATION[1:]:                             # 与 push_lqr 同一工况，只换一处物理设定
        out["abl_" + name] = run(pol, nom["y"], nom["vx"], 14, push={4: 0.3}, inject=True, cfg=cfg)
    out["inject"] = run(pol, nom["y"], nom["vx"], 12, inject=True, render=half, max_t=3.6)
    out["no_inject"] = run(pol, nom["y"], nom["vx"], 30, inject=False, render=half, max_t=9.0)
    if render_dir:
        D = pathlib.Path(render_dir)
        A = out["push_lqr"]
        t_push = next(a["t"] for a in A["apex"] if a["k"] == 4)
        F = ROOT / "figures" / "mujoco_frames"
        F.mkdir(parents=True, exist_ok=True)
        for old in F.glob("*.png"):
            old.unlink()
        from PIL import Image
        for j, dt_ in enumerate([-0.10, 0.02, 0.12, 0.24, 0.40, 0.62]):
            i = min(range(len(A["meta"])), key=lambda n: abs(A["meta"][n]["t"] - (t_push + dt_)))
            Image.fromarray(A["frames"][i][60:500, 180:780]).save(F / f"f{j}_{A['meta'][i]['t'] - t_push:+.2f}.png")
        encode(D / "mujoco_push.mp4", [annotate(f, "MuJoCo：SLIP 上设计的 LQR 落脚律 + 伸展段能量注入", mt, A["fell"])
                                       for f, mt in zip(A["frames"], A["meta"])], 25)
        encode(D / "mujoco_energy.mp4", side_by_side(out["inject"], out["no_inject"], "有能量注入（落脚点 + 刚度调节）",
                                                     "无能量注入（只调落脚点）", 3.4), 25)
        for f in D.glob("mujoco_*.mp4"):
            if f.name not in ("mujoco_push.mp4", "mujoco_energy.mp4"):
                f.unlink()
    for v in out.values():
        v.pop("frames", None); v.pop("meta", None)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--out", default=str(ROOT.parent / "website" / "media"))
    a = ap.parse_args()
    res = scenarios(a.out if a.render else None)
    for name, r in res.items():
        print(f"== {name}: 跌倒 {r['fell']}")
        print("   顶点 vx:", " ".join(f"{s['vx']:.3f}" for s in r["apex"][:16]))
        print("   顶点 y :", " ".join(f"{s['y']:.3f}" for s in r["apex"][:16]))
        print("   每步足底滑移 触地侧/离地侧 (mm):", " ".join(f"{1000 * x['td']:.1f}/{1000 * x['lo']:.1f}" for x in r["slip"][:12]))
        print("   离地侧摩擦比峰值:", " ".join(f"{x['ratio_lo']:.3f}" for x in r["slip"][:12]))
    (ROOT / "data" / "mujoco_runs.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    import statistics as st
    push, noi = res["push_lqr"], res["no_inject"]
    lqi = res["push_lqi"]
    ab = {"base": push, **{name: res["abl_" + name] for name, _ in ABLATION[1:]}}
    nom = nominal(P); q, r = design_weights(nom)
    v_ss = push["apex"][-1]["vx"]
    summary = dict(
        params=dict(m_leg_total=M_THIGH + M_SHIN + M_FOOT, m_foot=M_FOOT, timestep=0.0002, kp_hip=KP_HIP, kd_hip=KD_HIP,
                    solref=BASE["solref"], solimp=[0.95, 0.99, 0.001], k_clip=[0.7, 1.6], cone="elliptic"),
        push=dict(v_ss=v_ss, v_err_pct=100 * (nom["vx"] - v_ss) / nom["vx"], slip_td_mm=1000 * st.median(s["td"] for s in push["slip"]),
                  slip_lo_mm=1000 * st.median(s["lo"] for s in push["slip"]), n_strides=len(push["apex"]) - 1, push_at=4, push_dv=0.3,
                  vx=[a["vx"] for a in push["apex"]], y=[a["y"] for a in push["apex"]]),
        noinj=dict(n_before_fall=len(noi["apex"]) - 1, t_fall=noi["fell"], y0=noi["apex"][0]["y"], y_end=noi["apex"][-1]["y"],
                   y=[a["y"] for a in noi["apex"]], vx=[a["vx"] for a in noi["apex"]]),
        inject=dict(y=[a["y"] for a in res["inject"]["apex"]], vx=[a["vx"] for a in res["inject"]["apex"]]),
        lqi=dict(qz_over_q=0.1, K=list(lqi_gains(nom["a"], nom["b"], q, q / 10, r)[0]),
                 pole_int=float(max(abs(lqi_gains(nom["a"], nom["b"], q, q / 10, r)[2]))),
                 v_ss=lqi["apex"][-1]["vx"], v_err_pct=100 * (nom["vx"] - lqi["apex"][-1]["vx"]) / nom["vx"], fell=lqi["fell"],
                 v_min_after_push=min(a["vx"] for a in lqi["apex"][5:]), v_min_after_push_lqr=min(a["vx"] for a in push["apex"][5:]),
                 vx=[a["vx"] for a in lqi["apex"]], y=[a["y"] for a in lqi["apex"]]),
        ablation={name: dict(m_leg=(M_THIGH + M_SHIN + M_FOOT) * cfg["leg"], mu=cfg["mu"], solref=cfg["solref"],
                             v_ss=ab[name]["apex"][-1]["vx"], dv_pct=100 * (ab[name]["apex"][-1]["vx"] - nom["vx"]) / nom["vx"],
                             y_ss=ab[name]["apex"][-1]["y"], fell=ab[name]["fell"],
                             foot_td_mm=1000 * st.median(s["td"] for s in ab[name]["slip"]))
                  for name, cfg in ABLATION})
    (ROOT / "data").mkdir(parents=True, exist_ok=True)
    (ROOT / "data" / "mujoco.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1),
                                                              encoding="utf-8", newline="\n")
