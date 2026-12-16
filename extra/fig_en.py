"""英文版图的文字对照（FIG_LANG=en 时由 common.save 调用）：整串精确匹配优先，其次按片段替换。
替换后仍含中文的文字会被记下并在保存时报错，避免英文图里漏掉中文。"""
import re

EXACT = {
    "只在伸展段调刚度（常值）": "constant stiffness change in extension only",
    "只调落脚点": "foot placement only",
    "落脚点＋刚度": "foot placement + stiffness",
    "地面高度": "ground height",
    "触地高度": "touchdown height",
    "(a) 相对地面的顶点高度误差（$h=\\pm1$ cm）": "(a) Apex height error w.r.t. ground ($h=\\pm1$ cm)",
    "台阶幅值 $h$ / mm": "Step amplitude $h$ / mm",
    "成功率 / %": "Success rate / %",
    "(b) 20 组地形、每组 30 步": "(b) 20 terrains, 30 strides each",
    "Riccati 递推": "Riccati recursion",
    "PMP 逆向打靶": "PMP backward shooting",
    "步数 $k$": "Step $k$",
    "(a) 最优控制序列": "(a) Optimal control sequence",
    "凝聚 QP、CasADi 与递推之差\n$<7\\times10^{-13}$ m": "Condensed QP and CasADi vs. recursion\n$<7\\times10^{-13}$ m",
    "$(\\mu_2/\\mu_1)^{N}$ 参考": "$(\\mu_2/\\mu_1)^{N}$ reference",
    "时域长度 $N$": "Horizon length $N$",
    "(b) 有限时域趋于无限时域": "(b) Finite to infinite horizon",
    "非线性最优与 LQR 之差": "Nonlinear optimum vs. LQR",
    "直接法与间接法之差": "Direct vs. indirect",
    "斜率 2": "slope 2",
    "(c) 非线性问题的双轨对照": "(c) Nonlinear: direct vs. indirect",
    "(a) 两个步态周期的质心轨迹": "(a) CoM trajectory over two strides",
    "腾空相": "flight",
    "支撑相": "stance",
    "支撑时间 / ms": "Stance time / ms",
    "(b) 地面反力": "(b) Ground reaction force",
    "(c) 摩擦比": "(c) Friction ratio",
    "差分步长 $\\varepsilon$": "Difference step $\\varepsilon$",
    "相对误差（对照变分法）": "Relative error (vs. variational)",
    "(a) 中心差分与变分法": "(a) Central differences vs. variational",
    "$A$（手写 RK4）": "$A$ (own RK4)",
    "$B$（手写 RK4）": "$B$ (own RK4)",
    "$h^4$ 参考线": "$h^4$ reference",
    "积分步长 $h$ / s": "Step size $h$ / s",
    "闭式解（符号推导）": "Closed form (symbolic)",
    "手写 Riccati 迭代": "Riccati iteration (own code)",
    "开环 $-0.02$": "Open loop $-0.02$",
    "(a) 等能量扰动": "(a) Iso-energy perturbations",
    "摩擦锥裕度": "Friction-cone limit",
    "(b) 落脚点修正量": "(b) Foot-placement correction",
    "$v_x$（调度前馈）": "$v_x$ (scheduled feedforward)",
    "(c) 水平冲击 +0.3 m/s": "(c) Horizontal push +0.3 m/s",
    "闭环乘子 $a-bK$": "Closed-loop multiplier $a-bK$",
    "本文权重": "Chosen weights",
    "闭环乘子": "Closed-loop multiplier",
    "(a) 闭环乘子随权重比": "(a) Multiplier vs. weight ratio",
    "$a/b$（无差拍）": "$a/b$ (deadbeat)",
    "(b) 增益随权重比": "(b) Gain vs. weight ratio",
    "饱和 LQR": "Saturated LQR",
    "降增益 LQR": "Reduced-gain LQR",
    "(a) 定高度水平冲击（触地侧）": "(a) Fixed-height push (touchdown)",
    "(b) 等能量减速扰动（离地侧）": "(b) Iso-energy deceleration (liftoff)",
    "冲击 $\\Delta v$ / (m/s)": "Push $\\Delta v$ / (m/s)",
    "减速扰动 $|\\delta v_0|$ / (m/s)": "Deceleration $|\\delta v_0|$ / (m/s)",
    "(c) $\\delta v_0=-0.9$ 首步支撑相": "(c) First stance, $\\delta v_0=-0.9$",
    "ZOH（按每步作用量归一）": "ZOH (per-stride normalized)",
    "仅更新步修正": "Correction at update steps only",
    "更新间隔 $N=T_s/T^*$": "Update interval $N=T_s/T^*$",
    "(a) 相同物理时长的 Gramian": "(a) Gramian, equal physical time",
    "$J^*(N)/J^*(1)$ 仅更新步": "$J^*(N)/J^*(1)$, update steps only",
    "更新间隔 $N$": "Update interval $N$",
    "(b) 最优代价与增益": "(b) Optimal cost and gain",
    "步态周期 $T^*$ / s": "Stride period $T^*$ / s",
    "(c) 步态周期的影响": "(c) Effect of stride period",
    "无约束 LQR": "Unconstrained LQR",
    "速度偏差 $x$ / (m/s)": "Velocity deviation $x$ / (m/s)",
    "(a) 显式控制律": "(a) Explicit control law",
    "Hessian 条件数（以 $u$ 为变量）": "Hessian condition number ($u$ as variable)",
    "Hessian 条件数（预稳定）": "Hessian condition number (pre-stabilized)",
    "两种写法的 $|\\Delta u_0|$ / m": "$|\\Delta u_0|$ between formulations / m",
    "预测时域 $N_p$": "Prediction horizon $N_p$",
    "(b) 凝聚 QP 的数值条件": "(b) Conditioning of the condensed QP",
    "未离地": "no liftoff",
    "离地竖直速度非正": "non-positive liftoff velocity",
    "双输入 $v_x$": "Dual-input $v_x$",
    "仅落脚点 $v_x$（第 1 步后摔倒）": "Foot placement only $v_x$ (falls after stride 1)",
    "(a) 定高度冲击 $-0.3$ m/s": "(a) Push at fixed height $-0.3$ m/s",
    "刚度调节 $w$ / %": "Stiffness modulation $w$ / %",
    "(b) 顶点高度与两路输入": "(b) Apex height and the two inputs",
}
# 运行时拼出来的文字：正则 → 替换
PATTERNS = [
    (re.compile(r"（\$N\\geq(\d+)\$ 时为 0）"), r" (zero for $N\\geq\1$)"),
    (re.compile(r"^\(b\) 积分步长收敛（斜率 ([\d.]+)）$"), r"(b) Step-size convergence (slope \1)"),
    (re.compile(r"^非线性 ([+-]?[\d.]+)$"), r"Nonlinear \1"),
    (re.compile(r"^线性预测 ([+-]?[\d.]+)$"), r"Linear prediction \1"),
]
# 兜底的片段（长的在前）
FRAGMENTS = sorted({
    "（": " (", "）": ")", "，": ", ", "：": ": ", "、": ", ",
    "顶点高度": "apex height", "顶点速度": "apex speed", "水平速度": "horizontal speed", "落脚量": "foot placement",
    "离地角": "liftoff angle", "触地角": "touchdown angle", "摩擦比": "friction ratio", "冲击": "push",
    "步": "stride", "时间": "time", "代价": "cost", "增益": "gain", "调度": "scheduled", "开环": "open loop",
    "闭环": "closed loop", "双输入": "dual input", "单输入": "single input", "跌倒": "fall", "摔倒": "fall",
}.items(), key=lambda kv: -len(kv[0]))
CJK = re.compile(r"[一-鿿　-〿＀-￯]")


def translate(s):
    if s in EXACT:
        return EXACT[s]
    out = s
    for rx, rep in PATTERNS:
        out = rx.sub(rep, out)
    if CJK.search(out):
        for zh, en in FRAGMENTS:
            out = out.replace(zh, en)
    return out
