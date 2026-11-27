"""
최소유동화속도(Umf) 예측 프로그램 — Streamlit 시연용
화공유체역학 팀프로젝트 1조

실행:  streamlit run app.py
"""
import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

G_DEFAULT = 9.81
BLUE, ORANGE, GREEN, GRAY, RED = "#1f4e8c", "#d9922e", "#1a9e77", "#8a90a3", "#c0392b"


# ---------------------------------------------------------------------------
# 계산엔진 (힘 평형 + Ergun 식)
# ---------------------------------------------------------------------------
def coefficients(dp, rho_p, rho_f, mu, emf, phi, g):
    """식 a·U² + b·U + c = 0 의 계수 (유효 직경 φs·Dp 사용)"""
    d = phi * dp
    a = 1.75 * rho_f / (emf ** 3 * d)
    b = 150.0 * mu * (1.0 - emf) / (emf ** 3 * d ** 2)
    c = -(rho_p - rho_f) * g
    return a, b, c


def umf_analytic(dp, rho_p, rho_f, mu, emf, phi, g):
    a, b, c = coefficients(dp, rho_p, rho_f, mu, emf, phi, g)
    return (-b + math.sqrt(b * b - 4 * a * c)) / (2 * a)


def umf_newton(dp, rho_p, rho_f, mu, emf, phi, g, tol=1e-12, max_iter=100):
    a, b, c = coefficients(dp, rho_p, rho_f, mu, emf, phi, g)
    u = -c / b  # 점성 항만 고려한 추정값: 항상 양의 근 오른쪽에서 출발
    for k in range(1, max_iter + 1):
        f = a * u * u + b * u + c
        df = 2 * a * u + b
        u_new = u - f / df
        if abs(u_new - u) / abs(u_new) <= tol:
            return u_new, k
        u = u_new
    return u, max_iter


def ergun_dp_per_L(u, dp, rho_f, mu, eps, phi):
    d = phi * dp
    return (150 * mu * (1 - eps) ** 2 / (eps ** 3 * d ** 2) * u
            + 1.75 * rho_f * (1 - eps) / (eps ** 3 * d) * u ** 2)


def wen_yu(dp, rho_p, rho_f, mu, g):
    ar = dp ** 3 * rho_f * (rho_p - rho_f) * g / mu ** 2
    re = math.sqrt(33.7 ** 2 + 0.0408 * ar) - 33.7
    return re * mu / (rho_f * dp)


def regime(re):
    if re < 20:
        return "층류 (점성 지배)"
    if re <= 1000:
        return "천이 영역"
    return "난류 (관성 지배)"


def expanded_eps(u, dp, rho_p, rho_f, mu, emf, phi, g):
    """유동화 후: 전체 ΔP가 층 무게로 일정 → Ergun/L = (ρp-ρf)(1-ε)g 를 만족하는 ε"""
    def f(e):
        return ergun_dp_per_L(u, dp, rho_f, mu, e, phi) - (rho_p - rho_f) * (1 - e) * g
    lo, hi = emf, 0.999
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def bisect_increasing(func, target, lo, hi, rel=1e-10):
    """func가 증가함수일 때 func(x) = target 인 x"""
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        if func(mid) < target:
            lo = mid
        else:
            hi = mid
        if (hi - lo) / hi < rel:
            break
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------------------
# 화면
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Umf 예측 프로그램", page_icon="🧪", layout="wide")
st.title("최소유동화속도(Umf) 예측 프로그램")
st.caption("Ergun 식 + 힘 평형 기반 계산 · 검증 · 송풍기 유량–압력 역설계 | 화공유체역학 1조")

with st.sidebar:
    st.header("입자 · 유체 조건")
    dp_um = st.number_input("입자 직경 Dp [μm]", 1.0, 20000.0, 500.0, 10.0)
    rho_p = st.number_input("입자 밀도 ρp [kg/m³]", 1.0, 25000.0, 2500.0, 100.0)
    rho_f = st.number_input("유체 밀도 ρf [kg/m³]", 0.01, 2000.0, 1.2, 0.1)
    mu_e5 = st.number_input("유체 점도 μ [×10⁻⁵ Pa·s]", 0.01, 100000.0, 1.8, 0.1)
    emf = st.number_input("최소유동화 공극률 εmf [-]", 0.20, 0.90, 0.45, 0.01)
    phi = st.number_input("구형도 φs [-]", 0.10, 1.00, 1.00, 0.05)
    g = st.number_input("중력가속도 g [m/s²]", 0.1, 50.0, G_DEFAULT, 0.01)

    st.header("송풍기 · 컬럼 조건")
    q_max = st.number_input("송풍기 최대 유량 Qmax [m³/h]", 0.1, 100000.0, 30.0, 1.0)
    p_max = st.number_input("송풍기 최대 압력 Pmax [kPa]", 0.1, 1000.0, 10.0, 0.5)
    d_col = st.number_input("컬럼 직경 D [m]", 0.005, 10.0, 0.10, 0.01)
    sf = st.number_input("안전계수 SF [-]", 1.0, 10.0, 1.5, 0.1)
    L = st.number_input("층 높이 L [m]", 0.01, 20.0, 0.30, 0.05)
    dist = st.number_input("분산판 손실 [층 ΔP의 %]", 0.0, 200.0, 30.0, 5.0)

dp = dp_um * 1e-6
mu = mu_e5 * 1e-5

# 입력 검증
errors = []
if rho_p <= rho_f:
    errors.append("입자 밀도가 유체 밀도보다 커야 유동화가 가능합니다 (ρp > ρf).")
if errors:
    for e in errors:
        st.error(e)
    st.stop()

# 순방향 계산
U = umf_analytic(dp, rho_p, rho_f, mu, emf, phi, g)
U_nr, iters = umf_newton(dp, rho_p, rho_f, mu, emf, phi, g)
dP_L = (rho_p - rho_f) * (1 - emf) * g
dP_mf = dP_L * L
area = math.pi * d_col ** 2 / 4
Q_mf = U * area * 3600
Re = rho_f * U * dp / mu
Ar = dp ** 3 * rho_f * (rho_p - rho_f) * g / mu ** 2
resid = abs(ergun_dp_per_L(U, dp, rho_f, mu, emf, phi) - dP_L) / dP_L
U_wy = wen_yu(phi * dp, rho_p, rho_f, mu, g)

# 송풍기 판정
U_allow = q_max / 3600 / area / sf
dP_req = (1 + dist / 100) * dP_mf
flow_ok = U <= U_allow
press_ok = dP_req <= p_max * 1000

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["① 계산 결과", "② 압력강하 · 층 팽창", "③ 변수별 영향", "④ 같은 ΔP에서 점도 비교", "⑤ 송풍기 판정 · 역설계"])

# ---------------- ① 계산 결과 ----------------
with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("최소유동화속도 Umf", f"{U:.4f} m/s")
    c2.metric("압력강하 ΔPmf", f"{dP_mf:,.0f} Pa", f"{dP_L:,.0f} Pa/m", delta_color="off")
    c3.metric("필요 유량 Qmf", f"{Q_mf:,.2f} m³/h")
    c4.metric("레이놀즈수 Remf", f"{Re:.1f}", regime(Re), delta_color="off")

    st.subheader("같은 답을 서로 다른 방법으로 확인")
    rel_nr = abs(U_nr - U) / U
    df = pd.DataFrame({
        "방법": ["근의 공식 (해석해)", f"뉴턴–랩슨 ({iters}회 수렴)", "힘 평형 잔차", "Wen & Yu 상관식 (참고)"],
        "값": [f"{U:.6f} m/s", f"{U_nr:.6f} m/s", f"{resid:.1e}", f"{U_wy:.4f} m/s"],
        "비교": ["기준", f"상대오차 {rel_nr:.1e}", "Ergun ΔP = 층 유효중량",
                f"차이 {abs(U_wy - U) / U * 100:.1f} % (공극률 가정 차이)"],
    })
    st.dataframe(df, hide_index=True, width="stretch")
    st.caption(f"아르키메데스수 Ar = {Ar:,.0f} · 계수 a, b, c는 유효 직경 φs·Dp = {phi * dp * 1e6:.0f} μm로 계산")

    with st.expander("사용한 식 보기"):
        st.latex(r"\frac{\Delta P_{mf}}{L} = (\rho_p-\rho_f)(1-\varepsilon_{mf})\,g")
        st.latex(r"\frac{\Delta P}{L} = 150\frac{\mu(1-\varepsilon)^2}{\varepsilon^3 D_p^2}U"
                 r" + 1.75\frac{\rho_f(1-\varepsilon)}{\varepsilon^3 D_p}U^2")
        st.latex(r"aU_{mf}^2 + bU_{mf} + c = 0,\quad U_{mf} = \frac{-b+\sqrt{b^2-4ac}}{2a}")

# ---------------- ② 압력강하 · 층 팽창 ----------------
with tab2:
    u_max = max(3 * U, 0.8)
    us = np.linspace(1e-6, u_max, 300)
    fixed = [ergun_dp_per_L(u, dp, rho_f, mu, emf, phi) * L for u in us]
    actual = [min(v, dP_mf) for v in fixed]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=us, y=fixed, name="고정층 식 연장 (가상)", line=dict(color=GRAY, dash="dot")))
    fig.add_trace(go.Scatter(x=us, y=actual, name="실제 압력강하", line=dict(color=BLUE, width=3)))
    fig.add_vline(x=U, line=dict(color=RED, dash="dash"), annotation_text=f"Umf = {U:.3f} m/s")
    fig.update_layout(height=380, xaxis_title="공탑 유속 U [m/s]", yaxis_title="층 압력강하 ΔP [Pa]",
                      yaxis_range=[0, dP_mf * 1.6], legend=dict(orientation="h", y=1.12), margin=dict(t=40))
    st.plotly_chart(fig, width="stretch")
    st.info(f"유동화 이후에는 유속을 높여도 압력강하가 층 무게인 {dP_mf:,.0f} Pa로 일정합니다. "
            "받쳐야 할 입자의 양이 그대로이기 때문입니다.")

    u_exp = st.slider("유동화 후 유속 U [m/s]", float(round(U, 3)), float(round(u_max, 2)),
                      float(min(max(0.5, U), u_max)), 0.01)
    eps_u = expanded_eps(u_exp, dp, rho_p, rho_f, mu, emf, phi, g)
    L_u = L * (1 - emf) / (1 - eps_u)
    c1, c2, c3 = st.columns(3)
    c1.metric("공극률 ε", f"{eps_u:.3f}", f"{eps_u - emf:+.3f}")
    c2.metric("층 높이 L", f"{L_u * 100:.1f} cm", f"{(L_u - L) * 100:+.1f} cm")
    c3.metric("입자 실제 높이 (1−ε)L", f"{(1 - eps_u) * L_u * 100:.1f} cm", "보존됨", delta_color="off")

# ---------------- ③ 변수별 영향 ----------------
with tab3:
    var = st.radio("바꿔 볼 변수", ["입자 직경 Dp", "입자 밀도 ρp", "유체 점도 μ", "공극률 εmf"], horizontal=True)
    if var == "입자 직경 Dp":
        xs = np.logspace(np.log10(50), np.log10(2000), 80)
        ys = [umf_analytic(x * 1e-6, rho_p, rho_f, mu, emf, phi, g) for x in xs]
        xt, logx = "입자 직경 Dp [μm]", True
    elif var == "입자 밀도 ρp":
        xs = np.linspace(max(rho_f * 1.01, 1000), 8000, 80)
        ys = [umf_analytic(dp, x, rho_f, mu, emf, phi, g) for x in xs]
        xt, logx = "입자 밀도 ρp [kg/m³]", False
    elif var == "유체 점도 μ":
        xs = np.linspace(1.0, 5.0, 80)
        ys = [umf_analytic(dp, rho_p, rho_f, x * 1e-5, emf, phi, g) for x in xs]
        xt, logx = "유체 점도 μ [×10⁻⁵ Pa·s]", False
    else:
        xs = np.linspace(0.38, 0.55, 80)
        ys = [umf_analytic(dp, rho_p, rho_f, mu, x, phi, g) for x in xs]
        xt, logx = "공극률 εmf [-]", False
    slope = np.gradient(np.log(ys), np.log(xs))
    fig = go.Figure(go.Scatter(x=xs, y=ys, line=dict(color=BLUE, width=3), name="Umf"))
    fig.update_layout(height=340, xaxis_title=xt, yaxis_title="Umf [m/s]", margin=dict(t=20))
    fig.update_xaxes(type="log" if logx else "linear")
    fig.update_yaxes(type="log")
    st.plotly_chart(fig, width="stretch")
    fig2 = go.Figure(go.Scatter(x=xs, y=slope, line=dict(color=ORANGE, width=2), name="S"))
    fig2.update_layout(height=220, xaxis_title=xt, yaxis_title="민감도 S = dlnUmf/dlnx", margin=dict(t=10))
    fig2.update_xaxes(type="log" if logx else "linear")
    st.plotly_chart(fig2, width="stretch")
    st.caption(f"Umf 범위: {min(ys):.4f} ~ {max(ys):.4f} m/s (약 {max(ys) / min(ys):.1f}배)")

# ---------------- ④ 같은 ΔP에서 점도 비교 ----------------
with tab4:
    mus = [1.0, 1.8, 3.0, 5.0]
    colors = [GREEN, BLUE, ORANGE, RED]
    us = np.linspace(1e-6, 0.6, 300)
    fig = go.Figure()
    rows = []
    for m, col in zip(mus, colors):
        dps = [ergun_dp_per_L(u, dp, rho_f, m * 1e-5, emf, phi) * L for u in us]
        fig.add_trace(go.Scatter(x=us, y=dps, name=f"μ = {m}×10⁻⁵ Pa·s", line=dict(color=col, width=2.5)))
        um = umf_analytic(dp, rho_p, rho_f, m * 1e-5, emf, phi, g)
        rows.append({"점도 μ [×10⁻⁵ Pa·s]": m, "Umf [m/s]": round(um, 3),
                     "U = 0.2 m/s에서 ΔP [Pa]": round(ergun_dp_per_L(0.2, dp, rho_f, m * 1e-5, emf, phi) * L)})
    fig.add_hline(y=dP_mf, line=dict(color="black", dash="dash"),
                  annotation_text=f"필요 ΔP = {dP_mf:,.0f} Pa (점도와 무관)")
    fig.update_layout(height=400, xaxis_title="공탑 유속 U [m/s]", yaxis_title="ΔP [Pa]",
                      yaxis_range=[0, dP_mf * 1.8], legend=dict(orientation="h", y=1.12), margin=dict(t=40))
    st.plotly_chart(fig, width="stretch")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.info("필요한 압력강하는 층 무게로 정해져 모든 점도에서 같습니다. "
            "점도가 클수록 같은 유속에서 입자를 더 세게 끌어 올려(점성 항 ∝ μU) 더 낮은 유속에서 도달 → Umf 감소.")

# ---------------- ⑤ 송풍기 판정 · 역설계 ----------------
with tab5:
    st.subheader("유동화 판정: 유량 조건 AND 압력 조건")
    c1, c2, c3 = st.columns(3)
    c1.metric("① 유량 조건", "충족 ✅" if flow_ok else "미충족 ❌",
              f"Umf {U:.3f} / 허용 {U_allow:.3f} m/s ({U / U_allow * 100:.0f}%)", delta_color="off")
    c2.metric("② 압력 조건", "충족 ✅" if press_ok else "미충족 ❌",
              f"필요 {dP_req / 1000:.1f} / 최대 {p_max:.1f} kPa ({dP_req / 1000 / p_max * 100:.0f}%)",
              delta_color="off")
    if flow_ok and press_ok:
        c3.success("### 유동화 가능")
    elif not press_ok and flow_ok:
        c3.error("### 유동화 불가\n압력 부족 → 고정층 유지 또는 편류")
    elif not flow_ok and press_ok:
        c3.error("### 유동화 불가\n유량 부족 → U < Umf")
    else:
        c3.error("### 유동화 불가\n유량·압력 모두 부족")

    st.divider()
    st.subheader("역설계: 이 송풍기로 띄울 수 있는 최대 입자")
    st.caption("최대 Dp는 현재 ρp로, 최대 ρp는 현재 Dp로 고정하여 탐색")

    # 최대 직경 (유량 조건) — Umf는 Dp에 대해 증가함수
    f_dp = lambda d: umf_analytic(d, rho_p, rho_f, mu, emf, phi, g)
    if f_dp(1e-7) >= U_allow:
        dp_max_flow = 0.0
    else:
        hi = 1e-3
        while f_dp(hi) < U_allow and hi < 1:
            hi *= 2
        dp_max_flow = bisect_increasing(f_dp, U_allow, 1e-7, hi) if hi < 1 else float("inf")
    dp_ok_press = press_ok  # 필요 압력은 Dp와 무관

    # 최대 밀도 (유량 조건과 압력 조건 각각)
    f_rho = lambda r: umf_analytic(dp, r, rho_f, mu, emf, phi, g)
    hi = max(rho_p, 1000.0)
    while f_rho(hi) < U_allow and hi < 1e7:
        hi *= 2
    rho_max_flow = bisect_increasing(f_rho, U_allow, rho_f * (1 + 1e-9), hi)
    rho_max_press = p_max * 1000 / ((1 + dist / 100) * (1 - emf) * g * L) + rho_f
    rho_final = min(rho_max_flow, rho_max_press)
    need_at_flow = (1 + dist / 100) * (rho_max_flow - rho_f) * (1 - emf) * g * L / 1000

    res = pd.DataFrame({
        "항목": ["허용 유속 Uallow", "최대 입자 직경 (유량 결정)", "유량 기준 최대 밀도",
               "그 밀도에서 필요 압력", "압력 기준 최대 밀도", "최종 최대 밀도", "밀도의 지배 제약"],
        "값": [f"{U_allow:.3f} m/s",
              ("압력 부족으로 불가" if not dp_ok_press else f"{dp_max_flow * 1e6:,.0f} μm"),
              f"{rho_max_flow:,.0f} kg/m³",
              f"{need_at_flow:.1f} kPa ({'충족' if need_at_flow <= p_max else '미충족'})",
              f"{rho_max_press:,.0f} kg/m³",
              f"{rho_final:,.0f} kg/m³",
              "압력" if rho_max_press < rho_max_flow else "유량"],
    })
    st.dataframe(res, hide_index=True, width="stretch")
    st.caption("압력이 정하는 최대 밀도  ρp,max = Pmax / [ (1+분산판비율)(1−εmf) g L ] + ρf  → 유량·컬럼 크기·입자 직경과 무관")
