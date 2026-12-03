#!/usr/bin/env python3
"""연차보고서 '최신 연구 환경 변화에 대한 조사' 그림 2장.

  conda run -n av2 python src/viz_annual_report.py

수치는 전부 아래 표에 출처 링크와 함께 적었다(EvalAI leaderboard 는 2026-11-10 조회).
손으로 문서에 옮기지 말고 이 표를 고친 뒤 다시 그린다.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

OUT = os.path.join(os.path.dirname(__file__), "..", "docs", "figures", "annual_report")

# dataviz 기본 팔레트 slot 1·2 (밝은 면 검증값), 글자·축은 텍스트 토큰
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"

# ── 그림 1: 데이터셋 규모 ──────────────────────────────────────────────
# (이름, 총 시간 h, 수집 방식, 라벨, 출처)
DATASETS = [
    ("NGSIM",        1.5,  "aerial", "1.5 h · highway",           "https://doi.org/10.1109/ITSC.2018.8569552 표 I"),
    ("nuScenes",     5.5,  "fleet", "5.5 h · 2→6 s @2 Hz",        "https://arxiv.org/abs/1903.11027 표 1 + nuscenes-devkit prediction README"),
    ("highD",        16.5, "aerial", "16.5 h · highway",          "https://doi.org/10.1109/ITSC.2018.8569552 표 I"),
    ("Argoverse 1",  320,  "fleet", "320 h · 2→3 s @10 Hz",       "https://arxiv.org/abs/1911.02620 3.1절"),
    ("WOMD",         574,  "fleet", "574 h · 1→8 s @10 Hz",       "https://waymo.com/open/about/ 표 1"),
    ("Argoverse 2",  763,  "fleet", "763 h · 5→6 s @10 Hz",       "https://arxiv.org/abs/2301.00493 표 2"),
    ("Lyft Level 5", 1118, "fleet", "1,118 h · single route",        "https://arxiv.org/abs/2006.14480 표 2"),
]

# ── 그림 2: AV2 test 단일 에이전트 minADE6 (K=6, 5 s→6 s), 논문 보고치 ──
# (모델, 학회·연도, x 위치, minADE6, 앙상블?, 출처)
AV2 = [
    ("QCNet",         "CVPR'23",    2023.0, 0.65,  False, "https://doi.org/10.1109/CVPR52729.2023.01713 표 1"),
    ("QCNet",         "CVPR'23",    2023.0, 0.62,  True,  "https://doi.org/10.1109/CVPR52729.2023.01713 표 1"),
    ("ProphNet",      "CVPR'23",    2023.2, 0.68,  False, "https://arxiv.org/abs/2303.12071 표 3"),
    ("Forecast-MAE",  "ICCV'23",    2023.4, 0.709, False, "https://arxiv.org/abs/2308.09882 표 3"),
    ("Forecast-MAE",  "ICCV'23",    2023.4, 0.690, True,  "https://arxiv.org/abs/2308.09882 표 3"),
    ("SIMPL",         "RA-L'24",    2024.0, 0.72,  False, "https://arxiv.org/abs/2402.02519 표 II"),
    ("DeMo",          "NeurIPS'24", 2024.2, 0.61,  False, "https://arxiv.org/abs/2410.05982 표 1"),
    ("DeMo",          "NeurIPS'24", 2024.2, 0.60,  True,  "https://arxiv.org/abs/2410.05982 표 1"),
    ("Tamba",         "CVPR'25",    2025.0, 0.64,  False, "https://arxiv.org/abs/2503.10898 표 1 (앙상블 여부 미기재)"),
    ("FutureNet-LOF", "ICRA'25",    2025.2, 0.58,  True,  "https://arxiv.org/abs/2406.14422 표 1"),
]
LEADER = ("leaderboard 1위 IMR (2026-12-03 확인)", 0.5714)   # https://eval.ai/web/challenges/challenge-page/1719/leaderboard/4098 — brier-minFDE6 정렬 1위의 minADE6 (11-10·12-03 조회 동일)
TARGET = ("과제 2단계 목표 minADE6 0.75 m", 0.75)            # 작년(2025) 연차보고서 본문: 2단계 목표 minADE (k=6) 0.75 m


# ── 그림 3: 모델 × 데이터셋 — 각 논문이 결과를 보고한 데이터셋 ──────────────
COLS = ["Argoverse 1", "Argoverse 2", "WOMD", "nuScenes", "highD·NGSIM"]
# (모델, 연도, 보고한 데이터셋, 출처) — 본문·부록 표에 수치가 있는 것만
MATRIX = [
    ("VectorNet",        2020, ["Argoverse 1"],                      "https://arxiv.org/abs/2005.04259"),
    ("LaneGCN",          2020, ["Argoverse 1"],                      "https://arxiv.org/abs/2007.13732"),
    ("Trajectron++",     2020, ["nuScenes"],                         "https://arxiv.org/abs/2001.03093"),
    ("PGP",              2021, ["nuScenes"],                         "https://arxiv.org/abs/2106.15004"),
    ("HiVT",             2022, ["Argoverse 1"],                      "https://doi.org/10.1109/CVPR52688.2022.00862"),
    ("MTR",              2022, ["Argoverse 2", "WOMD"],              "https://arxiv.org/abs/2209.13508"),
    ("Wayformer",        2022, ["Argoverse 1", "WOMD"],              "https://arxiv.org/abs/2207.05844"),
    ("QCNet",            2023, ["Argoverse 1", "Argoverse 2"],       "https://doi.org/10.1109/CVPR52729.2023.01713"),
    ("ProphNet",         2023, ["Argoverse 1", "Argoverse 2"],       "https://arxiv.org/abs/2303.12071"),
    ("Forecast-MAE",     2023, ["Argoverse 1", "Argoverse 2", "WOMD"], "https://arxiv.org/abs/2308.09882"),
    ("LAformer",         2023, ["Argoverse 1", "nuScenes"],          "https://arxiv.org/abs/2302.13933"),
    ("MotionLM",         2023, ["WOMD"],                             "https://arxiv.org/abs/2309.16534"),
    ("MTR++",            2024, ["Argoverse 2", "WOMD"],              "https://arxiv.org/abs/2306.17770"),
    ("EDA",              2024, ["WOMD"],                             "https://arxiv.org/abs/2312.09501"),
    ("SIMPL",            2024, ["Argoverse 1", "Argoverse 2"],       "https://arxiv.org/abs/2402.02519"),
    ("DeMo",             2024, ["Argoverse 1", "Argoverse 2", "WOMD", "nuScenes"], "https://arxiv.org/abs/2410.05982"),
    ("SMART",            2024, ["WOMD"],                             "https://arxiv.org/abs/2405.15677"),
    ("MFTraj",           2024, ["Argoverse 1", "highD·NGSIM"],       "https://arxiv.org/abs/2405.01266"),
    ("FutureNet-LOF",    2025, ["Argoverse 1", "Argoverse 2"],       "https://arxiv.org/abs/2406.14422"),
    ("Trajectory Mamba", 2025, ["Argoverse 1", "Argoverse 2"],       "https://arxiv.org/abs/2503.10898"),
]


def fig_matrix(size=(6.6, 5.4), fs=8.5):
    fig, ax = plt.subplots(figsize=size, dpi=200)
    n = len(MATRIX)
    for i, (name, year, ds, _) in enumerate(MATRIX):
        y = n - 1 - i
        ax.hlines(y, -0.4, len(COLS) - 0.6, color=GRID, lw=0.6, zorder=0)
        for d in ds:
            ax.scatter(COLS.index(d), y, s=70, color=BLUE, edgecolor="white", linewidth=1.5, zorder=3)
    for x in range(len(COLS)):
        ax.vlines(x, -0.6, n - 0.4, color=GRID, lw=0.6, zorder=0)
    ax.set_yticks(range(n), [f"{m[0]} ({m[1]})" for m in reversed(MATRIX)], fontsize=fs, color=INK)
    ax.set_xticks(range(len(COLS)), [c.replace(" ", "\n", 1) if fs > 9 else c for c in COLS], fontsize=fs, color=INK)
    ax.xaxis.tick_top()
    ax.set_xlim(-0.5, len(COLS) - 0.5)
    ax.set_ylim(-0.6, n - 0.4)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    return fig


def setup():
    path = [f for f in font_manager.findSystemFonts() if "NotoSansCJK" in f and "Regular" in f]
    if path:
        font_manager.fontManager.addfont(path[0])
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=path[0]).get_name()
    plt.rcParams.update({"axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": MUTED,
                         "ytick.color": MUTED, "font.size": 10, "axes.unicode_minus": False})


def fig_datasets():
    fig, ax = plt.subplots(figsize=(6.6, 3.3), dpi=200)
    ys = range(len(DATASETS))
    for y, (name, h, kind, label, _) in zip(ys, DATASETS):
        car = kind == "fleet"
        ax.hlines(y, 1, h, color=GRID, lw=1, zorder=1)
        ax.scatter(h, y, s=70, marker="o" if car else "D", color=BLUE if car else ORANGE,
                   edgecolor="white", linewidth=1.5, zorder=3)
        ax.text(h * 1.25, y, label, va="center", fontsize=8.5, color=INK2)
    ax.set_yticks(list(ys), [d[0] for d in DATASETS], color=INK, fontsize=9.5)
    ax.set_xscale("log")
    ax.set_xlim(1, 30000)
    ax.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1,000"])
    ax.set_xlabel("공개된 총 주행 시간 [h, 로그 축]")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    h1 = ax.scatter([], [], marker="o", color=BLUE, label="autonomous vehicle fleet (urban, HD map)")
    h2 = ax.scatter([], [], marker="D", color=ORANGE, label="aerial perspective · fixed camera (highway)")
    ax.legend(handles=[h1, h2], loc="lower right", frameon=False, fontsize=8.5)
    fig.tight_layout()
    return fig


def fig_av2():
    fig, ax = plt.subplots(figsize=(6.6, 3.3), dpi=200)
    # 라벨 자리(dx, dy, ha, va) — 점·선과 겹치지 않게 점마다 정함
    place = {"ProphNet": (0.04, -0.004, "left", "top"), "Forecast-MAE": (-0.04, 0.004, "right", "bottom"),
             "FutureNet-LOF": (-0.04, 0.004, "right", "bottom")}
    for name, venue, x, v, ens, _ in AV2:
        ax.scatter(x, v, s=70, marker="D" if ens else "o", color=ORANGE if ens else BLUE,
                   edgecolor="white", linewidth=1.5, zorder=3)
        labelled = (not ens) or name == "FutureNet-LOF"
        if labelled:
            dx, dy, ha, va = place.get(name, (0.04, 0.004, "left", "bottom"))
            ax.text(x + dx, v + dy, f"{name} ({venue})", fontsize=8, color=INK2, ha=ha, va=va)
    for name in {a[0] for a in AV2 if a[4]}:   # 같은 모델의 단일↔앙상블을 잇는 선
        pts = [a for a in AV2 if a[0] == name]
        if len(pts) == 2:
            ax.plot([pts[0][2]] * 2, [pts[0][3], pts[1][3]], color=GRID, lw=1, zorder=1)
    ax.axhline(LEADER[1], color=MUTED, lw=1, ls="--", zorder=0)
    ax.text(2025.75, LEADER[1] - 0.004, f"{LEADER[0]} {LEADER[1]:.3f}", fontsize=8, color=MUTED,
            ha="right", va="top")
    ax.axhline(TARGET[1], color=INK2, lw=1.2, ls="--", zorder=0)
    ax.text(2022.55, TARGET[1] + 0.003, TARGET[0], fontsize=8, color=INK2, ha="left", va="bottom")
    ax.set_xlim(2022.5, 2025.8)
    ax.set_xticks([2023, 2024, 2025], ["2023", "2024", "2025"])
    ax.set_ylim(0.55, 0.775)
    ax.set_ylabel("AV2 test minADE6 [m]  (낮을수록 좋음)")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    h1 = ax.scatter([], [], marker="o", color=BLUE, label="single model")
    h2 = ax.scatter([], [], marker="D", color=ORANGE, label="ensemble")
    ax.legend(handles=[h1, h2], loc="upper right", bbox_to_anchor=(1.0, 0.84), frameon=False, fontsize=8.5)
    fig.tight_layout()
    return fig


def main():
    setup()
    os.makedirs(OUT, exist_ok=True)
    for name, fn in [("fig1_datasets.png", fig_datasets), ("fig2_av2_sota.png", fig_av2),
                     ("fig3_model_dataset.png", fig_matrix),
                     ("fig3_model_dataset_slide.png", lambda: fig_matrix((6.0, 4.75), 10))]:   # 슬라이드용: 글자 크게
        fig = fn()
        fig.savefig(os.path.join(OUT, name), facecolor="white")
        print("저장:", os.path.normpath(os.path.join(OUT, name)))


if __name__ == "__main__":
    main()
