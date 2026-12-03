# 최신 연구 환경 변화에 대한 조사 — 자율주행 데이터셋과 데이터셋별 최신 모델

> 2026 연차보고서 「1. 인지 증강화 기반 동적 객체 이동 궤적 예측 모델 개발 > 가. 최신 연구 환경 변화에 대한 조사」 담당분 · 2026-12-03 판
> 양식 HWP 에 들어간 본문과 같은 내용(번호 1) 가) • - 도 같음). 원본은 repo 밖 `annual_report/content_kim.py`, 그림은 `src/viz_annual_report.py`
> 리더보드 수치는 2026-12-03 재조회(11-10 과 동일). 논문 세부 수치의 근거는 `~/paper-kb/notes/` 각 노트

## 1) 자율주행 데이터셋 조사

### 가) 조사 배경과 범위

- 궤적 예측(motion forecasting) 연구는 공개 데이터셋과 그 benchmark, leaderboard 를 중심으로 발전해 왔으며, 어떤 데이터셋을 쓰는지에 따라 예측 구간·입력 정보·평가 지표가 달라짐
- 본 조사는 도심 궤적 예측에 주로 쓰이는 autonomous vehicle fleet 수집 데이터셋 5종(Argoverse 1, Argoverse 2, Waymo Open Motion Dataset (WOMD), nuScenes, Lyft Level 5)과, 본 과제 1단계에서 사용한 NGSIM 을 포함한 highway 데이터셋 2종(highD, NGSIM)을 대상으로 함
- 데이터셋마다 ① 데이터 종류와 수집 방법, ② 데이터 특성과 주로 쓰이는 task, ③ 이를 사용한 SOTA 모델의 활용 사례를 정리함

### 나) 데이터셋의 종류와 수집 방식

- autonomous vehicle fleet 수집
  - 자율주행 차량에 탑재한 camera, lidar, radar 로 주변 객체를 검출·추적(tracking)한 결과를 궤적으로 공개함
  - 장시간 주행 로그 중 상호작용이 있는 구간을 골라(mining) scenario 단위로 자르고, 대부분 HD map 을 함께 제공함
  - 해당 데이터셋: Argoverse 1·2, WOMD, nuScenes, Lyft Level 5
- aerial perspective (drone)·고정 camera 촬영
  - 도로를 위에서 촬영한 영상에서 차량을 추적함. 가림(occlusion)이 없어 위치가 정밀하나, highway 구간에 한정되고 교차로와 HD map 이 없음
  - 해당 데이터셋: highD (drone), NGSIM(고정 camera)
- fleet 수집 데이터는 tracker 출력이므로 잡음이 있음
  - 본 과제 3차년도 전처리 과정의 실측에서 Argoverse 2 의 heading 은 진행 방향이 아니라 차체(bounding box) 방향이었음
  - 11초 scenario 양 끝 0.5초 구간은 위치 차분으로 구한 속력이 실제의 약 절반으로 나타남 → 전처리에서 고려가 필요함

![](figures/annual_report/fig1_datasets.png)

> **그림 1.** 주요 궤적 예측 데이터셋의 공개 규모(총 주행 시간)와 observation → prediction 구간 (Argoverse 1 은 전체 로그 1,006 h 중 공개된 320 h, nuScenes 는 annotation 된 scene 기준)

### 다) 데이터셋별 특성

**표 1.** 주요 자율주행 데이터셋 비교

| Dataset | 지역 | 규모 | obs → pred | map | metric |
| --- | --- | --- | --- | --- | --- |
| Argoverse 1 (2019) | Pittsburgh, Miami | 324,557 × 5 s | 2 s → 3 s, 10 Hz | lane centerlines, driveable area, ground height | minADE / minFDE / MR / DAC |
| Argoverse 2 (2021) | 미국 6개 도시 | 250,000 × 11 s (763 h) | 5 s → 6 s, 10 Hz | lane segments, 3D lane boundaries, crosswalks | brier-minFDE6 / minADE6 / MR6 |
| WOMD (2021) | 미국 6개 도시 | 103,354 × 20 s (574 h) | 1 s → 8 s, 10 Hz | lane centers, road edges, crosswalks + traffic signal states | Soft mAP / mAP / minADE / MR |
| nuScenes (2020) | Boston, Singapore | 1,000 × 20 s | 2 s → 6 s, 2 Hz | semantic map (11 semantic layers) | minADE_k / MissRate_2_k / OffRoadRate |
| Lyft Level 5 (2020) | Palo Alto 단일 route | 170,000 × 25 s (1,118 h) | 5 s (baseline), 10 Hz | HD semantic map + aerial view | — |
| highD (2018) | 독일 highway | 110,000 vehicles (16.5 h) | — (25 fps) | — | — |
| NGSIM (2006) | 미국 highway | 9,206 vehicles (1.5 h) | — | — | — |

- Argoverse 1 (CVPR 2019, Argo AI)
  - Pittsburgh, Miami 에서 주행한 1,006 h 중 상호작용이 있는 320 h 를 mining 해 5 s 시퀀스 324,557 개(train 205,942 / val 39,472 / test 78,143)로 구성함
  - focal agent 1대의 과거 2 s 로 미래 3 s 를 예측하며, 주변 객체는 class 구분 없이 함께 제공함 (예측 대상은 차량)
  - 자율주행 공개 데이터셋 최초로 lane centerline vector map(선행·후행·좌우 이웃 연결, is_intersection, has_traffic_control, turn_direction 속성)을 제공함. driveable area 와 ground height 는 1 m 격자 raster 임
  - minADE, minFDE, MR 과 함께 map 준수 지표 DAC (Drivable Area Compliance)를 처음 도입함
- Argoverse 2 (NeurIPS 2021 Datasets and Benchmarks Track)
  - Sensor (1,000 scenarios), Lidar (20,000 scenarios, 라벨 없음), Motion Forecasting (250,000 scenarios) 세 데이터셋으로 구성되며, 궤적 예측에는 Motion Forecasting 을 사용함
  - Austin, Detroit, Miami, Palo Alto, Pittsburgh, Washington D.C. 6개 도시, 총 763 h, 고유 track 13.9 M 개이며, train / val / test 를 200,000 / 25,000 / 25,000 으로 나눔
  - 한 scenario 는 11 s @ 10 Hz(관측 5 s → 예측 6 s)이고, object type 은 10종(동적 5종: vehicle, bus, pedestrian, motorcyclist, cyclist + 정적 5종)임. track 상태는 2D 위치·속도·heading 이며 객체 크기(3D bounding box)는 제공하지 않음
  - 예측 대상은 focal agent 1대(11 s 완전 관측, interestingness 최고점)와 scored actors (multi-agent 과제의 채점 대상)임
  - scenario mining 은 30 s 로그 단위로 ① 객체 범주 ② 운동학(급선회·급가감속) ③ 지도 복잡도(교차로 통과·차로변경) ④ 사회적 맥락(주변 객체 밀집) ⑤ ego 와의 관계 5개 축의 점수를 매겨 상위 구간을 고름
  - map 은 scenario 마다 붙는 local vector HD map 으로, lane segment graph (3D 좌·우 차로 경계, 차선 도색 종류, 이웃·후속 연결), crosswalks, driveable area (3D polygon)로 구성됨. lane centerline 은 API 로 추론하며 제한속도·신호등 정보는 없음
  - 설계 원칙은 "크기보다 밀도"로, Argoverse 1 대비 scenario 수는 324k → 250k 로 줄었으나 예측 구간을 3 s → 6 s, 예측 객체 종류를 1종 → 5종으로 늘려 난이도를 높임
- Waymo Open Motion Dataset (WOMD, ICCV 2021)
  - 미국 6개 도시, 20 s scenario 103,354 개(v1.3.1 기준), 574 h, 고유 도로 1,750 km, 10 Hz 이며 객체는 차량·보행자·자전거 3종임
  - 학습 예제는 9.1 s 창(과거 1 s + 현재 + 미래 8 s)으로 자르며, 예측 대상은 장면당 최대 8개로 등속·직선을 따르지 않는 객체 쪽으로 편향해 고름
  - 의미 술어(semantic predicate)를 SQL 로 조합해 합류·차로변경·비보호 회전·보행자-차량 등 상호작용 장면을 mining 하고, interactive split 은 상호작용하는 2개 객체 쌍만 예측하게 해 joint prediction 을 평가함
  - offboard auto labeler 로 3D box (크기, heading)와 속도 라벨을 만들었고, map 은 0.5 m 간격 polyline (lane center, lane boundary 와 그 종류, road edge, stop sign, crosswalk, speed bump)과 traffic signal state 및 그 신호가 지배하는 차로로 구성됨
- nuScenes (CVPR 2020)
  - Boston, Singapore 의 84개 로그(15 h, 242 km)에서 20 s scene 1,000 개를 수동 선별했으며, camera 6, lidar 1, radar 5 의 360° 센서 데이터를 처음으로 함께 공개함
  - annotation 은 2 Hz keyframe 기준 23개 class, 3D box 1.4 M 개이며, 비 19.4 %·야간 11.6 % 장면을 포함함
  - 원 논문은 3D detection, tracking 데이터셋이며, prediction challenge (2 s → 6 s, K = 5·10, 지표 minADE_k, MissRate_2_k, OffRoadRate)는 이후 devkit 으로 추가됨. map 은 11개 semantic layer 와 baseline route 를 제공함
- Lyft Level 5 (CoRL 2020)
  - 차량 20대가 Palo Alto 의 단일 노선(약 10.9 km)을 4개월간 26,344 km 주행한 1,118 h 데이터이며, raw 센서 대신 사내 인식 시스템 출력(2.5D cuboid, 속도, 가속도, yaw)을 10 Hz 로 공개함
  - HD semantic map 은 15,242 개 주석(lane segment 8,505 개, 제한속도, 신호등, 교통표지 포함)과 74 km² 항공사진(6 cm/px)으로 구성됨
  - 단일 노선이 train / val / test 에 모두 들어가 있어 다른 지역에 대한 일반화는 평가하지 못함
- highD (ITSC 2018) · NGSIM (2006)
  - highD 는 고도 100 m 이상의 drone (4K, 25 fps)으로 독일 쾰른 인근 고속도로 6개 지점의 약 420 m 구간을 촬영했으며, 110,000 대·16.5 h, 차로변경 11,000 회 이상을 포함함
  - NGSIM 은 미국 고속도로 구간을 고정 camera 로 촬영한 데이터로 9,206 대·1.5 h 규모이며, 본 과제 1단계의 연속류 궤적 예측에 사용함
  - 두 데이터셋 모두 공식 prediction task·평가 지표가 정의되어 있지 않음

### 라) 평가 지표

- minADE_K / minFDE_K: K 개 예측 궤적 중 정답에 가장 가까운 궤적의 평균 / 최종 변위 오차(m). Argoverse 1 의 minADE 는 최종 오차가 가장 작은 궤적의 ADE 로 정의됨
- Miss Rate (MR_K): K 개 중 어느 궤적도 최종 위치 오차 2.0 m 안에 들지 못한 scenario 의 비율 (Argoverse)
- brier-minFDE_K: minFDE 에 (1 − p)² 를 더한 값으로, p 는 최선 궤적에 모델이 부여한 확률임. 오차와 확률 보정을 함께 반영하며 Argoverse 2 leaderboard 의 정렬 기준임
- WOMD 의 MR, mAP: 종·횡 방향 오차에 각각 임계를 두고 속도에 따라 0.5 ~ 1 배로 조정해 miss 를 판정하며, mAP 는 궤적 형태 8종(straight, left, right, U-turn, stationary 등)별 precision-recall 면적의 평균임. Overlap Rate 는 최고 신뢰도 예측이 다른 객체와 겹치는 비율임
- map 준수 지표: Argoverse 1 의 DAC, nuScenes 의 OffRoadRate 가 있으나 Argoverse 2, WOMD 의 공식 순위에는 쓰이지 않음
- Sim Agents (WOMD): 장면당 32개 rollout 을 생성해 kinematic, interactive, map-based 측정의 우도로 realism meta metric 을 산출함

### 마) 데이터셋 동향

- prediction horizon 이 길어지고 규모가 커짐
  - Argoverse 1 의 3초 → Argoverse 2 의 6초 → WOMD 의 8초, 수집 도시는 2개 → 6개로 늘어남
  - Argoverse 2 논문에서 3초로 학습한 model 을 6초로 평가하면 minFDE 가 2.91 m → 6.82 m 로 커져, 긴 horizon 에 맞춘 설계가 필요해짐
- map 표현이 vectorized HD map 으로 표준화됨
  - raster (bird-eye view image) 대신 vectorized HD map 이 일반화되었고, Argoverse 2 는 3D lane boundaries, crosswalks, WOMD 는 traffic signal states 까지 제공함
- task 가 single-agent 예측에서 multi-agent (joint), generative, end-to-end 로 확장됨
  - Waymo Open Dataset 2025 Challenges 는 단일 Motion Prediction 트랙 없이 E2E Driving, Scenario Generation, Sim Agents, Interaction Prediction 으로 운영됨

## 2) 데이터셋별 최신 모델 조사

### 가) 데이터셋별 주요 태스크와 대표 모델

- 같은 시기의 SOTA 모델이라도 어느 데이터셋에서 평가했는지가 연구 축에 따라 갈림
- 수치는 데이터셋마다 horizon, K, sampling rate 가 달라 데이터셋 안에서만 비교함

**표 2.** 데이터셋별 주요 태스크 및 대표 SOTA 모델

| Dataset | 주요 태스크 | 대표 SOTA 모델 | 그 외 task |
| --- | --- | --- | --- |
| Argoverse 1 | single-agent motion forecasting (2 s → 3 s) | VectorNet, LaneGCN, HiVT | 3D tracking |
| Argoverse 2 | single-agent · multi-agent motion forecasting (5 s → 6 s) | QCNet, QCNeXt, SIMPL, DeMo, FutureNet-LOF | 3D perception, point cloud forecasting (Sensor · Lidar Dataset) |
| WOMD | Motion Prediction, Interaction Prediction, Sim Agents | MTR, EDA, MotionLM, SMART | — |
| nuScenes | prediction challenge (2 s → 6 s), end-to-end perception · prediction · planning | PGP, LAformer, ViP3D, UniAD 계열 | 3D detection · tracking (원 과제) |
| Lyft Level 5 | motion forecasting, motion planning, simulation | — | — |
| highD · NGSIM | highway trajectory prediction, lane change | MFTraj | scenario-based safety validation (highD) |

![](figures/annual_report/fig3_model_dataset.png)

> **그림 2.** 주요 SOTA 모델이 결과를 보고한 데이터셋 — 2022년까지는 Argoverse 1, 2023년 이후는 Argoverse 2 가 주 benchmark 이고, WOMD 는 interaction, generative 계열, nuScenes 는 lane-graph, end-to-end 계열이 주로 사용함

### 나) SOTA 모델 구조의 변화

- scene encoding: rasterized BEV image (Trajectron++, Lyft Level 5 baseline) → vectorized polyline (VectorNet) → lane graph (LaneGCN, PGP) 순으로 바뀌었으며, 현재는 vectorized 표현이 표준임
- 좌표계: 예측 대상 agent 를 원점으로 두는 agent-centric (LaneGCN, MTR, DeMo)에서, 모든 장면 요소를 각자의 국소 좌표계에 두고 상대 관계만 쓰는 query-centric, instance-centric (QCNet, SIMPL)으로 이동함
  - query-centric 은 장면 안의 모든 agent 를 한 번에 예측하고, 관측 창이 이동할 때 이전 인코딩을 재사용할 수 있음 (QCNet: Argoverse 2 val 인코더 지연 82 ms → 13 ms)
- decoder: K 개 궤적을 한 번에 회귀(LaneGCN) → intention point, anchor 기반 query (MTR, ProphNet) → proposal 후 refinement 의 2단 구조(QCNet, Trajectory Mamba, FutureNet-LOF)로 발전함
- backbone: GNN → Transformer 를 거쳐, 최근에는 selective state-space model (Mamba)을 결합한 모델(DeMo, Trajectory Mamba)이 등장함
- 학습 방식: self-supervised pre-training (Forecast-MAE, masked autoencoder)과 언어 모델 방식의 next-token prediction (MotionLM, SMART)이 도입됨

**표 3.** 주요 SOTA 모델의 구조 비교 (parameters 는 각 논문 또는 비교 논문의 보고치)

| Model | scene encoding | 좌표계 | decoder | backbone | parameters |
| --- | --- | --- | --- | --- | --- |
| VectorNet (2020) | vectorized polyline | target 기준 정규화 | MLP 회귀 (K = 1) | GNN + self-attention | 72K |
| LaneGCN (2020) | lane graph (4종 연결) | agent 기준 | K 개 동시 회귀 + 신뢰도 | GNN (LaneConv) | 3.7M |
| HiVT (2022) | 상대 위치 벡터 | agent-centric (rotation-invariant) | Laplace mixture, 6 modes | Transformer | 0.66M / 2.5M |
| MTR (2022) | polyline | agent-centric | intention query 64 개 + 6단 refinement | Transformer | 65.8M |
| QCNet (2023) | polygon (lane, crosswalk) | query-centric | anchor-free proposal → anchor-based refinement | Transformer (factorized attention) | 7.3 ~ 7.7M |
| Forecast-MAE (2023) | vectorized polyline | 요소별 중심 정규화 | MLP (K = 6) | Transformer + MAE pre-training | 1.9M |
| MotionLM (2023) | early fusion (Wayformer) | 대상 agent 별 ego | discrete motion token, autoregressive | Transformer | 9M |
| SIMPL (2024) | vectorized polyline | instance-centric (symmetric) | Bézier 제어점 회귀 | Transformer (SFT) | 1.9M |
| DeMo (2024) | vectorized polyline | agent-centric | mode query + state query 결합 | Mamba + Transformer | 5.9M |
| SMART (2024) | motion, map token | query-centric (RPE) | next-token prediction | decoder-only Transformer | 1M ~ 101M |
| Trajectory Mamba (2025) | joint polyline | — | recurrent proposal → refinement | Mamba (selective SSM) | 4.54M |

### 다) Argoverse 1 — 2 s → 3 s, test, K = 6

**표 4.** Argoverse 1 test 결과 (K = 6, * ensemble)

| Model | 발표 | 핵심 (원문 표기) | minADE6 | minFDE6 | MR6 |
| --- | --- | --- | --- | --- | --- |
| LaneGCN | ECCV 2020 | lane graph, actor-map interactions | 0.870 | 1.362 | 0.162 |
| HiVT | CVPR 2022 | translation-invariant scene representation, rotation-invariant spatial learning | 0.774 | 1.169 | 0.127 |
| Wayformer * | ICRA 2023 | early fusion, latent query attention | 0.7675 | 1.1615 | 0.1186 |
| ProphNet | CVPR 2023 | anchor-informed proposals | 0.7726 | 1.1442 | 0.1121 |
| QCNet | CVPR 2023 | query-centric paradigm | 0.73 | 1.07 | 0.11 |
| SIMPL | RA-L 2024 | symmetric global feature fusion | 0.793 | 1.179 | 0.123 |
| Trajectory Mamba | CVPR 2025 | selective state-space model (SSM) | 0.72 | 1.07 | 0.09 |

- VectorNet (CVPR 2020)이 vectorized HD map 을 처음 도입한 뒤 lane graph (LaneGCN) → invariance (HiVT) → query-centric (QCNet)으로 이어지며 minADE6 가 0.87 m → 0.72 m 로 줄었음
- 2023년 이후 모델은 Argoverse 1·2 를 함께 보고하며, 3초 horizon 은 상위권 차이가 작아져 주 benchmark 가 Argoverse 2 로 옮겨감

### 라) Argoverse 2 — 5 s → 6 s, test, K = 6 (본 과제 주 데이터)

**표 5.** Argoverse 2 test single-agent 결과 (K = 6, 논문 보고치, * ensemble, leaderboard 는 2026-12-03 조회)

| Model | 발표 | 핵심 (원문 표기) | minADE6 | minFDE6 | 비고 |
| --- | --- | --- | --- | --- | --- |
| QCNet | CVPR 2023 | query-centric paradigm, anchor-free queries → anchor-based refinement | 0.65 | 1.29 | ensemble 0.62 / 1.19 |
| ProphNet | CVPR 2023 | agent-centric model with anchor-informed proposals | 0.68 | 1.33 | 코드 미공개 |
| Forecast-MAE | ICCV 2023 | masked autoencoders, self-supervised pre-training | 0.709 | 1.392 | ensemble 0.690 / 1.338 |
| SIMPL | RA-L 2024 | symmetric global feature fusion, Bernstein basis polynomials | 0.72 | 1.43 | 1.9M parameters, 공개 코드 |
| DeMo | NeurIPS 2024 | mode queries + state queries, Attention and Mamba | 0.61 | 1.17 | ensemble 0.60 / 1.11 |
| Trajectory Mamba | CVPR 2025 | selective state-space model (SSM), joint polyline encoding | 0.64 | 1.24 | 4.54M parameters |
| FutureNet-LOF * | ICRA 2025 | future context encoding, Lane Occupancy Field (LOF) | 0.58 | 1.07 | ensemble |
| IMR (leaderboard 1위) | 2025-09 제출 | 논문 미확인 | 0.5714 | 1.0684 | brier-minFDE6 1.6248 |

![](figures/annual_report/fig2_av2_sota.png)

> **그림 3.** Argoverse 2 test minADE6 (K = 6) — 논문 보고치. 같은 해 안의 가로 위치는 겹치지 않게 벌린 것이며, 위 점선은 본 과제 2단계 목표(0.75 m), 아래 점선은 leaderboard 1위 값임

- 1단계 평가 이후 최신 기술이 빠르게 진보하여, 2023년 이후 발표된 주요 모델의 단일 모델 minADE6 가 0.61 ~ 0.72 m 로 본 과제 2단계 목표(0.75 m)보다 낮음
- leaderboard 기준으로 Argoverse 2 논문의 2022-12-21 스냅샷 1위(BANet) minADE6 0.71 m 에서 2025-09 제출된 1위(IMR) 0.5714 m 까지 약 2년 9개월간 0.14 m 줄었으며, 2026-12-03 현재 196개 제출이 등록되어 있음
- challenge: CVPR 2023 WAD Argoverse Challenge multi-agent 부문은 QCNeXt, CVPR 2024 Argoverse 2 motion forecasting challenge 는 FutureNet-LOF 가 우승함
- multi-agent 과제에서는 QCNeXt 가 avgMinADE6 0.54 / avgMinFDE6 1.13 을 보고함
- 지도를 쓰지 않는 공개 구현 MFTF (Map Free Motion Forecasting Using Transformers, CRAT-Pred 기반)도 Argoverse 2 를 사용함 (논문·공식 수치 없음)

### 마) WOMD — 1 s → 8 s, test, K = 6

**표 6.** WOMD test 결과 (* ensemble)

| Model | 발표 | track | minADE | MR | mAP | Soft mAP |
| --- | --- | --- | --- | --- | --- | --- |
| Wayformer * | ICRA 2023 | Motion Prediction | 0.545 | 0.123 | 0.419 | — |
| MTR | NeurIPS 2022 | Motion Prediction | 0.6050 | 0.1351 | 0.4129 | — |
| MTR++ | TPAMI 2024 | Motion Prediction | 0.5906 | 0.1298 | 0.4329 | — |
| EDA | AAAI 2024 | Motion Prediction | 0.5718 | 0.1169 | 0.4401 | 0.4510 |
| MTR v3 * | 2024 Challenge 1위 | Motion Prediction | — | — | — | 0.4967 |
| MotionLM * | ICCV 2023 | Interaction Prediction | 0.8911 | 0.4115 | 0.2178 | — |
| Parallel ModeSeq | 2025 Challenge 1위 | Interaction Prediction | — | — | — | 0.2978 |

- WOMD 는 interaction 이 있는 agent 쌍을 명시적으로 label 해 joint prediction (Interaction Prediction)과 generative (Sim Agents) 연구의 주 benchmark 가 됨
  - MotionLM 은 궤적을 discrete motion tokens 로 바꿔 joint distribution 을 autoregressive 하게 생성했고, SMART 는 next token prediction 으로 Sim Agents 2024 에서 realism 0.7614 로 1위를 함
- 순위 지표가 min-of-K 거리가 아니라 mAP, Soft mAP 라서, 모델 설계도 mode 의 확률 품질(intention query, anchor 설계)에 집중됨 (MTR, EDA)
- Motion Prediction 부문은 MTR (2022 leaderboard 1위) → MTR++ (2023 Challenge 1위) → MTR v3(2024 Challenge 1위)로 MTR 계열이 이어서 1위를 함

### 바) nuScenes — 2 s → 6 s @2 Hz, test

**표 7.** nuScenes prediction test 결과 (DeMo 논문 Table 2 기준)

| Model | 발표 | 핵심 (원문 표기) | minADE5 | minADE10 | MR10 |
| --- | --- | --- | --- | --- | --- |
| Trajectron++ | ECCV 2020 | dynamically-feasible trajectory forecasting | 1.88 | — | — |
| PGP | CoRL 2021 | lane-graph traversals | 1.27 | — | — |
| LAformer | arXiv 2023 | lane-aware scene constraints | 1.19 | — | — |
| DeMo | NeurIPS 2024 | mode queries + state queries | 1.22 | 0.89 | 0.34 |

- nuScenes 는 full sensor suite (6 cameras, 5 radars, 1 lidar)를 제공해, 검출·추적·예측을 한 network 로 잇는 end-to-end perception, prediction 연구(ViP3D, UniAD 계열)의 주 benchmark 로 쓰임
- sampling rate 가 2 Hz 이고 scene 이 1,000개라, 궤적 예측 단독 benchmark 로는 Argoverse, WOMD 보다 덜 쓰임

### 사) highD · NGSIM — highway

- 공식 prediction benchmark 가 없어 논문마다 horizon·지표(RMSE 등)를 따로 정해 평가함 → 모델 간 직접 비교가 어려움
- 최근 모델은 highway 데이터와 urban 데이터를 함께 평가하는 추세임 (예: MFTraj, IJCAI 2024 — Argoverse 1, NGSIM, highD)

## 3) 조사 결과의 시사점

### 가) 성능 향상과 포화

- Argoverse 2 상위권 minADE6 가 0.57 ~ 0.65 m 에 모였고, leaderboard, WOMD Challenge 상위 기록 다수가 ensemble 임 → single model 을 같은 조건에서 비교해야 함
- 같은 모델도 데이터셋에 따라 순위가 바뀜 — Wayformer 는 WOMD 에서 전 지표 1위였으나 Argoverse 1 에서는 brier-minFDE 만 1위였고, DeMo 는 Argoverse 2 상위권이지만 nuScenes 에서는 LAformer (1.19)보다 minADE5 가 높았음(1.22)

### 나) 계산 자원과 경량 모델의 필요성

- 최근 SOTA 모델 대부분은 transformer 기반이며 학습에 GPU 8 ~ 32 장을 사용함. WOMD 상위 모델은 MTR 65.8M, MTR++ 86.6M, SMART 최대 101M 등 수십 M 이상의 parameters 를 사용함

**표 8.** 주요 모델의 규모와 학습 자원 (각 논문 보고치)

| Model | parameters | 학습 자원 | 대표 결과 |
| --- | --- | --- | --- |
| SMART | 1M ~ 101M | V100 × 32 | WOMD Sim Agents 2024 realism 0.7614 (101M) |
| MTR++ | 86.6M | GPU × 8, 30 epochs | WOMD 2023 Challenge 1위 |
| MTR | 65.8M | RTX 8000 × 8, 30 epochs | WOMD test mAP 0.4129 |
| ProphNet | — | V100 × 16, 60 epochs | AV2 minADE6 0.68 |
| FutureNet-LOF | — | A100 × 8 | AV2 minADE6 0.58 (ensemble) |
| QCNet | 7.3 ~ 7.7M | — | AV2 minADE6 0.65 |
| DeMo | 5.9M (22.8 GFLOPs) | RTX 3090 × 8, 60 epochs | AV2 minADE6 0.61 |
| Trajectory Mamba | 4.54M (27.3 GFLOPs) | RTX 3090 Ti × 8, 50 epochs | AV2 minADE6 0.64 |
| HiVT-128 | 2.5M | RTX 2080 Ti × 1, 64 epochs | AV1 minADE6 0.77 |
| SIMPL | 1.9M | RTX 3090 × 8, 50 epochs | AV2 minADE6 0.72 |
| Forecast-MAE | 1.9M | — | AV2 minADE6 0.709 |

- 반면 Argoverse 2 에서는 수 M 규모 모델도 목표치보다 낮은 오차를 보고함 — SIMPL, Forecast-MAE 는 1.9M parameters 로 minADE6 0.72 m·0.709 m 를 보고함
- 따라서 목표 성능치를 설정하고, 이에 근접한 경량 모델을 발굴하는 것이 중요함

### 다) 거리 지표 외 평가의 부재

- 상위 모델 대부분이 off-road·역주행 같은 map 준수 지표를 보고하지 않음
  - WOSAC 2023 에서 minADE 1위 모델(QCNeXt, 1.083)의 off-road likelihood 는 최하위(0.360)였음

### 라) 본 과제에의 적용

- 6초 horizon, scenario 별 HD map·활발한 leaderboard 를 갖춘 Argoverse 2 를 주 데이터로, 공개 코드가 있는 SOTA (SIMPL 등)를 비교 기준으로 삼음

### 마) 참고 자료

- Argoverse 1 — CVPR 2019, arXiv:1911.02620
- Argoverse 2 — NeurIPS 2021 Datasets and Benchmarks, arXiv:2301.00493, https://www.argoverse.org/av2.html
- Waymo Open Motion Dataset — ICCV 2021, arXiv:2104.10133, https://waymo.com/open/about/ (v1.3.1)
- nuScenes — CVPR 2020, arXiv:1903.11027, prediction challenge: github.com/nutonomy/nuscenes-devkit
- Lyft Level 5 (One Thousand and One Hours) — CoRL 2020, arXiv:2006.14480
- highD — IEEE ITSC 2018, doi:10.1109/ITSC.2018.8569552 (NGSIM 규모는 같은 논문 Table I)
- VectorNet — CVPR 2020, arXiv:2005.04259 / LaneGCN — ECCV 2020, arXiv:2007.13732 / HiVT — CVPR 2022, doi:10.1109/CVPR52688.2022.00862
- Wayformer — ICRA 2023, arXiv:2207.05844 / MTR — NeurIPS 2022, arXiv:2209.13508 / MTR++ — TPAMI 2024, arXiv:2306.17770
- QCNet — CVPR 2023, doi:10.1109/CVPR52729.2023.01713 / QCNeXt — arXiv:2306.10508 / ProphNet — CVPR 2023, arXiv:2303.12071
- Forecast-MAE — ICCV 2023, arXiv:2308.09882 / SIMPL — RA-L 2024, arXiv:2402.02519 / DeMo — NeurIPS 2024, arXiv:2410.05982
- Trajectory Mamba — CVPR 2025, arXiv:2503.10898 / FutureNet-LOF — ICRA 2025, arXiv:2406.14422
- MotionLM — ICCV 2023, arXiv:2309.16534 / SMART — NeurIPS 2024, arXiv:2405.15677 / EDA — AAAI 2024, arXiv:2312.09501
- Trajectron++ — ECCV 2020, arXiv:2001.03093 / PGP — CoRL 2021, arXiv:2106.15004 / LAformer — arXiv:2302.13933 / ViP3D — CVPR 2023, arXiv:2208.01582 / MFTraj — IJCAI 2024, arXiv:2405.01266
- Argoverse 2 leaderboard — eval.ai/web/challenges/challenge-page/1719 (2026-12-03 조회) / Waymo Open Dataset Challenges — waymo.com/open/challenges
- MFTF — github.com/narsisn/Argoverse2_Motion_Forecasting (공개 저장소, 논문 없음)
