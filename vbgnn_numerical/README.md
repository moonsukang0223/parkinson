# VB-GNN numerical code (Parkinson's disease manuscript)

이 코드는 *"Multi-omic causal discovery uncovers a mitochondrial-epigenetic feedback loop in Parkinson's disease"* 본문과 Supplementary Information(SI)에 나오는 수식을 NumPy/SciPy로 구현한 것입니다. PyTorch 없이 동작하며, 모든 기울기는 해석적으로 계산되고 유한차분으로 검증되어 있습니다.

## 구성

| 파일 | 내용 | 논문 위치 |
| --- | --- | --- |
| `vbgnn/regularizers.py` | EGS 손실 `λβ·D·Tr(ΠᵀΣΠ)`, 기울기, Hessian, 상수 경계, Shannon ablation, KL(A2), Gumbel-sigmoid, posterior-FDR 규칙 | SI 1.2, 2, 3 |
| `vbgnn/model.py` | Algorithm 1 전체: Gumbel 이완, GNN decoder, ELBO, Adam, Π 클리핑, FDR 선택, causal flux, do-개입(순환 그래프는 고정점 반복) | SI 1.1, 1.3 |
| `vbgnn/adversarial.py` | 측정된 교란변수에 대한 adversarial 조정(선형 판별기, 닫힌 해와 일치함을 확인) | 본문 Fig. 3 |
| `vbgnn/graphs.py` | ER-2 / ER-4 / SF-4 DAG, 비선형 ANM, 모듈 내 상관 잡음(ρ) | 본문 3.1 |
| `vbgnn/baselines.py` | PC, NOTEARS(선형). DAG-GNN·GraN-DAG·DCDI는 `gcastle`+PyTorch가 설치된 경우에만 실행 | 본문 3.2 |
| `vbgnn/metrics.py` | SHD, FDR, TPR | Table 1 |
| `scripts/verify_theory.py` | Proposition 1, Theorem 1(i–iii), Theorem 2, Gumbel 성질, posterior-FDR의 수치 검증(16개 항목) | SI 2–3 |
| `scripts/run_benchmark.py` | Table 1 재현 | 본문 Table 1 |
| `scripts/run_ablation.py` | Figure 2 재현(EGS vs Shannon, FDR vs ρ) | 본문 Fig. 2 |
| `scripts/run_real_data.py` | 실제 다중오믹스 데이터 파이프라인(`--demo`로 합성 데이터 시연) | 본문 4–5 |
| `tests/test_gradients.py` | 모든 해석적 기울기의 유한차분 검증 | — |

## 실행

```bash
python tests/test_gradients.py              # 기울기 검증
python scripts/verify_theory.py             # 정리 수치 검증 -> results/theory_checks.json
python scripts/run_benchmark.py --quick     # d=20, 5회 (논문 설정: 옵션 없이 실행, d=100, 100회)
python scripts/run_ablation.py  --quick     # d=20, 3회 -> results/figure2_ablation.png
python scripts/run_real_data.py --demo      # 실제 데이터: --layers rna=rna.csv epi=h3k27ac.csv ... --nuisance cov.csv
```

필요 패키지: numpy, scipy, pandas, scikit-learn, networkx, matplotlib.

## 두 가지 설정

- **`VB-GNN (SI)`**: SI에 적힌 목적함수를 그대로 구현한 설정입니다(EGS = `λβ(1-‖Π‖²_F)Tr(ΠᵀΣΠ)`, Π 초기값 = Sigmoid(A_prior), 순환 그래프에 대해 정규화되지 않은 pseudo-likelihood).
- **`VB-GNN (fixed)`**: SI에 없는 선택적 수정을 켠 설정입니다. 각 수정은 기본값에서 꺼져 있습니다.
  - `reg="egs_norm"`: `D_m = 1 - ‖Π‖²_F / m` (m = 후보 간선 수). D가 항상 0 이상이 되어 벌점으로 작동하고, Hessian은 여전히 유계입니다.
  - `l1_pi`: Π에 대한 선형 희소성 항.
  - `logdet=True`: 표본마다 `-log|det(I - J_f)|`를 더해 순환 SEM에서도 정규화된 밀도를 씁니다. d³ 비용이 들어 d ≤ 60에서 권장합니다.

## 결과 요약 (quick 설정: d=20, n=1000, ρ=0.5, 5회)

`results/benchmark_table.csv`, `results/ablation_summary.csv`, `results/theory_checks.json`에 저장됩니다.

1. **이론**: 16개 검증 항목이 모두 통과합니다. 기울기와 Hessian 공식, Proposition 1과 Theorem 1의 경계, Theorem 2의 불변성, posterior-FDR의 E[FDP|X] ≤ α가 모두 수치적으로 성립합니다.
2. **SI 목적함수의 부호 문제**: `D = 1 - ‖Π‖²_F`는 ‖Π‖²_F > 1이면 음수가 됩니다. Σ = I에서는 ‖Π‖²_F > 1/2부터 EGS 기울기가 모든 간선 확률을 1 쪽으로 밉니다. 간선이 200개인 희소한 참 그래프도 ‖Π‖²_F = 200이므로, SI 그대로의 VB-GNN은 거의 완전 그래프를 출력합니다(FDR 0.79–0.91, SHD ≈ 186–190).
3. **Table 1**: 이 시뮬레이터에서는 어느 VB-GNN 설정도 논문 Table 1의 수치(SHD 9–13, FDR 0.04–0.06)를 재현하지 못했습니다. 수정된 설정의 FDR(0.64–0.67)도 NOTEARS(0.42–0.51)보다 높았습니다.
4. **Figure 2 / 3.3절**: EGS와 Shannon의 FDR은 두 설정 모두에서 거의 같았습니다. SI 설정에서는 0.87–0.90, 수정 설정에서는 ρ=0.2일 때 0.58, ρ=0.8일 때 0.79–0.81이었습니다. 논문 Figure 2처럼 Shannon만 0.1에서 0.7로 오르고 EGS는 0.04–0.08에 머무는 차이는 나타나지 않았습니다. 정규화항 기울기의 최댓값은 SI 설정에서 EGS가 4,311–9,031, Shannon이 9.21이었습니다. Π를 ε=1e-4에서 클리핑하므로 Shannon 기울기는 ln(1e4)를 넘지 않습니다. 비유한(non-finite) 스텝은 두 방법 모두 0이었습니다.

이 결과는 이 시뮬레이터와 이 하이퍼파라미터에서 얻은 것입니다. 논문의 시뮬레이터(함수 형태, 잡음 크기, ρ의 정의, 하이퍼파라미터)는 원고에 명시되어 있지 않아 같은 설정을 보장할 수 없습니다. 논문 수치를 만든 원래 코드가 있다면 그 코드와 비교하는 것이 다음 단계입니다.

## 구현상 가정 (원고에 명시되지 않은 부분)

- decoder: `x_j = Σ_h C_jh tanh(A_jh m_j + b_jh) + E_j m_j + c_j`, `m = X(Ẑ∘W)` (메시지 전달 1층).
- 잡음 분산 σ_j²: 잔차의 지수이동평균(MLE).
- 시뮬레이션: f ∈ {tanh, sin, z + 0.3z²/(1+|z|)}, 가중치 ±[0.5, 2], 잡음 척도 0.5, 모듈 크기 10.
- "causal match score"(Table 3)는 원고에 정의가 없어서, 개입으로 생긴 하류 특징 변화와 (PD − control) 평균 차이 사이의 코사인 유사도로 대신 구현했습니다. 개입한 노드 자체는 점수 계산에서 제외합니다.
- 결측 층은 기본적으로 모든 층이 있는 표본만 쓰고(`--missing intersect`), 선택적으로 평균 대치(`--missing mean`)를 쓸 수 있습니다.
