# Mission 23 · 가상 신용 점수와 연체 예측

지정 생성기의 가상 데이터만 사용한 교육 실험이다. 2026-12-28 05:23~05:25 UTC, Python 3.13.5와 [버전 기록](reports/model_recipe.json)의 환경에서 실행했다. [원본 통계](reports/baseline.json)는 10,000행×8열, 결측 0, 양성 1,201건(12.01%)이다. 소득 하한은 1,500이고 신용 점수의 15% 분위수 292 미만에서 난수 조건을 한 번 더 적용한다.

## 새 clone에서 실행

루트에서 다음 순서로 실행한다. macOS/Linux에서는 활성화 명령을 source .venv/bin/activate로 바꾼다.

```powershell
python -m venv .venv
.venv/Scripts/Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python data_gen.py
python main.py baseline
python main.py regression
python main.py classification
python main.py export
git ls-files '*.csv'
```

시드 42의 원본과 층화 분할을 잠근다. 행 인덱스 기준 Train 8,000행(양성 961), Test 2,000행(240)이다. 6개 설명변수만 쓰며 credit_score와 is_overdue는 입력에서 제외한다. 각 fold 안에서 중앙값 대치와 표준화를 다시 학습한다. 범주형 분기는 미지 범주를 무시하며 별도 테스트로만 확인했다. 분류 기준은 규칙 2점, 두 모델 확률 0.5로 고정했다. 규칙은 최근 연체 ≥3, 부채비율 >0.7, 소득 <3000, 카드 >7, 연체 ≥1이며 부채비율 >0.5에 각 1점이다.

## 회귀와 분류 결과

| 회귀 | Train 5-fold 선택 α | Test RMSE(점) | MAE(점) | R² |
|---|---:|---:|---:|---:|
| Ridge | 1 | 30.12595 | 23.93279 | 0.86118 |
| Lasso | 0.1 | 30.12843 | 23.92969 | 0.86116 |

검증 및 Test 예측 직후 0~1,000점으로 제한한 뒤 지표를 계산했다. [Ridge](figures/ridge_path.png)는 점진적으로 줄고 [Lasso](figures/lasso_path.png)는 α=100에서 전 계수가 0이다. 수렴 경고는 없었다. [계수와 fold](reports/regression_lock.json) · [Test](reports/regression.json)

| 분류 | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| 모두 정상 | 0.8800 | 0 | 0 | 0 | 0.5000 |
| 규칙 | 0.8045 | 0.3411 | 0.6750 | 0.4531 | 0.8106 |
| 로지스틱 | 0.8785 | 0.4965 | 0.8750 | 0.6335 | 0.9505 |
| RF | 0.9030 | 0.5697 | 0.7833 | 0.6596 | 0.9423 |

두 분류기는 balanced를 적용했다. [18조합×5-fold](reports/classification_lock.json)에서 RF 200개 트리, 깊이 제한 없음, 잎 최소 5행이 평균 F1 0.675655로 선택됐다. [혼동행렬](figures/confusion.png)은 행이 실제, 열이 예측이다. RF는 FP 142, FN 52다. 모두 정상은 정확도 88%에도 양성을 하나도 찾지 못한다. [ROC](figures/roc.png)는 동점을 절반으로 센 순위 비교로 검산했다. 규칙의 AUC에는 점수 원값을 썼다. [평가표](reports/classification.json)에서 로지스틱의 AUC와 재현율이 더 높지만 RF의 F1이 높다.

[불순도 감소 중요도](figures/importance.png)에서 소득은 49.16%로 가장 크다. 생성식에서 소득이 점수에 직접 들어간다.

최근 연체 횟수 22.57%와 부채비율 16.65%가 뒤를 잇는다. 두 변수 모두 생성식에서 점수를 낮춘다.

분할 후보 수에 따라 중요도가 달라질 수 있다. 중요도 자체에는 인과성이나 기여 방향이 담기지 않는다. [첫 행과 확률 구간](reports/evidence.json)을 참고한다.

## Mission 24 전달

직접 생성한 local/m23의 finance_data.csv, split.npz, rf_pipeline.pkl, manifest.json만 수신 프로젝트의 같은 경로에 놓는다. export는 자신이 학습한 모델의 해시를 대조한 뒤 재로딩하고 Test 첫 10행의 클래스 1 확률 일치를 검증한다. 외부 pickle을 교체해 넣지 않는다. 생성물과 개인 평가 자료는 Git 제외이며 CSV 추적은 0건이다. SMOTE와 파생변수 보너스는 적용하지 않았다.
