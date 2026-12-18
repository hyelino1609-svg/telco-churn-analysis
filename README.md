# Telco Customer Churn Analysis

### 설명 가능한 머신러닝 기반 고객 이탈 예측 및 리텐션 전략 분석

## Key Results

- ROC-AUC: 0.8298
- Recall: 72.46%
- Precision: 53.98%
- Lift: 2.03x
- Final Model: Random Forest
- Explainability: Global & Local SHAP
[View Analysis Notebook](telco_customer_churn.ipynb)

## 1. 프로젝트 개요

고객의 서비스 이용 정보와 계약 특성을 활용해 고객 이탈을 예측하고, 모델의 예측 근거를 설명하는 개인 데이터 분석 프로젝트입니다.

단순히 예측 성능을 높이는 것을 넘어 통계적 검정, 모델 비교, 임계값 최적화, 오분류 비용 분석 및 SHAP을 통해 분석 결과를 비즈니스 의사결정으로 연결하고자 하였습니다.

## 2. 데이터

- 데이터: IBM Telco Customer Churn
- 출처: [Kaggle Dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- 데이터 규모: 7,043명의 고객, 21개 변수
- 목표변수: Churn
- 전체 고객 이탈률: 26.54%

## 3. 기술 스택

- Language: Python
- Environment: Jupyter Notebook
- Data Analysis: Pandas, NumPy
- Visualization: Matplotlib, Seaborn
- Statistical Analysis: SciPy, Statsmodels
- Machine Learning: Scikit-learn, LightGBM
- Explainable AI: SHAP

## 4. 분석 과정

1. 데이터 수집 및 전처리
2. 탐색적 데이터 분석(EDA)
3. 카이제곱 독립성 검정 및 Cramér's V 분석
4. VIF를 통한 다중공선성 확인
5. 머신러닝 모델 학습 및 성능 비교
6. 클래스 가중치 및 임계값 최적화
7. 오분류 비용 민감도 분석
8. 최종 테스트 데이터 평가
9. SHAP 기반 글로벌·개별 고객 분석
10. 고객 유지 전략 제안

## 5. 검증 데이터 모델 성능 비교

![Model Comparison](figures/model_comparison.png)

| Model | ROC-AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.8600 | 0.6981 | 0.5936 | 0.6416 |
| Balanced LR | 0.8594 | 0.5177 | 0.8209 | 0.6350 |
| LR without TotalCharges | 0.8583 | 0.6879 | 0.5775 | 0.6279 |
| Balanced Random Forest | 0.8581 | 0.5195 | 0.8182 | 0.6355 |
| Random Forest | 0.8572 | 0.7137 | 0.4332 | 0.5391 |
| Balanced LightGBM | 0.8514 | 0.5397 | 0.7807 | 0.6383 |
| LightGBM | 0.8510 | 0.6678 | 0.5214 | 0.5856 |

*모든 모델에 기본 분류 임계값 0.5를 적용한 결과입니다.*

로지스틱 회귀가 가장 높은 ROC-AUC를 기록하였으나, 고객 이탈을 최소 75% 식별한다는 목표 아래 임계값을 조정하여 모델을 비교한 결과 Random Forest가 가장 높은 Precision을 달성하였습니다.

이를 근거로 Random Forest를 최종 모델로 선정하였습니다.

## 6. 최종 테스트 성능

![Confusion Matrix](figures/confusion_matrix.png)

- Model: Random Forest
- Threshold: 0.3486
- Test samples: 1,409

| Metric | Score |
|---|---:|
| ROC-AUC | 0.8298 |
| Average Precision | 0.6248 |
| Accuracy | 0.7630 |
| Precision | 0.5398 |
| Recall | 0.7246 |
| F1-score | 0.6187 |

전체 고객의 약 35.6%를 개입 대상으로 선정하여 실제 이탈 고객의 72.5%를 식별하였습니다.

무작위 고객 선정 대비 약 2.03배의 Lift를 달성하였습니다.

## 7. SHAP 분석

### Global Explanation

![SHAP Importance](figures/shap_importance.png)

![SHAP Summary](figures/shap_summary.png)

| Feature | Mean Absolute Grouped SHAP Value |
|---|---:|
| Contract | 0.0704 |
| tenure | 0.0464 |
| InternetService | 0.0455 |
| OnlineSecurity | 0.0369 |
| TechSupport | 0.0334 |

계약 유형과 가입 기간이 모델 예측에 가장 크게 기여하였습니다.

### Local Explanation

True Positive, False Positive, False Negative 고객의 Waterfall Plot을 비교하여 모델의 예측 근거와 오분류 특성을 분석하였습니다.

이를 통해 유사한 계약 조건과 가입 기간을 가진 고객이라도 실제 이탈 여부가 다를 수 있음을 확인하였습니다.

## 8. 주요 인사이트

- 월 단위 계약 고객의 이탈률은 42.71%로, 2년 계약 고객의 2.83%보다 높았습니다.
- 통계적 유의성과 모델의 예측 기여도는 서로 다른 개념임을 확인하였습니다.
- 클래스 가중치 및 임계값 조정을 통해 Precision과 Recall의 Trade-off를 분석하였습니다.
- SHAP을 활용하여 모델의 예측 근거뿐 아니라 오분류 사례도 분석하였습니다.


## 고객 유지 전략 제안

EDA와 SHAP 분석에서 발견한 주요 고객 특성을 기반으로 다음과 같은 리텐션 전략을 제안합니다.

| 고객군 | 분석 근거 | 제안 전략 |
|---|---|---|
| 월 단위 계약 고객 | 이탈률 42.71%, SHAP 중요도 1위 | 장기 계약 전환 혜택 |
| 가입 초기 고객 | 짧은 가입 기간의 양의 SHAP 기여도 | 가입 초기 서비스 안내 및 만족도 점검 |
| 광섬유 인터넷 및 기술 지원 미가입 고객 | 높은 이탈률 및 예측 기여도 | 기술 지원 체험 및 서비스 품질 점검 |
| 전자수표 결제 고객 | 이탈률 45.29% | 자동결제 전환 혜택 |
| 높은 월 이용 요금 고객 | 이탈 고객의 높은 평균 월 요금 | 이용 패턴에 적합한 요금제 제안 |

### 비용 기반 개입 전략

이탈 예측값만을 기준으로 모든 고객에게 혜택을 제공하는 것이 아니라, 예상 고객생애가치(LTV), 개입 비용, 개입 효과를 함께 고려한 전략이 필요합니다.

현재 데이터에는 실제 고객생애가치와 캠페인 반응 데이터가 포함되어 있지 않으므로, 본 프로젝트에서는 가상의 오분류 비용을 활용하여 비용 민감도 분석을 수행하였습니다.

제안된 전략은 관찰 데이터의 연관성과 모델의 예측 근거를 바탕으로 한 가설입니다. SHAP 기여도가 실제 개입 효과를 의미하지는 않으므로, 향후 A/B 테스트와 업리프트 모델링을 통해 전략의 효과를 검증할 필요가 있습니다.


## 9. 한계 및 향후 개선 방향

- 테스트 데이터 Recall은 검증 단계에서 설정한 75% 목표에 미치지 못했습니다.
- 초기 EDA는 전체 데이터에 대해 수행하였으므로 완전히 독립적인 탐색 전 테스트셋을 확보하지는 못했습니다.
- 일부 설명변수 사이의 의존성이 SHAP 기여도 해석에 영향을 줄 수 있습니다.
- 실제 고객 개입 비용 정보가 없어 오분류 비용 분석은 가상의 비용을 기반으로 수행하였습니다.
- 실제 고객 유지 전략의 효과를 검증하기 위해 향후 인과추론, 업리프트 모델링 및 A/B 테스트를 학습하고자 합니다.

## 10. 실행 방법

필요한 라이브러리를 설치한 후 `telco_customer_churn.ipynb`를 Jupyter Notebook에서 실행합니다.

데이터는 Notebook 내 KaggleHub 코드를 통해 다운로드할 수 있습니다.
