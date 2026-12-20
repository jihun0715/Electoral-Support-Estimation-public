# Electoral Support Estimation

미국 대선의 **날짜별 전국 지지율과 불확실성**을 추정하는 PyTorch 프로젝트다. 매일 Distribution Transformer(DT)가 뉴스와 경제지표를 읽어 지지율 분포를 갱신한다. 여론조사가 발표되면 추론 중인 가우시안 혼합분포(GMM)에 조사 결과를 반영한다.

[실행 방법](#실행-방법) · [일별 모델](#일별-모델과-두-보정-경로) · [학습과 추론](#선거별-학습과-추론) · [100일 비교 실험](#가상기사-100일-비교-실험) · [평가 지표](#평가-지표-읽는-법) · [상태와 공분산](#예제로-이해하는-지지율-상태와-공분산) · [DT 코어](#dt-코어-사용법)

## 실행 방법

### 미국 대선 데이터 준비

**DT 실행 확인과 단위 테스트는 데이터 없이 실행할 수 있다.** 실제 선거를 학습하거나 평가하려면 [데이터 출처와 입력 파일 작성법](DATA_SOURCES.md)에 따라 각 선거 연도의 자료를 준비한다.

- 기본 경로는 `dataset/us_presidential/current/<선거연도>/`다. 각 폴더에 `daily.csv`, `polls.csv`, `outcome.csv`를 두고 뉴스 실험에는 `news.jsonl`도 추가한다.
- 이 저장소에는 실제 선거 자료, 뉴스 원문·요약, 학습된 체크포인트가 없다. [가상기사](dataset/synthetic/news.jsonl)는 100일 비교 실험 전용이다.
- 학습과 테스트는 [모델 설정](configs/model.yaml)에 지정된 Qwen 인코더를 불러온다. 로컬 캐시가 없으면 처음 실행할 때 Hugging Face에 연결해야 한다.

### Docker 환경

저장소 루트에서 Linux amd64 이미지를 빌드하고 컨테이너의 Bash를 연다. 이미지에는 PyTorch 2.9.1과 CUDA 12.8.1이 포함된다.

```bash
./scripts/build.sh
./scripts/docker_run.sh
```

- `docker_run.sh`는 기본으로 `--gpus all`을 사용한다. Linux 호스트에 NVIDIA GPU, 드라이버와 NVIDIA Container Toolkit이 필요하다. [Container Toolkit 설치 안내](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
- **코드와 데이터**는 호스트 프로젝트 폴더와 연결된 `/workspace`에 저장한다. `exit`으로 컨테이너를 종료하면 컨테이너는 삭제되고 이 폴더의 변경 사항은 호스트에 남는다.

### DT 실행 확인

컨테이너 안에서 합성 데이터로 DT 학습 한 단계와 테스트를 실행한다. GPU에서 검사하려면 첫 명령에 `--device cuda`를 붙인다.

```bash
python -m scripts.check_dts
python -m unittest discover -s tests -v
```

<details>
<summary>로컬 CPU에서 같은 검사 실행하기 (Python 3.11)</summary>

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m scripts.check_dts
python -m unittest discover -s tests -v
```

</details>

### 학습과 테스트 실행

저장소 루트에서 학습을 실행하면 검증 손실이 가장 낮은 체크포인트를 저장한다. 테스트 명령은 기존 체크포인트를 바로 읽을 수 있다.

```bash
python -m src.train --config configs/train.yaml
python -m src.test --config configs/test.yaml
```

| 설정 파일 | 주요 설정 | 기본 출력 |
| --- | --- | --- |
| [train.yaml](configs/train.yaml) | 학습·검증 연도, 뉴스 집계 방식, 배치 크기, 역전파 구간, 손실 가중치 | `runs/article_mean_4B/best.pt` |
| [test.yaml](configs/test.yaml) | 테스트 연도, 체크포인트, 공표 금지기간, 영상 속도 | `runs/article_mean_4B/test_predictions.csv`, `test_predictions_<연도>.mp4`, `test_predictions_<연도>_trend.mp4` (CSV와 같은 폴더) |
| [ablation.yaml](configs/ablation.yaml) | [가상기사 100일 비교 실험](#가상기사-100일-비교-실험)의 선거 연도, 체크포인트, 기사 필터 | `runs/ablation/<연도>/`에 `daily.csv`, `results.json`, `sensitivity.png` |

테스트가 끝나면 선거별로 두 영상을 저장한다. 기본 분포 영상은 위쪽 날짜에 해당하는 민주(DEM)·공화(REP)·기타/미정(NEU, CSV의 `other_pct`) 지지율을 같은 0~100% 축에 표시한다. 각 곡선은 그날 사후분포의 지지율 평균과 표준편차로 근사한 가우시안이다. 세 곡선의 최고 높이를 1로 맞췄으므로 불확실성은 폭으로 읽는다. 축 아래의 링은 그날 실제로 보정에 사용한 개별 조사의 발표값이고, 같은 날 여러 건은 행을 나눠 표시한다. 공표 금지기간에는 모델 곡선만 움직인다.

추세 영상(`_trend.mp4`)은 선거일까지 남은 시간을 가로축으로 사용한다. 점은 그날까지 보정에 사용한 개별 조사, 선은 민주·공화·기타/미정의 일별 사후 평균이다. 각 선 끝의 세로 막대는 현재 평균에서 위아래로 사후 표준편차 1개만큼 뻗으며, 0~100% 범위 안에 표시된다. 각 프레임은 해당 날짜까지의 결과만 보여준다. 두 영상은 `video_days_per_second`를 공유한다. 기본값 8은 1초에 8일을 표시하며, 0이면 CSV만 저장한다.

## 일별 모델과 두 보정 경로

**검증·테스트에서는** 전날의 GMM을 뉴스·경제지표로 먼저 갱신한다. 사용할 조사가 있으면 조사값을 채점한 직후 GMM을 보정한다. 같은 날 여러 건이면 원본 행 순서대로 처리해 두 번째 조사는 첫 번째 조사까지 반영한 분포에서 채점한다.

```mermaid
flowchart TD
    prior["전날의 GMM"] --> dt["DT 갱신"]
    news["그날의 기사 임베딩"] --> obs["일별 관측 벡터"]
    econ["그날의 경제지표"] --> obs
    obs --> dt
    dt -->|사용할 조사 없음| finalState["오늘의 최종 GMM"]
    dt -->|사용할 조사 있음| poll["조사 1건 채점 후 GMM 보정"]
    poll -->|다음 조사| poll
    poll -->|당일 조사 처리 완료| finalState
```

**학습에서는** 각 여론조사를 표본오차가 있는 관측값으로 사용한다. 같은 날의 모든 조사를 동일한 DT 출력에서 채점한 뒤, 선거별로 조사일마다 한 번 추첨한다. `train.yaml`의 `filter.poll_correction_prob`(기본 0.2) 확률로 당일 조사 전체를 순서대로 반영하고, 그 외에는 DT 출력을 그대로 다음 날에 넘긴다. 0이면 학습 중 보정을 끄고 1이면 모든 조사일에 보정한다.

### 뉴스와 경제지표로 관측 벡터 만들기

`train.yaml`의 `dday_filter.enabled`는 기본값이 `true`다. 각 선거의 `outcome.csv`에 기록된 선거일에는 기사 전체를 공란으로 처리해 뉴스 벡터가 0이 된다. 이 설정은 학습·검증에 함께 적용되며, 테스트는 `best.pt`에 저장된 값을 사용한다. 해당 설정이 없는 기존 체크포인트는 이전처럼 당일 기사도 사용한다.

[train.yaml](configs/train.yaml)의 `news_filter`에서 기사 필터를 설정한다. 기본값은 `enabled: true`다. 기사의 **제목 + 줄바꿈 + 요약**을 고정 Qwen으로 인코딩하고, `prompt`의 임베딩과 코사인 유사도가 `threshold` 이상이면 그 기사를 사용한다. 기본 기준점 `0.3637`은 0.6B 모델의 64차원 제목·요약 표본에서 정한 값이다. 프롬프트 전문과 기준점(-1~1)은 여기서 바꿀 수 있다. `enabled: false`면 요약이 있는 모든 기사가 추첨 대상이다.

`max_articles_per_day`의 기본값은 8이다. 요약이 있는 후보가 상한을 넘으면 무작위 순서로 한 건씩 검사하고, 8건이 통과하는 즉시 멈춘다. 탈락한 기사는 통과 건수에서 제외한다. 후보를 다 검사해도 8건에 못 미치면 통과한 기사만 사용한다. 학습은 에포크마다 다시 추첨하고, 검증·테스트는 같은 데이터와 시드에서 같은 표본을 사용한다.

날짜별 관측을 만들 때 그날 기사만 필터링한다. 첫 기사 판정 때 프롬프트를 한 번 인코딩하며, 날짜와 에포크를 넘어 보관하는 값은 이 프롬프트 벡터 하나다. 학습과 검증은 이 벡터를 공유하고, 테스트에서는 체크포인트에 저장된 프롬프트로 다시 한 번 계산한다.

| 설정값 | 하루치 뉴스 벡터 계산 | `max_length` 적용 대상 |
| --- | --- | --- |
| `article_mean` (기본) | 뽑힌 기사의 벡터를 FP32로 평균 낸다. 필터가 켜져 있으면 당일 판정에 쓴 벡터를 그대로 사용한다. | 기사 한 건 |
| `daily_document` | 뽑힌 기사를 JSONL 순서대로 빈 줄로 구분해 한 문서로 합친 뒤 한 번 인코딩한다. | 합친 문서. 토큰 상한을 넘으면 뒷부분이 잘린다. |

Qwen은 입력의 마지막 토큰 벡터에서 지정 차원을 취해 L2 정규화한다. 학습 중에도 인코더 가중치와 평가 모드를 고정한다. 학습 기본 모델은 4B, 임베딩은 64차원이며 입력당 상한은 8,192토큰이다. [model.yaml](configs/model.yaml) · [0.6B 모델 카드](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) · [4B 모델 카드](https://huggingface.co/Qwen/Qwen3-Embedding-4B)

두 방식 모두 사용할 기사가 0건이면 뉴스 벡터를 0으로 채운다. 하루치 뉴스 벡터 뒤에 아래 **당일 경제지표**를 한 번 붙여 선거별로 하루 한 번 DT를 갱신한다. 각 지표는 배치 내 선거 순서의 유한한 값으로 구성된 `[B]` 텐서다.

테스트는 `best.pt`의 `model_config.news_filter`에서 활성화 여부·프롬프트·기준점을, `model_config.observation`에서 집계 방식과 기사 수 상한을 복원한다. 필터 설정이 없는 기존 체크포인트는 필터를 끈 상태로 동작한다. 상한 도입 전의 다중 기사 체크포인트는 모든 유효 기사를 사용하고, 집계 방식도 기록되지 않은 초기 체크포인트는 하루 한 건을 추첨한다. 한 건을 뽑는 `random_article` 모드에서도 필터가 켜져 있으면 그 기사의 판정에 쓴 벡터를 사용한다.

| 순서 | 경제지표 | 열 이름 |
| --- | --- | --- |
| 1 | 미국 실업률 | `unemployment_pct` |
| 2 | 소비자물가 상승률 | `cpi_yoy_pct` |
| 3 | 휘발유 물가 상승률 | `gasoline_cpi_yoy_pct` |
| 4 | 10년물 국채 수익률 | `treasury_10y_pct` |
| 5 (선택) | 실업수당 청구 추세 | `claims_4wk_change_pct` |

기본 관측 크기는 `[B, 1, 68]`이다(기사 임베딩 64차원 + 경제지표 4개). `include_claims: true`로 마지막 열을 켜면 `[B, 1, 69]`가 된다.

<details>
<summary>Python에서 뉴스·경제 갱신과 여론조사 보정 호출하기</summary>

```python
import torch
from src.model import ElectoralSupportModel, correct_with_poll

checkpoint = torch.load("runs/article_mean_4B/best.pt", map_location="cpu", weights_only=True)
model = ElectoralSupportModel(checkpoint["model_config"]).eval()
model.dts.load_state_dict(checkpoint["dts"])

# prior는 [B,K,D] 평균을 가진 GMM, articles_by_day는 날짜별 기사 목록이다.
news_state = model.correct_with_news(prior, articles_by_day, economy)
poll_only_state = correct_with_poll(prior, poll_z, poll_covariance_z)
# 두 관측을 모두 쓰는 날
combined_state = model.correct_with_poll(news_state, poll_z, poll_covariance_z)
```

`correct_with_poll`은 GMM에 직접 작용한다. 입력은 상태와 같은 로그비율 좌표의 조사값 `[B,D]`와 양의 정부호 조사 오차 공분산이다. 여기서 `D`는 상태 차원이다. 공분산은 `[D,D]`로 배치 전체가 공유하거나 `[B,D,D]`로 개별 지정한다. 함수는 성분별 우도로 혼합 가중치를 갱신하고 각 성분의 평균과 공분산도 보정한다. [조사 보정 구현](src/model/poll.py)

</details>

## 선거별 학습과 추론

### 선거 시나리오와 초기분포

| 단계 | 기본 선거 연도 |
| --- | --- |
| 학습 | 1984, 1988, 1992, 1996, 2000, 2004, 2008, 2012 |
| 검증 | 1980 |
| 테스트 | 2016 |

연도는 YAML 목록이나 `"1984, 1988"` 같은 문자열로 지정한다. `batch_size`는 동시에 처리할 **독립 선거 수**이며 기본값은 1이다. 학습 시 에포크마다 선거 순서를 섞고, 각 선거 안에서는 날짜순으로 진행한다.

**시작 prior**는 직전 대선의 실제 득표율로 정한다. 그 로그비율을 중심으로 같은 비중과 폭의 가우시안 성분을 대칭 배치한다. 각 선거의 개표 결과는 그 선거 마지막 날에 예측을 채점할 때 사용한다.

1980년 시나리오는 자료가 시작되는 1979년 10월 1일부터 진행한다. 초기값은 1976년 개표 결과인 민주 50.1%·공화 48.0%다. 1984년 학습 시나리오에서는 그때 이미 공개된 1980년 개표 결과가 prior의 중심이다. [미국 인구조사국 대선 통계](https://www2.census.gov/prod2/statcomp/documents/1977-07.pdf)

### 역전파를 끊는 시점

`detach_mode`는 역전파가 거슬러 올라갈 구간을 정한다. 배치의 각 선거에서 한 구간씩 처리하고, 학습에 쓰는 손실이 있으면 역전파 직후 가중치를 한 번 갱신한다. 다음 구간은 직전의 GMM 값과 갱신된 모델 가중치로 시작한다. 손실의 가중치와 선거별 정규화 기준은 모든 구간에 동일하게 적용한다.

| `detach_mode` | 구간이 끝나는 시점 |
| --- | --- |
| `fixed_steps` (기본) | `unroll_length`일마다. 기본값은 30일이다. |
| `after_poll` | 조사일의 모든 조사 손실을 계산한 직후 |
| `hybrid` | 위 두 시점 중 먼저 도달한 날. 다음 날부터 새 구간의 일수를 센다. |

### 테스트에서 여론조사 공표 금지기간 설정하기

`configs/test.yaml`의 `poll_blackout_days`는 **선거일을 포함한 마지막 N일**을 뜻한다. `0`이면 모든 조사를 사용한다. 예를 들어 2016년 11월 8일 선거에 `7`을 지정하면 다음과 같다.

| 기간 | 상태 갱신과 출력 |
| --- | --- |
| 11월 1일까지 | 매일 뉴스·경제지표를 반영하고 조사일에는 여론조사도 보정에 사용한다. |
| 11월 2~8일 | 뉴스·경제지표로만 갱신한다. 매일 CSV의 `poll_count`는 0이다. |
| 11월 8일 | 그날의 최종 분포로 개표 NLL과 양당 득표율 오차를 계산한다. |

테스트는 체크포인트에 저장된 DT와 모델·조사 설정을 복원한다. `predictions_csv`에는 매일 최종 분포의 민주·공화·기타 지지율 평균(%)과 표준편차(%p)를 쓴다. 금지기간을 바꾸면 `polls`와 `poll_nll`은 실제 사용한 조사만 집계하므로, 같은 체크포인트에서 기간별 예측력을 비교할 때는 선거일 `outcome_nll`과 `two_party_vote_error_pp`를 보면 된다.

## 가상기사 100일 비교 실험

**뉴스나 경제지표 하나를 바꾸면 모델이 추정한 민주당 양당 득표율이 얼마나 달라질까?** 학습된 체크포인트 하나로 28개 조건을 비교한다. 이 실험은 입력 변화에 대한 모델의 민감도를 측정한다. 실제 유권자에게 미친 인과 효과는 알 수 없다.

```bash
python -m src.ablation --config configs/ablation.yaml
```

[ablation.yaml](configs/ablation.yaml)에서 `checkpoint`와 `test_scenarios`를 지정한다. 인코더와 기사 집계 방식은 체크포인트에서 복원한다. 평가 대상 선거에는 최소 101일의 일별 데이터가 필요하다. 실제 뉴스와 비교하려면 뉴스 자료도 준비한다. 체크포인트의 `train_scenarios`에 기록된 학습 연도별 `daily.csv`도 읽는다.

기본 실험인 2016년 대선에서는 시나리오 시작부터 7월 31일까지 실제 뉴스·경제지표·여론조사를 반영한다. **8월 1일부터 선거일인 11월 8일까지 100일간은 여론조사를 차단한다.** 모든 조건이 7월 31일의 같은 GMM에서 출발하고, 이후에는 각 조건의 갱신 결과를 다음 날로 넘긴다. `test.yaml`의 `poll_blackout_days`를 바꿔도 이 실험의 차단 기간은 100일로 고정된다.

### 비교 조건

| 구분 | 바꾸는 입력 |
| --- | --- |
| 기준선과 뉴스 제거 (2개) | `real`은 실제 뉴스와 경제지표를 사용한다. `no_news`는 뉴스 벡터만 0으로 바꾼다. |
| 가상기사 단독 (4개) | 실제 뉴스 대신 민주당(D) 또는 공화당(R)의 악재(`D_bad`, `R_bad`)나 중립적인 일정 보도(`D_neutral`, `R_neutral`) 한 건을 넣는다. |
| 실제 뉴스와 혼합 (2개) | `D_bad_added`, `R_bad_added`는 같은 실제 기사 묶음에 해당 정당의 악재 한 건을 넣는다. 선택한 실제 기사 수가 상한에 도달한 날에는 첫 번째 기사를 교체한다. |
| 경제지표 변경 (20개) | 실제 뉴스는 유지하고 실업률, 소비자물가 상승률, 휘발유 물가 상승률, 10년물 국채 수익률 중 하나만 바꾼다. 지표마다 차단 직전 값 고정(`hold`), 매일 실제값 대비 ±1%p(`plus`, `minus`), 학습 기간의 10·90백분위수 고정(`low`, `high`)을 비교한다. |

[가상기사 목록](dataset/synthetic/news.jsonl)은 `day` 1~100 순서로 하루에 네 기사를 담는다. 악재와 중립 보도는 각각 정당명만 다른 한 쌍이다. 체크포인트의 `dday_filter`가 켜져 있으면 선거일에는 실제·가상 뉴스를 모두 비운다. 이때 가상기사 노출은 최대 99일이고, 평균에는 선거일까지 100일이 모두 들어간다.

`prompt_based_filter`는 `null`이면 체크포인트 설정을 따르고, `true` 또는 `false`이면 이번 실행에서만 기사 필터를 켜거나 끈다. 켜려면 체크포인트에 프롬프트와 임계값이 있어야 한다. 필터를 켜도 기사 수 상한은 유지되며, 통과한 기사만 상한에 포함된다. 가상기사가 탈락하면 단독 조건에서는 뉴스 벡터가 0이 되고, 혼합 조건에서는 실제 기사 묶음을 그대로 쓴다. 양당을 비교할 때는 터미널에서 두 기사 모두 통과한 날(`both`)과 한쪽만 통과한 날(`one-sided`)을 함께 확인한다.

### 결과 읽기

터미널의 `A - B`는 두 조건에서 추정한 민주당 양당 득표율의 일별 차이(%p)다. 예를 들어 `R_bad - D_bad`의 `Mean`이 **+0.06%p**라면 민주당의 추정 득표율이 공화당 악재 조건에서 평균 0.06%p 더 높았다는 뜻이다. `Mean |Δ|`와 `Max |Δ|`는 각각 일별 차이의 절댓값에 대한 평균과 최댓값이다. `D-1`과 `D-Day`는 선거 전날과 당일의 부호 있는 차이다.

기본 출력 위치는 `runs/ablation/2016/`이다. 같은 연도로 다시 실행하면 기존 파일을 덮어쓰므로 여러 실행을 비교할 때는 `output_dir`을 다르게 지정한다.

| 파일 | 내용 |
| --- | --- |
| `daily.csv` | 날짜와 28개 조건별 민주당 양당 득표율 추정치(%) |
| `results.json` | 적용한 설정, 이력·실험 기간, 기사 통과·교체 건수, 조건 간 비교 통계(%p) |
| `sensitivity.png` | 기준선 `real` 대비 **100일 평균 변화량**을 나타낸 막대그래프(300 dpi). 왼쪽은 뉴스 제거·악재 단독·혼합 5개 조건, 오른쪽은 각 경제지표를 1%p 올린 4개 조건이다. 위로 뻗은 파란 막대는 민주당, 아래로 뻗은 빨간 막대는 공화당에 유리한 방향이다. |

## 평가 지표 읽는 법

**득표율을 몇 %p 틀렸는지** 보려면 양당 득표율 절대오차를, **실제 결과에 예측 분포가 얼마나 높은 밀도를 뒀는지** 보려면 NLL을 읽는다. 두 지표 모두 같은 평가 조건에서 낮을수록 좋다.

### 양당 득표율 절대오차 (%p)

민주당과 공화당의 전국 득표율을 각각 $D,R$라 두면, 양당 표 가운데 민주당 몫은 $q=D/(D+R)$다. 선거일 GMM에서 계산한 이 비율의 기댓값을 개표 결과의 양당 비율 $q_\star$와 비교한다.

```math
e_{\mathrm{pp}}=100\left|\mathbb{E}_{\mathrm{GMM}}\!\left[\frac{D}{D+R}\right]-q_\star\right|
```

예측이 **52.0%**, 실제가 **50.5%**라면 그 선거의 `two_party_vote_error_pp=1.50`이다. 높게 예측하든 낮게 예측하든 오차의 크기가 같으면 점수도 같다.

### 조사 NLL, 개표 NLL, 종합 손실

NLL(음의 로그우도)은 관측값에서 평가한 확률밀도에 음의 로그를 취한 값이다. 예측 분포의 중심과 폭, 각 가우시안 성분의 비중이 모두 점수에 영향을 준다. 성분 $k$의 비중을 $w_k$, 평균을 $\mu_k$, 공분산을 $P_k$라 할 때, 두 NLL은 같은 로그비율 좌표에서 다음과 같이 계산한다.

```math
\begin{aligned}
L_{\mathrm{poll}}(y_z) &= -\log\!\left[\sum_k w_k\,\mathcal{N}(y_z;\mu_k,P_k+R_z)\right],\\
L_{\mathrm{outcome}}(z_\star) &= -\log\!\left[\sum_k w_k\,\mathcal{N}(z_\star;\mu_k,P_k)\right].
\end{aligned}
```

조사값 $y_z$의 점수에는 표본오차 공분산 $R_z$가 들어간다. 선거일 개표값 $z_\star$는 측정오차가 없는 정답으로 취급해 최종 GMM에서 한 번 채점한다. [손실 계산 구현](src/loss.py)

**예측 손실**은 선거마다 조사 NLL의 평균과 개표 NLL을 합친 값이다. 기본 가중치는 `poll_weight`가 0.5, `outcome_weight`가 1.0이다.

```math
L_{\mathrm{election}}
=\lambda_{\mathrm{poll}}\,\overline{L}_{\mathrm{poll}}
+\lambda_{\mathrm{outcome}}\,L_{\mathrm{outcome}}
```

**학습 손실**은 예측 손실에 prior 복원 항과 당일 뉴스 복원 항을 더한다. Prior 복원은 매일 입력 GMM에서 상태 하나를 뽑아 관측 전 토큰에서 복원한 GMM으로 채점한다. 이 NLL을 선거별로 일평균하고 `prior_weight`를 곱한다. 입력 분포는 고정된 정답으로 취급한다. 조사가 없는 날도 학습하며 `prior_weight: 0`이면 복원 학습과 표본 추출을 건너뛴다. 기본값 `1.0`은 원본 LTI의 prior 손실 계수다. [공식 DT 학습 코드](https://github.com/GWhittle110/distribution-transformers/blob/8c28f969e350581838b1db176dfa0d0251544eb4/workflows/train.py#L151-L189)

당일 뉴스 복원은 여론조사 보정 전의 posterior 토큰을 성분 축으로 평균한 뒤 `news_decoder`로 그날의 뉴스 벡터를 예측한다. 정답은 같은 forward에서 DT에 넣은 뉴스 임베딩이다. 각 학습 구간에서 유효한 뉴스가 있는 날의 `1 − cosine_similarity`를 평균하고, 그 구간이 선거 전체 일수에서 차지하는 비율을 곱한다. 유효 뉴스가 없는 구간의 기여는 0이다. `filter.news_weight`의 기본값은 `0.01`이며, `0`이면 뉴스 복원 헤드와 손실 계산을 끈다.

검증·테스트 및 체크포인트 선정에는 예측 손실을 쓴다. 예를 들어 `validation poll NLL=2.0`, `validation outcome NLL=3.0`이면 `validation loss`는 $0.5 \times 2.0 + 1.0 \times 3.0 = 4.0$이다. 검증에서는 각 조사를 채점한 뒤 상태에 반영하므로 이후 점수에는 그 보정의 영향이 들어간다.

### 로그에서 찾기

| 학습·검증 로그 (에포크당 한 줄) | 무엇을 집계하나 |
| --- | --- |
| `training loss` | 선거별 예측 손실과 가중 prior·뉴스 복원 손실을 합한 뒤 선거들에 대해 평균한 값 |
| `training prior NLL` | 선거별로 일평균한 prior 복원 NLL의 평균. 가중치를 곱하기 전 값 |
| `training news loss` | 선거별 뉴스 복원 손실의 평균. `news_weight`를 곱하기 전 값 |
| `validation poll NLL` | 각 조사를 **그 조사로 보정하기 직전**에 채점한 값. 선거 안에서 평균한 뒤 검증 선거들에 대해 다시 평균한다. |
| `validation outcome NLL` | 각 검증 선거의 **선거일 최종 분포**에서 채점한 개표 NLL의 평균 |
| `validation two_party_vote_mae_pp` | 검증 선거별 양당 득표율 절대오차의 평균(%p). 각 선거의 비중은 같다. |
| `validation loss` | 검증 선거별 종합 손실의 평균. 이 값이 가장 낮은 에포크의 체크포인트를 저장한다. |

테스트는 선거별로 한 줄씩 출력한다.

| 테스트 로그 | 무엇을 집계하나 |
| --- | --- |
| `polls` / `poll_nll` | 해당 선거에서 사용한 조사 건수 / 그 조사들의 평균 NLL |
| `outcome_nll` / `objective` | 해당 선거의 개표 NLL / 체크포인트의 가중치를 적용한 종합 손실 |
| `two_party_vote_error_pp` | 해당 선거의 양당 득표율 절대오차(%p) |
| `test two_party_vote_mae_pp` | 여러 선거를 테스트할 때 마지막 줄에 출력하는 선거별 절대오차의 산술평균(%p) |

## 예제로 이해하는 지지율 상태와 공분산

민주 48%·공화 46%인 조사 한 건을 예로 든다. **모델 공분산**은 조사 전 모델이 가능하다고 본 지지율 조합들의 퍼짐이다. **조사 오차 공분산**은 같은 여론에서 표본을 다시 뽑을 때 각 당의 조사값이 얼마나, 어느 방향으로 함께 변할지를 나타낸다. 두 공분산을 더할 때는 좌표와 단위를 일치시킨다.

### 지지율 세 개를 숫자 두 개로 저장하는 이유

민주 $D$, 공화 $R$, 기타 $O$의 합은 1이다. 두 당의 몫을 정하면 $O=1-D-R$도 정해진다. 여기서 ‘기타’에 포함되는 대상은 응답 범주에 따라 달라지며, 조사에 따라 제3후보와 부동층을 모두 포함할 수 있다.

모델은 공화를 기준으로 두 로그비율을 저장한다. 지지율과 로그비율 사이의 변환은 다음과 같다.

```math
\begin{aligned}
z_1 &= \log(D/R), \qquad z_2 = \log(O/R),\\
(D,R,O) &= \operatorname{softmax}(z_1,0,z_2)
          = \frac{(e^{z_1},1,e^{z_2})}{e^{z_1}+1+e^{z_2}}.
\end{aligned}
```

예시 $(0.48,0.46,0.06)$은 $z\approx(0.043,-2.037)$이다. 첫 값은 민주가 공화보다 조금 앞서서 양수이고, 둘째 값은 기타가 공화보다 작아서 음수다. 역변환하면 다시 48%·46%·6%가 된다. 유한한 $z$를 넣으면 세 지지율은 모두 양수이고 합은 1이다. [상태 변환 구현](src/model/state.py) · [로지스틱 정규분포 원 논문](https://doi.org/10.1093/biomet/67.2.261)

### 모델의 공분산을 실제 지지율로 읽는 방법

- `state_dim: 2`는 지지율 조합 **하나**를 표현하는 로그비율 개수다. `num_components: 4`는 가능한 조합들의 분포를 **네 개의 가우시안 성분**으로 나타낸다는 뜻이다.
- 각 성분은 비중 $w_k$, 로그비율 중심 $\mu_k$, 두 로그비율이 얼마나 퍼지고 함께 움직이는지를 나타내는 $2\times2$ 공분산 $P_k$를 가진다. 코드에는 하삼각 Cholesky 인자 $L_k$를 저장하며 $P_k=L_kL_k^\top$이다.

`support_moments`는 각 성분에서 **가능한 상태들을 지지율로 변환한 뒤** 그 평균과 공분산을 계산한다. softmax가 비선형이어서 성분의 중심만 변환하면 변환 후 평균과 달라질 수 있다.

| 계산 단계 | 방법 |
| --- | --- |
| 성분별 지지율 평균과 공분산 | 중심과 $L_k$로 대표점을 배치해 점마다 softmax를 적용한다. 가우스–에르미트 구적법으로 지지율 평균 $m_k$와 공분산 $V_k$를 구한다. |
| 전체 GMM의 평균과 공분산 | 성분별 비중을 적용해 **성분 내부의 퍼짐**과 **성분 중심 사이의 퍼짐**을 모두 합친다. |

```math
\begin{aligned}
\bar p &= \sum_k w_k m_k,\\
V &= \sum_k w_k V_k
   + \sum_k w_k (m_k-\bar p)(m_k-\bar p)^\top.
\end{aligned}
```

기본 적분 차수는 축마다 24점, 성분당 576점이다. 같은 분포와 차수에서는 같은 결과를 얻는다. 분포가 넓으면 `order=48`로 높여 수렴을 확인할 수 있다. [지지율 평균·공분산 구현](src/model/state.py) · [Särkkä·Svensson, Bayesian Filtering and Smoothing](https://www.cambridge.org/core/books/bayesian-filtering-and-smoothing/F88740E8D25010CF3119A5CA379FA37A)

**예시 — 평균은 동률인데 양당 격차의 표준편차는 6%p인 경우**

| 가능한 상황 | 비중 | 민주 | 공화 | 기타 | 민주 − 공화 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 공화 우세 | 50% | 44% | 50% | 6% | −6%p |
| 민주 우세 | 50% | 50% | 44% | 6% | +6%p |
| 가중평균 | | 47% | 47% | 6% | 0%p |

각 성분 내부의 퍼짐이 거의 없다고 하자. 민주와 공화는 평균 47%에서 각각 3%p 떨어져 반대 방향으로 움직인다. 각 당의 분산은 약 9 (%p)², 두 당의 공분산은 약 −9 (%p)²다. 표의 두 상황에서 어느 한쪽이 6%p 앞선다는 사실이 격차의 분산에 반영된다.

```math
\operatorname{Var}(D-R)
=\operatorname{Var}(D)+\operatorname{Var}(R)-2\operatorname{Cov}(D,R)
```

격차의 표준편차는 약 $\sqrt{9+9-2(-9)}=6$%p다. 기타에서 양당으로 지지가 함께 이동하는 상황이라면 민주·공화 공분산은 양수가 될 수도 있다.

<details>
<summary>47%·47% 예제를 Python으로 재현하기</summary>

저장소 루트에서 실행한다. `cov`의 대각 원소는 분산, 대각 밖 원소는 공분산이다. 0~1 비율을 %로 바꿀 때는 100, 비율 제곱을 (%p)²로 바꿀 때는 10,000을 곱한다.

```python
import torch
from src.DTs import GMM
from src.model import shares_to_state, support_moments

centers = torch.tensor([[[0.44, 0.50], [0.50, 0.44]]], dtype=torch.float64)
state = GMM(
    weights=centers.new_tensor([[0.5, 0.5]]),
    loc=shares_to_state(centers),
    scale_tril=(1e-4 * torch.eye(2, dtype=centers.dtype)).expand(1, 2, 2, 2),
)
mean, cov = support_moments(state)            # 순서대로 민주, 공화, 나머지
cov_pp2 = 10_000 * cov[0]
sd_pp = cov_pp2.diagonal().clamp_min(0).sqrt()
gap_sd_pp = (cov_pp2[0, 0] + cov_pp2[1, 1] - 2 * cov_pp2[0, 1]).clamp_min(0).sqrt()

print((100 * mean[0]).tolist())              # 약 [47, 47, 6] %
print(sd_pp.tolist(), gap_sd_pp.item())      # 약 [3, 3, 0] %p, 격차 약 6 %p
```

</details>

### 조사가 들어온 날에 현재 코드가 하는 일

`correct_with_poll(prior, poll, poll_covariance)`에 넘기는 `poll`은 로그비율 $y_z$이고, `poll_covariance`는 같은 좌표의 조사 오차 공분산 $R_z$다. 예시 조사의 입력은 $(0.043,-2.037)$이다. 원 지지율 $(0.48,0.46)$도 텐서 크기가 같아 그대로 넣으면 함수가 두 숫자를 **로그비율로 해석**한다. 좌표와 오차의 변환은 호출 쪽에서 수행한다. [조사 보정 구현](src/model/poll.py) · [조사 입력 변환](src/loss.py)

관측모형은 $y_z=z+\varepsilon$이며 $\varepsilon\sim\mathcal{N}(0,R_z)$이다. 이 가정에서 성분별 보정은 두 단계로 계산된다.

1. **비중을 갱신한다.** 조사값에 높은 밀도를 부여한 성분일수록 기존 비중에 큰 우도가 곱해진다. 모든 성분의 새 비중 합이 1이 되도록 정규화한다.
2. **중심과 공분산을 갱신한다.** 칼만 이득 $K_k$가 모델과 조사의 불확실성을 반영해 중심을 조사값 쪽으로 얼마나 이동시킬지 결정한다.

```math
\begin{aligned}
S_k &= P_k+R_z, \qquad \ell_k=\mathcal{N}(y_z;\mu_k,S_k),\\
w'_k &= \frac{w_k\ell_k}{\sum_j w_j\ell_j},\\
K_k &= P_k S_k^{-1}, \qquad \mu'_k=\mu_k+K_k(y_z-\mu_k),\\
P'_k &= (I-K_k)P_k(I-K_k)^\top+K_kR_zK_k^\top .
\end{aligned}
```

한 축에서 모델 분산이 0.04, 조사 오차 분산이 0.01이면 칼만 이득은 $0.04/(0.04+0.01)=0.8$이다. 중심이 0이고 조사값이 0.10이면 새 중심은 **0.08**, 새 분산은 **0.008**이다. 중심은 로그비율 단위, 분산은 그 제곱 단위다.

뉴스와 조사가 모두 있는 날에는 DT가 갱신한 GMM을 이 함수에 전달한다. 선형·가우시안 관측모형에서 해석적으로 구한 새 비중·중심·공분산을 다음 날 GMM으로 넘긴다. 이 상태를 지지율 단위로 보려면 `support_moments`를 사용한다.

### 조사 오차를 원 지지율에서 정의하면 무엇이 달라지나?

`polls.csv`에는 조사 날짜와 민주·공화 지지율이 필요하다. 기본 자료에는 표본 수와 조사별 오차가 없어 오차를 정할 때 추가 자료나 가정이 필요하다. 예를 들어 한 후보의 95% 정규근사 오차범위가 ±3%p라면 표준오차는 약 1.53%p다. 양당 오차의 공분산을 구하려면 두 후보의 응답이 어떻게 함께 변하는지도 알아야 한다. [조사 데이터 열과 출처](DATA_SOURCES.md)

**원 지지율의 공분산**을 계산하려면 같은 표본에서 구한 $(D,R)$의 오차 공분산 $C_{DR}$에서 출발한다. 단위는 0~1 비율의 제곱이다. 기타 $O=1-D-R$를 붙이는 변환은 선형 부분이 $A$인 아핀 변환이므로 공분산을 정확히 옮길 수 있다.

```math
A=\begin{pmatrix}1&0\\0&1\\-1&-1\end{pmatrix},
\qquad C_{DRO}=A C_{DR} A^\top
```

공화 지지율이 그대로일 때 민주가 1%p 오르면 기타는 1%p 줄어든다. 이 제약 때문에 $3\times3$ 행렬 $C_{DRO}$는 각 행과 열의 합이 0이고 랭크가 최대 2다. 모델의 지지율 공분산도 이 제약을 따른다. 세 지지율로 표를 만들거나 양당 격차를 계산할 수 있다.

$C_{DR}$가 양의 정부호이면 $(D,R)$ 두 좌표만으로도 같은 정보를 담은 가우시안 우도를 계산할 수 있다. 민주·공화 오차가 함께 움직이는 정도는 $C_{DR}$의 대각 밖 원소에 담긴다.

세 비율이 모두 양수일 때 동일한 관측 우도를 좌표에 맞게 정확히 옮기면 사후 상태는 같다. 아래 두 방식은 오차를 가우시안으로 가정하는 좌표와 근사를 적용하는 단계가 다르다.

**현재 구현은 조사를 로그비율로 변환한다.** `filter.poll_moe95_pp`는 95% **최대** 표본오차(±%p)이고 기본값 3.0은 설정 가능한 가정이다. 단순무작위 다항표본을 가정해 유효 표본수와 공동 표본오차를 구한다. 조사값을 $y_z=(\log(D/R),\log(O/R))$로 바꾸고, 같은 변환의 야코비안 $J$로 로그비율 공분산을 1차 근사한다.

```math
J=\begin{pmatrix}1/D&-1/R\\-1/O&-1/O-1/R\end{pmatrix},
\quad
R_z\approx J C_{DR}J^\top
```

$O$가 충분히 크고 조사 오차가 작으면 이 근사를 적용하기 쉽다. $O$가 작을수록 같은 1%p 오차도 $\log(O/R)$에서 커지며, $O=0$에서는 로그비율이 정의되지 않는다. [Morris 기본 자료](DATA_SOURCES.md)의 **3,586건 중 9건**은 양당 지지율의 합이 정확히 100%다. 현재 코드는 이때 기타에 `boundary_other_pct`(기본 0.5%)를 배정하고 원래 민주 대 공화 비율을 보존한다.

<details>
<summary>설계 제안 — 원 지지율에서 조사 우도를 평가하는 방법</summary>

각 성분의 후보 상태 $z$를 민주·공화 지지율 $h(z)=(D(z),R(z))$로 바꾸고, 조사값 $y=(D,R)$의 우도 $\mathcal{N}(y;h(z),C_{DR})$를 계산한다.

1. 성분 안에서는 각 점에 조사 우도를 곱해 가중치를 갱신한다. 성분 간에는 각 성분의 평균 우도로 혼합 비중을 갱신한다.
2. 각 성분의 새 로그비율 평균·공분산을 구하고, 그 두 모멘트를 가진 가우시안으로 요약해 다음 DT에 넘긴다. 이 요약이 근사 단계다.

**전체 응답자 기준 조사**에는 이 설계가 적합하다. 오차를 %p로 읽을 수 있고, 반올림으로 기타가 0%로 보이는 관측에도 같은 우도를 적용할 수 있다. 앞선 예시에서 전체 평균 47%·47%와 전체 공분산만으로는 두 상황 각각의 사후 비중을 복원할 수 없으므로 각 성분에 우도를 적용한다. **양당 응답자만 100%로 환산한 조사**라면 비교 대상은 $D/(D+R)$이며, 그 조사 한 건으로 부동층의 몫까지 식별할 수는 없다.

</details>

## DT 코어 사용법

선거 모델에서 DT를 한 번 호출할 때는 설정한 수의 GMM 성분을 입력한다. DT 코어를 단독으로 호출하면 입력 GMM의 성분 수를 유지한다.

```mermaid
flowchart LR
    tokens["GMM 성분별 토큰"] -->|관측 전| head["공유 출력층"]
    tokens --> decoder["Transformer 디코더"]
    obs["관측 토큰"] --> decoder
    decoder -->|관측 후| head
    head -->|관측 전 토큰| prior["복원한 사전분포"]
    head -->|관측 후 토큰| post["근사 사후분포"]
```

- **GMM 입력**은 성분별 비중, 평균, 대각 원소가 양수인 하삼각 Cholesky 인자 `L`이다. 각 성분의 공분산은 `L @ L.mT`다. `prior_param_dim`을 양의 정수로 설정한 모델은 `[배치, prior_param_dim]` 파라미터 벡터도 prior로 받는다.
- **관측 입력**은 종류별 `[배치, 토큰 수, 특징 수]` 텐서다. 선거 모델의 특징 수는 기사 임베딩 차원과 사용할 경제지표 수의 합이다. 디코더는 성분 토큰끼리 self-attention을 수행하고, 관측 토큰에 cross-attention을 수행한다.

<details>
<summary>코어만 호출해 두 분포의 로그우도와 기울기 계산하기</summary>

```python
from pathlib import Path

import torch
import yaml
from src.DTs import DistributionTransformer, GMM
from src.model import ObservationConfig

settings = yaml.safe_load(Path("configs/model.yaml").read_text())
cfg = ObservationConfig(**settings["observation"]).dt_kwargs(settings["model"])
dt = DistributionTransformer(**cfg)
b, k, d = 2, cfg["num_components"], cfg["state_dim"]
prior = GMM(
    weights=torch.full((b, k), 1.0 / k),
    loc=torch.randn(b, k, d),
    scale_tril=torch.eye(d).expand(b, k, d, d),
)
observations = {
    name: torch.randn(b, 5, width)
    for name, width in cfg["observation_dims"].items()
}
state = prior.sample()
reconstructed_prior, posterior = dt(prior, observations)
loss = -(reconstructed_prior.log_prob(state) + posterior.log_prob(state)).mean()
loss.backward()
```

</details>

위 코드의 임의 텐서는 API 예시다. DT 코어의 합성 학습에서는 prior에서 뽑은 잠재 상태와 **그 상태에서 생성한 관측**을 짝지어, 복원한 prior와 근사 posterior에서 그 상태의 로그우도를 각각 계산한다. [합성 데이터 실행 확인](scripts/check_dts.py)은 이 방식으로 학습 한 단계를 검증한다.

## 저장소 구조

| 경로 | 역할 |
| --- | --- |
| `configs/` | 모델·학습·테스트·100일 비교 실험 설정 |
| [DATA_SOURCES.md](DATA_SOURCES.md) | 자료별 출처, 발표일 처리 기준, 선거별 입력 파일 예시 |
| `dataset/` | 사용자가 준비한 선거 데이터와 [실험용 가상기사](dataset/synthetic/news.jsonl) 저장 |
| [`src/ablation/`](src/ablation/) | 가상기사·경제지표 조건별 추론과 비교 통계·그래프 생성 |
| `src/data/` | 선거별 날짜·뉴스·경제지표·여론조사·개표 결과를 읽는 Dataset과 DataLoader |
| `src/model/` | 고정된 Qwen 기사 인코더, 일별 DT 관측 구성, GMM 여론조사 보정 |
| `src/DTs/` | GMM 표현과 DT 코어 클래스 |

## 출처와 라이선스

GMM 임베딩, 조건부 디코더, 공유 출력층과 DT 코어 학습 목적은 Whittle 외의 논문과 공식 구현을 바탕으로 한다. 배포 조건과 원저작자 표기는 MIT 라이선스에 있다. [Distribution Transformers 논문](https://arxiv.org/abs/2502.02463) · [공식 구현의 기준 커밋](https://github.com/GWhittle110/distribution-transformers/tree/8c28f969e350581838b1db176dfa0d0251544eb4) · [MIT License](LICENSE)
