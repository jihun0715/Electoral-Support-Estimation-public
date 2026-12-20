# 미국 대선 데이터 준비

> **가상기사 안내**
> [100일 비교 실험용 기사 400건](dataset/synthetic/news.jsonl)은 모두 실험을 위해 작성한 가상의 기사로, 실제 언론 보도가 아니다. 실제 정당명은 모델의 반응을 비교하기 위해 사용했으며, 기사에 묘사된 사건과 의혹은 모두 허구다.

[학습](configs/train.yaml)과 [테스트](configs/test.yaml)는 사용자가 준비한 로컬 파일을 읽는다. 자료를 받을 때는 각 제공처의 접근 조건과 이용 범위를 확인한다. 이 저장소의 [MIT 라이선스](LICENSE)는 프로젝트 코드에 적용된다. 외부 자료와 모델은 각 제공처의 조건을 따른다.

## 어디서 무엇을 받나

### 전국 여론조사와 개표 결과

[Elliott Morris의 politicaldata](https://github.com/elliottmorris/politicaldata)에서 [us_pres_polls_history.csv 고정 버전](https://github.com/elliottmorris/politicaldata/blob/044048ea5d4941da95d3f3a225337275547241f7/ext/data/us_pres_polls_history.csv)을 연다. GitHub의 **Download raw file**로 CSV를 받아 `year`별로 나눈다. [원본 라이선스](https://github.com/elliottmorris/politicaldata/blob/044048ea5d4941da95d3f3a225337275547241f7/LICENSE.md)

| 작성할 파일 | 원본에서 가져올 열 | 처리 방법 |
| --- | --- | --- |
| `polls.csv` | `date`, `democrat`, `republican` | 조사 한 건당 한 행을 쓴다. 별도 공표일이 없어 원본 날짜를 사용한다. 같은 날의 조사도 원본 순서대로 각각 보존한다. |
| `outcome.csv` | `electionday`, `d.actual.share`, `r.actual.share` | 선거별로 세 값이 동일하게 반복되는지 확인하고 한 행만 남긴다. 선거일은 월/일/연도에서 연-월-일로 바꾼다. |

두 후보의 전국 백분율을 그대로 쓴다. 두 후보의 값은 모두 양수여야 한다. 예를 들어 48%와 46%라면 `48,46`을 기록하고 나머지 6%는 기타·미정으로 남겨 둔다. 조사에서 두 후보의 합은 100%까지 허용된다. 개표 결과와 직전 대선 초기값은 로그비율 변환을 위해 두 값이 모두 양수이고 합이 100% 미만이어야 한다.

**조사 범위에 따른 재현 차이**가 있다. 위 CSV에는 3,586건이 있다. 초기 여론을 포함한 확장 자료는 별도로 확인한 373건에서 중복 32건을 제외하고 341건을 더한 총 3,927건이다. 추가 조사표는 배포하지 않는다. 결과를 비교할 때는 실제 사용한 조사 건수를 함께 기록한다.

추가 조사를 직접 구성하려면 [RealClearPolitics의 대선 조사표](https://www.realclearpolitics.com/epolls/2012/president/us/general_election_romney_vs_obama-1171_7.html), [PollingReport](https://www.pollingreport.com/wh2gen2.htm), [Gallup](https://news.gallup.com/poll/2728/latest-election-numbers.aspx) 등의 과거 전국조사를 참고한다.

- 선거일의 전년도 같은 날짜보다 일찍 조사를 마쳤고 실제 본선 후보 두 명의 대결을 물은 전국조사만 고른다. 같은 조사 차수의 여러 표본 집계는 한 건으로 정리한다.
- 조사 공개일을 우선하고, 확인되지 않으면 조사 종료일을 쓴다. 후자의 경우 실제 공개보다 빨리 반영될 수 있다.
- 같은 선거에서 두 지지율이 모두 일치하는 Morris 행이 조사 기간 안에 있거나 공개일에 있다면 기존 행만 둔다.

### 일별 경제지표

아래 자료를 `daily.csv`의 날짜별 열로 정리한다. **미국 동부시간 기준으로 그날까지 발표된 가장 최근 값**을 사용한다. 예컨대 10월 실업률을 11월 4일에 발표했다면 11월 3일까지는 직전 발표값을 쓴다. 새 발표가 없는 주말과 공휴일에도 마지막 값을 유지한다.

| 열 | 자료를 받을 곳 | 선택할 값 |
| --- | --- | --- |
| `unemployment_pct` | [FRASER 고용동향 보고서](https://fraser.stlouisfed.org/title/employment-situation-144) · [필라델피아 연은 RUC](https://www.philadelphiafed.org/surveys-and-data/real-time-data-research/ruc) | 전국 민간인 계절조정 실업률의 최초 발표치와 발표일. 원문 확인이 어려우면 RUC의 Quarterly Vintages and Monthly Observations 파일에서 당시 이용 가능했던 값을 확인한다. |
| `cpi_yoy_pct` | [미 노동통계국 CPI 데이터베이스](https://www.bls.gov/cpi/data.htm) | 미국 도시 소비자 전체 품목 비계절조정 지수 `CUUR0000SA0`의 전년 동월 대비 변화율 |
| `gasoline_cpi_yoy_pct` | [미 노동통계국 CPI 데이터베이스](https://www.bls.gov/cpi/data.htm) | 휘발유 비계절조정 지수 `CUUR0000SETB01`의 전년 동월 대비 변화율 |
| `treasury_10y_pct` | 1990년부터 [미 재무부 수익률 CSV](https://home.treasury.gov/interest-rates-data-csv-archive/) | Daily Treasury Par Yield Curve Rates의 10 Yr 열. 거래일별 연 수익률(%)을 쓴다. |
| `treasury_10y_pct` | 1989년까지 [연준 H.15 금리 자료](https://www.federalreserve.gov/datadownload/Choose.aspx?rel=H15) · [FRASER 주간 공시](https://fraser.stlouisfed.org/title/h15-selected-interest-rates-86) | 10년 만기 국채 고정만기 수익률을 고르고, 매주 공시일에 직전 주 마지막 거래일의 값을 반영한다. |
| `claims_4wk_change_pct` (선택) | [미 노동부 주간 실업수당 발표](https://oui.doleta.gov/unemploy/archive.asp) | 계절조정 신규 청구 건수의 4주 이동평균을 28일 전 기준주의 이동평균과 비교한다. 두 시점 모두 최초 발표값을 쓴다. |

- CPI는 `100 × (이번 달 지수 / 12개월 전 지수 − 1)`로 계산한다. [BLS 과거 발표일 표](https://www.bls.gov/bls/histreleasedates.pdf)와 [FRASER CPI 보고서](https://fraser.stlouisfed.org/title/consumer-price-index-6838)에서 실제 발표일을 확인한다. 현재 공개된 과거 지수에는 사후 정정이 포함될 수 있다.
- 첫날에 이미 공개된 최신 값과 전년 동월 지수까지 확보한다. 활성화된 지표에는 빈칸이나 NaN이 없어야 한다. 미래 값을 앞 날짜에 채우지 않는다.
- 실업수당 변화율도 `100 × (현재 이동평균 / 28일 전 이동평균 − 1)`로 계산한다. 기존 자료는 2002-11-14부터 계산할 수 있어 [모델 설정](configs/model.yaml)의 `observation.include_claims` 기본값은 `false`다. 켜려면 선택한 전체 기간에 이 열을 채워야 한다.

### TV 뉴스

[Harvard Dataverse의 Vanderbilt TV 뉴스 자료](https://doi.org/10.7910/DVN/BP2JXU)에서 [vandy.csv](https://doi.org/10.7910/DVN/BP2JXU/NZHNBY)를 찾는다. 접근 승인이 필요한 경우 제공처에 신청한다. [제작자의 파일 설명](https://github.com/notnews/vandy_tv_news_abstracts#final-data)과 [이용 조건](https://github.com/notnews/vandy_tv_news_abstracts#license)을 확인한다.

방송일 `date`를 기준으로 선거 기간을 나누고 `broadcast_title`을 `title`, `broadcast_abstract`를 `abstract`로 옮긴다. 같은 날짜에 여러 꼭지가 있으면 원본 순서대로 각각 한 줄에 쓴다. 방송일과 요약 게시 시점에는 차이가 있을 수 있다.

`news.jsonl`을 생략하면 뉴스 입력은 0 벡터가 된다. 요약이 비어 있는 기사도 제외된다. [기본 학습 설정](configs/train.yaml)에서는 `dday_filter.enabled`가 켜져 있어 선거 당일 기사를 모두 제외한다. 뉴스 없이 실행한 실험은 뉴스 포함 실험과 구분해서 보고한다.

## 폴더와 파일 예시

기본 `data_root`는 `dataset/us_presidential/current`다. 1980년 시나리오는 1979-10-01부터 1980-11-04까지다. 이후에는 직전 대선 다음 날부터 해당 선거일까지 매일 한 행씩 작성한다. 2016년 폴더의 범위는 2012-11-07부터 2016-11-08까지다.

```text
dataset/us_presidential/current/
├── 1980/
├── 1984/
├── …
├── 2012/
└── 2016/
    ├── daily.csv
    ├── polls.csv
    ├── outcome.csv
    └── news.jsonl
```

아래는 [데이터 로더](src/data/elections.py)가 읽는 최소 열을 보여 주는 **가상 예시**다. 날짜는 `YYYY-MM-DD`, 인코딩은 UTF-8, 백분율은 % 기호 없이 쓴다. 각 파일의 날짜는 같은 선거의 일별 표 안에 있어야 한다.

**daily.csv** · 날짜가 중복되거나 빠지면 안 된다. 마지막 행의 날짜가 선거일이다.

```csv
date,unemployment_pct,cpi_yoy_pct,gasoline_cpi_yoy_pct,treasury_10y_pct
2016-11-07,5.2,1.3,-2.5,1.9
2016-11-08,5.2,1.3,-2.5,2.0
```

**polls.csv** · 조사 한 건당 한 행이다. 조사가 없는 기간이면 헤더만 둔다.

```csv
poll_date,dem_pct,rep_pct
2016-11-07,47.0,46.0
2016-11-07,48.0,45.5
```

**outcome.csv** · 선거별로 결과 한 행만 둔다.

```csv
election_day,dem_pct,rep_pct
2016-11-08,48.5,47.5
```

**news.jsonl** · 각 줄을 독립적인 JSON 객체로 저장한다.

```jsonl
{"date":"2016-11-07","title":"Example report","abstract":"A fictional report about a campaign stop."}
```

## 실행 전 확인

- 기본 설정은 1984~2012년 대선 8회를 학습하고 1980년으로 검증한 뒤 2016년으로 테스트한다. 각 시나리오의 초기값에는 4년 전 폴더의 `outcome.csv`가 필요하다. 없으면 [train.yaml](configs/train.yaml)의 `previous_outcomes_pct`에 직전 대선 연도와 민주·공화 득표율을 적는다. 1976년은 기본 설정에 있다. 테스트에서는 체크포인트에 저장된 설정을 읽는다.
- 테스트와 [100일 비교 실험](configs/ablation.yaml)에는 학습한 체크포인트가 필요하다. 비교 실험에는 테스트 대상 선거의 최소 101일치 자료와 경제지표 분위수를 구할 학습 연도별 `daily.csv`도 필요하다. 저장소에 포함된 [가상기사](dataset/synthetic/news.jsonl)는 이 실험에서만 사용한다.
- 실제 자료는 로컬 `dataset/`에 보관한다. [실행 방법](README.md#실행-방법)에서 데이터 없이 동작을 확인하는 명령과 학습·평가 명령을 볼 수 있다.
