# AGENTS.md — stock-predictor 작업 규칙 요약

전체 명세는 [docs/SPEC.md](docs/SPEC.md)에 있습니다. 이 문서는 그중 "작업 방식"과 "기술 환경"의 요약입니다.

## 작업 방식
1. 명세(`docs/SPEC.md`)가 기준입니다. 명세를 바꾸지 않고 구현을 명세에 맞춥니다.
2. "단계별 구현 계획"(0~6단계)의 순서를 따르고, 지시받은 단계만 구현합니다.
   단계가 끝나면 멈추고 다음을 보고한 뒤 지시를 기다립니다.
   - 실행한 명령과 그 결과, 생성한 파일 목록, 가정한 사항, 해결하지 못한 문제
3. 실제로 실행해서 확인한 결과만 보고합니다. 실행하지 않은 것을 성공했다고 쓰지 않습니다.
4. 데이터 다운로드가 실패하면 가짜 데이터로 대체하지 않고 오류를 그대로 보고합니다.
   합성 데이터는 `tests/` 안에서만 사용합니다.
5. 라이브러리 사용법이 불확실하면 추측하지 않고, 설치된 버전의 문서나 실제 출력을 확인합니다.
   특히 yfinance의 열 구조(다중 인덱스 여부)는 실제 출력으로 확인한 뒤에 코드를 작성합니다.
6. 명세에 없는 결정은 가장 단순한 방법을 선택하고 보고서의 "가정한 사항"에 기록합니다.
7. **미래 정보 누수 방지가 가장 중요한 품질 기준입니다.**
   날짜 t의 변수와 신호는 t일 종가까지의 정보만 사용합니다.

## 기술 환경
- Python 3.11 이상, 가상환경은 `.venv`
- 사용 라이브러리: pandas, numpy, pyarrow, yfinance, lightgbm, scikit-learn, plotly, jinja2,
  pyyaml, joblib, pytest
- `requirements.txt`에는 실제로 설치해서 동작을 확인한 버전을 고정합니다.
- 모든 설정값은 `config/config.yaml`에서 읽습니다. 코드에 직접 적지 않습니다.
- 난수 시드를 고정합니다(기본 42). `logging` 모듈을 사용하고 타입 힌트를 작성합니다.
- 식별자는 영어, 주석과 독스트링은 한국어로 작성합니다.
  웹 페이지·알림·보고서처럼 사용자에게 보이는 문구는 한국어로 작성합니다.
- 비밀 정보(API 토큰 등)는 환경 변수로만 읽고 저장소에 커밋하지 않습니다.
  `.gitignore`에 `.venv/`, `.env`, `__pycache__/`를 포함합니다.

## 자주 쓰는 명령 (Windows PowerShell 기준)
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe -m src.fetch_data      # 원본 일봉 다운로드 → data/raw/
    .\.venv\Scripts\python.exe -m src.features        # 변수 계산 → data/processed/features.parquet
    .\.venv\Scripts\python.exe -m src.labels          # 라벨 계산 → data/processed/labels.parquet
    .\.venv\Scripts\python.exe -m src.train           # 워크 포워드 검증 + 모델 저장 → reports/, models/
                                                      # (--use-holdout은 명시적으로 지시받았을 때만 사용)
    .\.venv\Scripts\python.exe -m src.backtest        # 표본 외 확률로 백테스트 → reports/backtest_{날짜}.md, .html
    .\.venv\Scripts\python.exe -m src.run_daily       # 일일 실행: 데이터 갱신 → 예측 → 가상 매매 → site/ 생성
                                                      # (--skip-fetch: 저장된 CSV 사용, --skip-site: 페이지 생략, --skip-notify: 알림 생략)
    .\.venv\Scripts\python.exe -m src.build_site      # 저장된 결과로 site/만 다시 생성
    .\.venv\Scripts\python.exe -m pytest

실험(config.yaml의 `experiments`)은 모든 명령에 `--experiment 이름`을 붙여 실행합니다.
결과 파일에 `_이름`이 붙고, 기본 결과와 `models/`는 바뀌지 않습니다.
종목이 늘어나는 실험은 fetch_data → features → labels → train → backtest 순서로 같은 옵션을 붙입니다.
