# 배포 안내

이 문서는 사용자가 직접 해야 하는 작업을 순서대로 안내합니다.
끝까지 마치면 평일마다 자동으로 예측이 갱신되고, 본인만 볼 수 있는 웹 페이지에 결과가 올라갑니다.

- 자동 실행: GitHub Actions (`.github/workflows/daily.yml`, `retrain.yml`)
- 웹 페이지: Cloudflare Pages (`site/` 폴더를 올립니다)
- 접근 제한: Cloudflare Access (본인 이메일만 허용)
- 알림(선택): 텔레그램

비밀 값(토큰 등)은 GitHub Secrets에만 넣습니다. 파일에 적거나 커밋하지 마세요.

Cloudflare와 GitHub의 메뉴 이름은 화면 개편으로 조금 다를 수 있습니다. 배포 명령과 토큰 권한은
Cloudflare 공식 문서(Use Direct Upload with continuous integration, 2026-12-18 확인)를 따랐습니다.

## 1. GitHub 비공개 저장소 만들기

1. GitHub에서 **New repository**를 누르고 이름을 정한 뒤 **Private**을 선택합니다.
   README나 .gitignore는 추가하지 않습니다(이미 있습니다).
2. 이 PC에는 Git이 `C:\Program Files\Git`에 설치되어 있지만 PATH에 없습니다.
   **Git Bash**를 열거나, PowerShell에서 아래처럼 전체 경로로 실행합니다.
3. `D:` 드라이브는 소유자 정보를 기록하지 않아서 Git이 처음에 작업을 거부합니다.
   아래 첫 줄로 이 폴더를 안전한 폴더로 등록합니다(본인 PC의 Git 전역 설정이 바뀝니다).

        $git = "C:\Program Files\Git\cmd\git.exe"
        & $git config --global --add safe.directory D:/TEST
        cd D:\TEST
        & $git config user.name "이름"
        & $git config user.email "GitHub에 등록한 이메일"
        & $git status

4. `git status`에 `.env`나 `.venv`가 보이지 않는지 확인한 뒤 올립니다.

        & $git add .
        & $git commit -m "stock-predictor 초기 커밋"
        & $git branch -M main
        & $git remote add origin https://github.com/<계정>/<저장소>.git
        & $git push -u origin main

저장소에 올라가는 것: 코드, 설정, `data/raw/`, `data/predictions.csv` 등 기록, `models/`, `reports/`.
올라가지 않는 것(`.gitignore`): `.venv/`, `.env`, `site/`의 생성물, `data/processed/`.

## 2. Cloudflare Pages 프로젝트 만들기

1. Cloudflare 대시보드 → **Workers & Pages** → **Create** → **Pages** → **Upload assets**(직접 업로드)를 선택합니다.
   Git 연결 방식이 아니라 직접 업로드 방식이어야 합니다.
2. 프로젝트 이름을 정합니다(예: `stock-signal`). 이 이름을 4번에서 씁니다.
3. 처음 만들 때 파일을 하나 올려야 하면 `site/index.html`을 올리면 됩니다. 이후에는 자동으로 덮어씁니다.

## 3. Cloudflare API 토큰과 계정 ID

1. 대시보드 → **Manage Account** → **Account API Tokens** → **Create Token** → **Custom Token**.
2. **Permissions**에서 *Account* / *Cloudflare Pages* / *Edit*을 선택하고 토큰을 만듭니다.
   만들어진 토큰은 한 번만 보이므로 바로 복사합니다.
3. 계정 ID는 대시보드의 **Workers & Pages** 화면 오른쪽(Account ID)에서 복사합니다.

## 4. GitHub Secrets와 Variables 등록

저장소 → **Settings** → **Secrets and variables** → **Actions**.

**Secrets** 탭 (New repository secret)

| 이름 | 값 | 필수 |
|---|---|---|
| `CLOUDFLARE_API_TOKEN` | 3번에서 만든 토큰 | 예 |
| `CLOUDFLARE_ACCOUNT_ID` | 3번의 계정 ID | 예 |
| `TELEGRAM_BOT_TOKEN` | 6번의 봇 토큰 | 알림을 쓸 때만 |
| `TELEGRAM_CHAT_ID` | 6번의 채팅 ID | 알림을 쓸 때만 |

**Variables** 탭 (New repository variable)

| 이름 | 값 |
|---|---|
| `CLOUDFLARE_PROJECT_NAME` | 2번에서 정한 Pages 프로젝트 이름 |

그리고 **Settings** → **Actions** → **General** → **Workflow permissions**에서
**Read and write permissions**를 선택합니다(자동 실행이 `data/`와 `models/`를 커밋하기 위해 필요합니다).

## 5. Cloudflare Access로 본인만 보게 하기

이 설정을 하기 전에는 주소를 아는 사람이 누구나 페이지를 볼 수 있습니다. 첫 배포 전에 해 두는 것을 권합니다.

1. 대시보드 → **Zero Trust** → **Access** → **Applications** → **Add an application** → **Self-hosted**.
2. 애플리케이션 도메인에 Pages 주소(`<프로젝트 이름>.pages.dev`)를 넣습니다.
   미리보기 주소까지 막으려면 `*.<프로젝트 이름>.pages.dev`도 추가합니다.
3. 정책(Policy)을 만듭니다: Action은 **Allow**, Include 규칙은 **Emails**, 값은 본인 이메일 하나.
4. 저장한 뒤 시크릿 창에서 Pages 주소를 열어, 이메일 인증 화면이 나오는지 확인합니다.

## 6. 텔레그램 봇 만들기 (선택)

1. 텔레그램에서 **@BotFather**와 대화를 열고 `/newbot`을 보낸 뒤 안내에 따라 이름을 정합니다.
   받은 토큰이 `TELEGRAM_BOT_TOKEN`입니다.
2. 방금 만든 봇과의 대화를 열고 아무 메시지나 하나 보냅니다.
3. 브라우저에서 `https://api.telegram.org/bot<토큰>/getUpdates`를 열면 나오는 `"chat":{"id":숫자}`의 숫자가
   `TELEGRAM_CHAT_ID`입니다.
4. 두 값을 4번의 Secrets에 등록합니다. 등록하지 않으면 알림 단계는 조용히 건너뜁니다.

알림은 직전 실행과 비교해 **판단이 바뀌었거나 새로운 경고가 생겼을 때만** 옵니다.

## 7. 첫 실행과 확인

1. 저장소 → **Actions** → **daily** → **Run workflow**로 수동 실행합니다.
2. 끝나면 확인합니다.
   - 실행이 초록색으로 끝났는지(어느 단계든 오류가 나면 빨간색으로 끝납니다)
   - 저장소에 "일일 실행: 날짜" 커밋이 생겼는지
   - Pages 주소에서 페이지가 열리고, Access 인증을 거치는지
3. 이후에는 자동으로 돕니다.
   - `daily`: 평일 22:30 UTC(한국 시간 다음 날 07:30). 미국 정규장 마감 뒤입니다.
   - `retrain`: 토요일 06:00 UTC. 데이터를 다시 받아 재학습하고 새 모델을 `models/날짜/`에 커밋합니다.

## 8. 계속 관리할 것

- `config/events.yaml`: FOMC·CPI 일정을 해마다 추가합니다(지금은 2027년분까지 들어 있습니다).
- `models/`: 재학습할 때마다 폴더가 하나씩 늘어납니다(약 2MB). 오래된 폴더는 지워도 됩니다.
  일일 실행은 가장 최근 날짜의 폴더를 씁니다.
- Actions 화면을 가끔 열어 실행이 실패하지 않았는지 확인하세요.
- PC에서 직접 돌릴 때: `.\.venv\Scripts\python.exe -m src.run_daily`
  (자동 실행과 같은 날 겹쳐도 기록은 중복되지 않지만, 커밋이 충돌할 수 있으니 PC에서는 먼저 `git pull`을 하세요.)
