#!/usr/bin/env bash
# 읽기 전용 공유 화면을 띄우고 Cloudflare 임시 링크를 만든다 (외부 시연용).
# - 합성 시나리오 결과(demo/*/result.json)만 표시, 업로드·API 호출·피드백 저장 없음
# - 화면은 127.0.0.1에만 열리고, 외부 접속은 cloudflared 터널로만 가능
# - Ctrl+C 한 번으로 화면과 터널을 함께 종료
# 사용: bash scripts/share_demo.sh            (기본 포트 8502 — 8501은 docker compose ui가 사용)
#       PORT=8600 bash scripts/share_demo.sh
#       NO_TUNNEL=1 bash scripts/share_demo.sh  (터널 없이 이 장비에서만 확인)
#       SHARE_PASSWORD='비밀번호' bash scripts/share_demo.sh  (접속 시 비밀번호 요구 — 외부 공유 시 권장)
#       NGROK=1 SHARE_PASSWORD='비밀번호' bash scripts/share_demo.sh  (ngrok, 무료 계정 배정 주소로 공유)
#       NGROK_DOMAIN=xxxx.ngrok-free.app SHARE_PASSWORD='비밀번호' bash scripts/share_demo.sh  (ngrok 도메인 지정)
set -euo pipefail
cd "$(dirname "$0")/.."
PORT="${PORT:-8502}"

if ss -ltn 2>/dev/null | grep -q ":${PORT} "; then
  echo "포트 ${PORT}을 이미 다른 프로그램이 쓰고 있습니다. PORT=다른번호 bash scripts/share_demo.sh 로 실행하세요." >&2
  exit 1
fi

[ -z "${SHARE_PASSWORD:-}" ] && echo "주의: SHARE_PASSWORD가 없어 링크만 알면 누구나 볼 수 있습니다."
SHARE_MODE=1 SHARE_IMAGERY= SHARE_PASSWORD="${SHARE_PASSWORD:-}" DEMO_DIR="${DEMO_DIR:-demo}" streamlit run ui/streamlit_app.py \
  --server.port "$PORT" --server.address 127.0.0.1 --server.headless true \
  --client.toolbarMode viewer --theme.base light --server.fileWatcherType none --browser.gatherUsageStats false &
ST_PID=$!
trap 'kill "$ST_PID" 2>/dev/null || true' EXIT INT TERM

for _ in $(seq 1 30); do
  ss -ltn 2>/dev/null | grep -q ":${PORT} " && break
  sleep 1
done
echo "화면: http://localhost:${PORT} (읽기 전용 공유 모드)"

if [ -n "${NO_TUNNEL:-}" ]; then
  wait "$ST_PID"
elif [ -n "${NGROK_DOMAIN:-}" ] || [ -n "${NGROK:-}" ]; then   # ngrok (무료 계정은 계정에 배정된 dev 도메인이 자동 사용됨)
  command -v ngrok >/dev/null || { echo "ngrok이 없습니다. 설치·토큰 등록 후 다시 실행하세요." >&2; exit 1; }
  echo "ngrok 화면의 'Forwarding' 줄에 나오는 https://… 주소가 공유 링크입니다 (비밀번호 화면이 먼저 나옴 · 시연 후 Ctrl+C로 종료)"
  if [ -n "${NGROK_DOMAIN:-}" ]; then ngrok http --url="${NGROK_DOMAIN}" "${PORT}"; else ngrok http "${PORT}"; fi
else
  command -v cloudflared >/dev/null || { echo "cloudflared가 없습니다. 설치 후 다시 실행하세요." >&2; exit 1; }
  echo "아래에 나오는 https://...trycloudflare.com 주소가 공유 링크입니다. 링크를 아는 사람은 누구나 열 수 있으니 시연 후 Ctrl+C로 종료하세요."
  cloudflared tunnel --no-autoupdate --url "http://localhost:${PORT}"
fi
