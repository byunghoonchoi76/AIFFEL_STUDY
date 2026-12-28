#!/usr/bin/env bash
# v8 재학습: 오탐(건물·활주로 옆 장비 등) 줄이기
#   1) 탐지 모델 ft_v8  — v7 설정 + 오답 예시 확대 (v6·v7 전체 탐지 중 정답 점 없는 점수 0.35 이상 탐지)
#   2) 기종 분류 typecls_v2 — 전투기·An-2 + '배경(항공기 아님)' 클래스. 배경 확률 0.5 이상이면 탐지에서 뺌
#   3) 검증 영상(학습에 안 쓴 3장)에서 v7+typecls_v1 과 v8+typecls_v2 를 같은 기준으로 비교
#   4) 전체 영상 탐지 → 화면 자료(_ui) 갱신
#
# MS-C931:  conda activate rp && cd ~/AIFFEL_STUDY/iw_threat/scripts
#           tmux new -s v8 'bash run_v8.sh 2>&1 | tee ~/imagery_telepix/_system/v8_run.txt'
# 끝나면 ~/imagery_telepix/_system/v8_compare.txt 내용을 붙여 주세요 (수치만 있음).
# 영상·칩·가중치는 MS-C931 밖으로 반출 금지.
set -euo pipefail
R=~/imagery_telepix
D=$R/_detect
CMP=$R/_system/v8_compare.txt
mkdir -p $R/_system

echo "=== 1) 탐지 모델 ft_v8 ==="
python telepix_finetune.py build $R $D/yolo_v1_gwail $D/ft_v2_taetan ~/datasets/tpx_ft_v8 \
  --val-dates gwail:2026-10-11 gwail:2023-04-08 taetan:2023-09-07 \
  --gt-typed --auto-neg $D/ft_v6_all $D/ft_v7_all --auto-neg-thr 0.35 --overwrite
python telepix_finetune.py train ~/datasets/tpx_ft_v8/data.yaml --root $R --name ft_v8

echo "=== 2) 기종 분류 typecls_v2 (배경 클래스 추가) ==="
python telepix_typecls.py build $R ~/datasets/tpx_typecls_v2 --bg-run $D/ft_v7_all --overwrite
python telepix_typecls.py train ~/datasets/tpx_typecls_v2 --name typecls_v2

echo "=== 3) 검증 영상 비교 (v7+v1 vs v8+v2) ==="
VAL=$(cat ~/datasets/tpx_ft_v8/val_ids.txt | tr '\n' ' ')
python telepix_detect.py detect $R --model yolo --weights ~/models/telepix/ft_v7/weights/best.pt \
  --ids $VAL --all-images --run v7_val
python telepix_typecls.py apply $R $D/v7_val --weights ~/models/telepix_cls/typecls_v1_full/weights/best.pt \
  --build-json ~/datasets/tpx_typecls/build.json --out-run v7_val_typed --thr 0.3
python telepix_detect.py detect $R --model yolo --weights ~/models/telepix/ft_v8/weights/best.pt \
  --ids $VAL --all-images --run v8_val
python telepix_typecls.py apply $R $D/v8_val --weights ~/models/telepix_cls/typecls_v2_full/weights/best.pt \
  --build-json ~/datasets/tpx_typecls_v2/build.json --out-run v8_val_typed --thr 0.3
{
  echo "##### v7 + typecls_v1 (검증 영상)"; python telepix_detect.py eval $R $D/v7_val_typed --type-thr 0.45
  echo; echo "##### v8 + typecls_v2 (검증 영상, 배경 판정 제외 후)"; python telepix_detect.py eval $R $D/v8_val_typed --type-thr 0.45
  echo; echo "##### 배경으로 뺀 탐지 수"; [ -f $D/v8_val_typed/rejected_bg.csv ] && tail -n +2 $D/v8_val_typed/rejected_bg.csv | cut -d, -f2 | sort | uniq -c || echo "  없음"
  echo; echo "##### typecls_v2 교차검증"; cat ~/datasets/tpx_typecls_v2/typecls_v2_cv.txt
} 2>&1 | tee $CMP

echo "=== 4) 전체 영상 탐지 → 화면 자료 갱신 ==="
python telepix_detect.py detect $R --model yolo --weights ~/models/telepix/ft_v8/weights/best.pt \
  --sites gwail taetan --all-images --run ft_v8_all
python telepix_typecls.py apply $R $D/ft_v8_all --weights ~/models/telepix_cls/typecls_v2_full/weights/best.pt \
  --build-json ~/datasets/tpx_typecls_v2/build.json --out-run ft_v8_all_typed --thr 0.3
python telepix_uiprep.py $R --run $D/ft_v8_all_typed --site-thr gwail=0.45 taetan=0.45
echo "완료. 비교 결과: $CMP"
