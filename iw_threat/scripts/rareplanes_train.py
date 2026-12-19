"""RarePlanes 0.5m 데이터로 YOLO 항공기 탐지기 학습 (MS-C931, GPU).

  python rareplanes_train.py ~/datasets/rp_yolo_05m/data.yaml                          # yolo11s, 80 epoch
  python rareplanes_train.py ~/datasets/rp_yolo_05m/data.yaml --model yolo11n.pt --epochs 3 --name smoke   # 시험

결과: ~/models/rareplanes/<name>/weights/best.pt
텔레픽스 영상 적용:
  python telepix_detect.py detect ~/imagery_telepix --model yolo --weights ~/models/rareplanes/<name>/weights/best.pt \
      --tile 640 --ids 20261011_015425_88_300e --run yolo_test1"""
from __future__ import annotations

import argparse
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=Path)
    ap.add_argument("--model", default="yolo11s.pt", help="COCO 사전학습 가중치 (yolo11n/s/m.pt, yolo26n.pt 등)")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--project", type=Path, default=Path("~/models/rareplanes"))
    ap.add_argument("--name", default="rp_y11s")
    ap.add_argument("--patience", type=int, default=20)
    a = ap.parse_args()

    from ultralytics import YOLO
    m = YOLO(a.model)
    m.train(
        data=str(a.data.expanduser()), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device,
        workers=a.workers, project=str(a.project.expanduser()), name=a.name, patience=a.patience, seed=0,
        # 위에서 내려다본 영상: 상하·좌우 뒤집기와 회전에 불변
        fliplr=0.5, flipud=0.5, degrees=10, scale=0.3, mosaic=1.0, close_mosaic=10,
        hsv_h=0.015, hsv_s=0.5, hsv_v=0.4, plots=True,
    )
    best = Path(m.trainer.best)
    print("\n최종 가중치:", best)
    r = YOLO(best).val(data=str(a.data.expanduser()), imgsz=a.imgsz, device=a.device, plots=False)
    print(f"RarePlanes val  mAP50 {r.box.map50:.3f} · mAP50-95 {r.box.map:.3f} · 정밀도 {r.box.mp:.3f} · 재현율 {r.box.mr:.3f}")


if __name__ == "__main__":
    main()
