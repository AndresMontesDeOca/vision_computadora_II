#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Paso 6 — Inferencia visual y Demo en Video con el modelo ganador (YOLOv11s + Escala/FOV).

Modos de uso:
  1) Sin argumentos (genera mosaico cualitativo 2x3 + predicciones sobre muestras de Test):
     python scripts/06_demo_inference.py

  2) Sobre un video .mp4 para la defensa en vivo (con cajas CT azul / T rojo y HUD de FPS):
     python scripts/06_demo_inference.py --source partida_cs2.mp4 --max-seconds 120

  3) Sobre una imagen o carpeta propia:
     python scripts/06_demo_inference.py --source mis_capturas/
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.dataset import download_dataset_if_needed, IMAGE_EXTS
from src.utils import OUTPUTS_DIR, WINNER_WEIGHTS_DEFAULT, get_device, load_config

# Colores BGR coherentes con el paper: CT = Azul (#1f5a99), T = Rojo (#c0392b)
CLASS_COLORS_BGR = {
    0: (153, 90, 31),
    1: (43, 57, 192),
}
CLASS_LABELS = {0: "CT", 1: "T"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def draw_detections(frame_bgr: np.ndarray, result, fps_val: float | None = None) -> np.ndarray:
    """Dibuja cajas CT/T y opcionalmente el indicador de FPS en esquina superior izquierda."""
    canvas = frame_bgr.copy()
    boxes = result.boxes
    n_ct, n_t = 0, 0

    if boxes is not None and len(boxes) > 0:
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)

        for (x1, y1, x2, y2), conf, cls_id in zip(xyxy, confs, clss):
            x1i, y1i, x2i, y2i = int(x1), int(y1), int(x2), int(y2)
            col = CLASS_COLORS_BGR.get(cls_id, (0, 200, 0))
            name = CLASS_LABELS.get(cls_id, str(cls_id))
            if cls_id == 0:
                n_ct += 1
            elif cls_id == 1:
                n_t += 1

            cv2.rectangle(canvas, (x1i, y1i), (x2i, y2i), col, 2)
            tag = f"{name} {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            y_top = max(y1i - th - 8, 0)
            cv2.rectangle(canvas, (x1i, y_top), (x1i + tw + 8, y_top + th + 6), col, -1)
            cv2.putText(canvas, tag, (x1i + 4, y_top + th + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)

    if fps_val is not None:
        hud = f"YOLOv11s+Escala/FOV | {fps_val:5.1f} FPS | CT:{n_ct}  T:{n_t}"
        cv2.rectangle(canvas, (12, 12), (465, 48), (15, 23, 42), -1)
        cv2.putText(canvas, hud, (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)

    return canvas


def run_on_video(model: YOLO, video_path: Path, out_dir: Path, conf: float, iou: float, imgsz: int, device, max_seconds: float | None) -> Path:
    """Procesa un video cuadro a cuadro y guarda el `.mp4` anotado."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir el video: {video_path}")

    fps_in = cap.get(cv2.CAP_PROP_FPS) or 60.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    max_frames = int(fps_in * max_seconds) if max_seconds else total_frames

    out_dir.mkdir(parents=True, exist_ok=True)
    out_video = out_dir / f"{video_path.stem}_yolo11s_demo.mp4"
    writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h))

    # Calentamiento breve
    dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
    for _ in range(5):
        _ = model.predict(dummy, imgsz=imgsz, conf=conf, iou=iou, device=device, verbose=False)

    idx = 0
    fps_ema = None
    print(f"[VIDEO] Procesando '{video_path.name}' ({w}x{h} @ {fps_in:.1f} FPS)...")
    while True:
        ok, frame = cap.read()
        if not ok or (max_frames > 0 and idx >= max_frames):
            break
        t0 = time.perf_counter()
        res = model.predict(frame, imgsz=imgsz, conf=conf, iou=iou, device=device, verbose=False)[0]
        dt = max(time.perf_counter() - t0, 1e-6)
        inst_fps = 1.0 / dt
        fps_ema = inst_fps if fps_ema is None else (0.90 * fps_ema + 0.10 * inst_fps)

        vis = draw_detections(frame, res, fps_val=fps_ema)
        writer.write(vis)
        idx += 1
        if idx % 100 == 0:
            print(f"  -> {idx} cuadros procesados ({fps_ema:.1f} FPS medios)")

    cap.release()
    writer.release()
    print(f"[OK] Video de demostración guardado en: {out_video} ({idx} cuadros)")
    return out_video


def run_on_images(model: YOLO, img_paths: list[Path], out_dir: Path, conf: float, iou: float, imgsz: int, device, save_grid: bool = True) -> None:
    """Ejecuta inferencia sobre una lista de imágenes y opcionalmente exporta grilla 2x3 (Figura 8)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rendered_rgb = []

    for p in img_paths:
        frame = cv2.imread(str(p))
        if frame is None:
            continue
        res = model.predict(frame, imgsz=imgsz, conf=conf, iou=iou, device=device, verbose=False)[0]
        vis = draw_detections(frame, res, fps_val=None)
        cv2.imwrite(str(out_dir / f"pred_{p.name}"), vis)
        rendered_rgb.append(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))

    if save_grid and len(rendered_rgb) >= 6:
        fig, axes = plt.subplots(2, 3, figsize=(7.16, 4.75), dpi=300)
        panel_tags = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"]
        for idx, ax in enumerate(axes.flat):
            ax.imshow(rendered_rgb[idx])
            ax.set_title(panel_tags[idx], fontsize=8.5, pad=3)
            ax.set_xticks([])
            ax.set_yticks([])
        plt.tight_layout(pad=0.5)
        grid_png = out_dir / "fig9_inferencia_cualitativa_test.png"
        fig.savefig(grid_png, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(f"[OK] Mosaico cualitativo 2x3 guardado en: {grid_png}")

    print(f"[OK] {len(rendered_rgb)} imágenes anotadas guardadas en: {out_dir}")


def main() -> None:
    cfg = load_config()["project"]
    parser = argparse.ArgumentParser(description="Inferencia visual en imágenes o video (.mp4) con el modelo ganador.")
    parser.add_argument("--source", type=str, default=None, help="Imagen, carpeta o video .mp4. Si se omite, usa 6 muestras de Test.")
    parser.add_argument("--weights", type=str, default=str(WINNER_WEIGHTS_DEFAULT), help="Ruta al peso .pt.")
    parser.add_argument("--conf", type=float, default=cfg["conf_operativo"], help="Umbral de confianza (default: 0.49).")
    parser.add_argument("--iou", type=float, default=cfg["iou_nms"], help="Umbral IoU de NMS (default: 0.70).")
    parser.add_argument("--max-seconds", type=float, default=120.0, help="Duración máxima en segundos para videos (default: 120s).")
    parser.add_argument("--device", type=str, default="auto", help="Dispositivo ('auto', '0', 'cpu').")
    parser.add_argument("--out-dir", type=str, default=str(OUTPUTS_DIR / "demo"), help="Carpeta de salida.")
    args = parser.parse_args()

    weights_path = Path(args.weights).resolve()
    if not weights_path.is_file():
        raise FileNotFoundError(f"No se encontró el archivo de pesos: {weights_path}")

    device = get_device(args.device)
    model = YOLO(str(weights_path))
    out_dir = Path(args.out_dir).resolve()

    if args.source is None:
        ds_dir, _ = download_dataset_if_needed()
        test_imgs = sorted(p for p in (ds_dir / "test" / "images").iterdir() if p.suffix.lower() in IMAGE_EXTS)
        step = max(len(test_imgs) // 6, 1)
        sample_imgs = [test_imgs[i * step] for i in range(min(6, len(test_imgs)))]
        run_on_images(model, sample_imgs, out_dir, args.conf, args.iou, cfg["imgsz"], device, save_grid=True)
        return

    src_path = Path(args.source).resolve()
    if src_path.is_file() and src_path.suffix.lower() in VIDEO_EXTS:
        run_on_video(model, src_path, out_dir, args.conf, args.iou, cfg["imgsz"], device, args.max_seconds)
    elif src_path.is_file() and src_path.suffix.lower() in IMAGE_EXTS:
        run_on_images(model, [src_path], out_dir, args.conf, args.iou, cfg["imgsz"], device, save_grid=False)
    elif src_path.is_dir():
        imgs = sorted(p for p in src_path.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        run_on_images(model, imgs, out_dir, args.conf, args.iou, cfg["imgsz"], device, save_grid=(len(imgs) >= 6))
    else:
        raise ValueError(f"Formato o ruta no soportada en --source: {src_path}")


if __name__ == "__main__":
    main()
