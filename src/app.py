"""CrackSeg Inspector — Gradio Vision App for Wall/Road Crack Measurement & Triage.

Run from repo root:
    python src/app.py
"""
from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from ultralytics import YOLO

try:
    from src.analyzer import AlertHysteresis, analyze_result, load_locked_conf
except ImportError:
    from analyzer import AlertHysteresis, analyze_result, load_locked_conf

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS = ROOT / "models" / "final.pt"
DEFAULT_CONF_FILE = ROOT / "models" / "conf.txt"
SAMPLE_DIR = ROOT / "sample_inputs"

_MODEL_CACHE: dict[str, YOLO] = {}


def get_model(weights_path: Path) -> YOLO:
    key = str(weights_path.resolve())
    if key not in _MODEL_CACHE:
        if not weights_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy weights tại '{weights_path}'. "
                "Hãy giải nén output từ Kaggle vào gốc repo để có models/final.pt."
            )
        _MODEL_CACHE[key] = YOLO(key)
    return _MODEL_CACHE[key]


def pil_to_bgr(img_pil: Image.Image) -> np.ndarray:
    img_pil = ImageOps.exif_transpose(img_pil).convert("RGB")
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)


def inspect_single_image(
    img_pil: Image.Image | None,
    conf: float,
    px_per_cm: float,
    weights_path: Path = DEFAULT_WEIGHTS,
):
    if img_pil is None:
        return None, "Vui lòng tải lên một ảnh bề mặt tường hoặc mặt đường để kiểm tra.", pd.DataFrame()

    model = get_model(weights_path)
    img_bgr = pil_to_bgr(img_pil)
    res = model.predict(img_bgr, conf=float(conf), imgsz=640, verbose=False)[0]
    annotated_bgr, report = analyze_result(img_bgr, res, px_per_cm=float(px_per_cm))
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

    badge_emoji = {"SAFE": "✅", "LOW": "🟡", "MEDIUM": "🟠", "HIGH": "🔴"}[report.severity_code]
    summary_md = (
        f"### {badge_emoji} Kết luận: **{report.severity_label}**\n\n"
        f"- **Khuyến nghị:** {report.recommendation}\n"
        f"- **Số vết nứt phát hiện:** `{report.crack_count}` (conf cao nhất: `{report.max_conf:.2f}`, trung bình: `{report.mean_conf:.2f}`)\n"
        f"- **Tỷ lệ diện tích vết nứt:** `{report.area_ratio_pct:.3f}%` (`{report.crack_area_px:,}` / `{report.total_area_px:,}` px)\n"
        f"- **Bề rộng lớn nhất / trung bình:** `{report.max_width_px:.1f} px` / `{report.mean_width_px:.1f} px`"
        + (f" (`{report.max_width_mm:.2f} mm`)" if report.max_width_mm is not None else "")
        + f"\n- **Chiều dài ước lượng:** `{report.est_length_px:.1f} px`"
        + (f" (`{report.est_length_cm:.2f} cm`)" if report.est_length_cm is not None else "")
    )

    metrics_df = pd.DataFrame(
        [
            {"Chỉ số": "Mức độ hư hại", "Giá trị": f"{report.severity_code} — {report.severity_label}"},
            {"Chỉ số": "Số vết nứt", "Giá trị": str(report.crack_count)},
            {"Chỉ số": "% diện tích nứt", "Giá trị": f"{report.area_ratio_pct:.3f}%"},
            {"Chỉ số": "Bề rộng lớn nhất", "Giá trị": f"{report.max_width_px:.1f} px" + (f" ({report.max_width_mm:.2f} mm)" if report.max_width_mm is not None else "")},
            {"Chỉ số": "Bề rộng trung bình", "Giá trị": f"{report.mean_width_px:.1f} px"},
            {"Chỉ số": "Chiều dài ước lượng", "Giá trị": f"{report.est_length_px:.1f} px" + (f" ({report.est_length_cm:.2f} cm)" if report.est_length_cm is not None else "")},
            {"Chỉ số": "Ngưỡng confidence đang dùng", "Giá trị": f"{float(conf):.2f}"},
        ]
    )
    return annotated_rgb, summary_md, metrics_df


def inspect_batch_images(
    files: list[str] | None,
    conf: float,
    px_per_cm: float,
    weights_path: Path = DEFAULT_WEIGHTS,
):
    if not files:
        return [], pd.DataFrame(), None, "Chưa có ảnh nào được tải lên."

    model = get_model(weights_path)
    severity_rank = {"HIGH": 0, "MEDIUM": 1, "LOW": 2, "SAFE": 3}
    gallery_items = []
    rows = []

    for fpath in files:
        p = Path(fpath)
        img_pil = Image.open(p)
        img_bgr = pil_to_bgr(img_pil)
        res = model.predict(img_bgr, conf=float(conf), imgsz=640, verbose=False)[0]
        annotated_bgr, report = analyze_result(img_bgr, res, px_per_cm=float(px_per_cm))
        annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
        caption = f"{p.name} | {report.severity_code} | Area {report.area_ratio_pct:.2f}% | MaxW {report.max_width_px:.1f}px"
        gallery_items.append((annotated_rgb, caption))

        rows.append(
            {
                "Ảnh": p.name,
                "Mức độ": report.severity_code,
                "Số vết nứt": report.crack_count,
                "% Diện tích nứt": report.area_ratio_pct,
                "Bề rộng max (px)": report.max_width_px,
                "Chiều dài (px)": report.est_length_px,
                "Conf max": report.max_conf,
                "Khuyến nghị": report.recommendation,
                "_rank": severity_rank[report.severity_code],
            }
        )

    df = pd.DataFrame(rows).sort_values(["_rank", "% Diện tích nứt"], ascending=[True, False]).drop(columns=["_rank"])

    tmp_csv = Path(tempfile.gettempdir()) / "crack_batch_inspection_report.csv"
    df.to_csv(tmp_csv, index=False, encoding="utf-8-sig")

    counts = df["Mức độ"].value_counts().to_dict()
    summary = (
        f"Đã kiểm tra **{len(df)} ảnh** — "
        f"🔴 Nghiêm trọng: **{counts.get('HIGH', 0)}** · "
        f"🟠 Trung bình: **{counts.get('MEDIUM', 0)}** · "
        f"🟡 Nhẹ: **{counts.get('LOW', 0)}** · "
        f"✅ An toàn: **{counts.get('SAFE', 0)}**"
    )
    return gallery_items, df, str(tmp_csv), summary


def inspect_video(
    video_path: str | None,
    conf: float,
    on_frames: int,
    off_frames: int,
    frame_stride: int,
    weights_path: Path = DEFAULT_WEIGHTS,
):
    if not video_path:
        return None, "Vui lòng tải lên một đoạn video khảo sát bề mặt tường/mặt đường."

    model = get_model(weights_path)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None, "Không đọc được file video."

    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    stride = max(1, int(frame_stride))
    out_fps = max(1.0, fps / stride)

    out_path = str(Path(tempfile.gettempdir()) / "crack_video_inspected.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, out_fps, (width, height))

    hyst = AlertHysteresis(on_frames=int(on_frames), off_frames=int(off_frames))
    frame_idx = 0
    processed = 0
    alert_frames = 0
    raw_positive_frames = 0
    max_area_pct = 0.0

    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            if frame_idx % stride == 0:
                res = model.predict(frame_bgr, conf=float(conf), imgsz=640, verbose=False)[0]
                _, raw_report = analyze_result(frame_bgr, res)
                seen = raw_report.severity_code in ("MEDIUM", "HIGH") or raw_report.crack_count > 0
                if seen:
                    raw_positive_frames += 1
                alert_on = hyst.update(seen)
                if alert_on:
                    alert_frames += 1
                max_area_pct = max(max_area_pct, raw_report.area_ratio_pct)
                annotated_bgr, _ = analyze_result(frame_bgr, res, alert_override=alert_on)
                writer.write(annotated_bgr)
                processed += 1
            frame_idx += 1
    finally:
        cap.release()
        writer.release()

    if processed == 0:
        return None, "Video không có frame hợp lệ."

    summary_md = (
        f"### Tóm tắt kiểm tra Video (Chống nhấp nháy `N={int(on_frames)}`, `M={int(off_frames)}`)\n\n"
        f"- **Tổng số frame đã xử lý:** `{processed}` (stride = `{stride}`)\n"
        f"- **Số frame phát hiện vết nứt thô:** `{raw_positive_frames}` (`{raw_positive_frames / processed * 100:.1f}%`)\n"
        f"- **Số frame bật cảnh báo ổn định:** `{alert_frames}` (`{alert_frames / processed * 100:.1f}%`)\n"
        f"- **Giảm nhấp nháy cảnh báo:** từ `{hyst.raw_flips}` lần bật/tắt thô → chỉ còn **`{hyst.flips}` lần** sau bộ lọc hysteresis!\n"
        f"- **% diện tích vết nứt lớn nhất ghi nhận:** `{max_area_pct:.2f}%`"
    )
    return out_path, summary_md


def list_sample_examples() -> list[list]:
    if not SAMPLE_DIR.exists():
        return []
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    imgs = sorted([p for p in SAMPLE_DIR.iterdir() if p.suffix.lower() in exts])
    return [[str(p)] for p in imgs[:6]]


def build_ui(weights_path: Path, default_conf: float) -> gr.Blocks:
    samples = list_sample_examples()

    with gr.Blocks(title="CrackSeg Inspector — Đánh giá vết nứt tường & mặt đường") as demo:
        gr.Markdown(
            "# CrackSeg Inspector — Phân đoạn & Đánh giá Mức độ Vết nứt Bề mặt\n"
            "Ứng dụng thị giác máy tính (YOLO11-Seg) giúp **kỹ sư bảo trì công trình / cầu đường** "
            "phân đoạn vết nứt theo từng pixel, đo **% diện tích nứt**, ước lượng **bề rộng & chiều dài**, "
            "và tự động phân loại mức độ ưu tiên bảo trì (**An toàn / Nhẹ / Trung bình / Nghiêm trọng**)."
        )

        with gr.Tabs():
            with gr.Tab("1. Kiểm tra 1 ảnh"):
                with gr.Row():
                    with gr.Column(scale=1):
                        in_img = gr.Image(type="pil", label="Tải ảnh tường / mặt đường")
                        conf_slider = gr.Slider(
                            0.05, 0.90, value=default_conf, step=0.05,
                            label=f"Ngưỡng Confidence (chốt trên val = {default_conf:.2f})",
                        )
                        scale_input = gr.Number(
                            value=0.0, minimum=0.0, step=1.0,
                            label="Quy đổi tỷ lệ px/cm (để 0 nếu chỉ đo theo pixel)",
                        )
                        run_btn = gr.Button("Phân tích vết nứt", variant="primary")
                        if samples:
                            gr.Examples(examples=samples, inputs=[in_img], label="Ảnh test mẫu")
                    with gr.Column(scale=1):
                        out_img = gr.Image(type="numpy", label="Kết quả phân đoạn & cảnh báo")
                        out_md = gr.Markdown()
                        out_tbl = gr.Dataframe(label="Bảng chỉ số định lượng", interactive=False)

                run_btn.click(
                    fn=lambda im, c, s: inspect_single_image(im, c, s, weights_path),
                    inputs=[in_img, conf_slider, scale_input],
                    outputs=[out_img, out_md, out_tbl],
                )

            with gr.Tab("2. Kiểm tra hàng loạt & Xuất CSV"):
                with gr.Row():
                    batch_files = gr.File(file_count="multiple", file_types=["image"], label="Tải nhiều ảnh công trình")
                    with gr.Column():
                        batch_conf = gr.Slider(0.05, 0.90, value=default_conf, step=0.05, label="Ngưỡng Confidence")
                        batch_scale = gr.Number(value=0.0, minimum=0.0, step=1.0, label="Tỷ lệ px/cm (0 = pixel)")
                        batch_btn = gr.Button("Quét toàn bộ & Xếp hạng mức độ", variant="primary")
                batch_summary = gr.Markdown()
                batch_gallery = gr.Gallery(label="Ảnh đã phân tích", columns=3, height="auto")
                batch_table = gr.Dataframe(label="Bảng tổng hợp (ưu tiên Nghiêm trọng lên đầu)", interactive=False)
                batch_csv = gr.File(label="Tải báo cáo CSV")

                batch_btn.click(
                    fn=lambda fs, c, s: inspect_batch_images(fs, c, s, weights_path),
                    inputs=[batch_files, batch_conf, batch_scale],
                    outputs=[batch_gallery, batch_table, batch_csv, batch_summary],
                )

            with gr.Tab("3. Kiểm tra Video (Chống nhấp nháy)"):
                with gr.Row():
                    with gr.Column():
                        in_vid = gr.Video(label="Tải video khảo sát bề mặt")
                        vid_conf = gr.Slider(0.05, 0.90, value=default_conf, step=0.05, label="Ngưỡng Confidence")
                        vid_n = gr.Slider(1, 10, value=3, step=1, label="Bật cảnh báo sau N frame liền nhau")
                        vid_m = gr.Slider(1, 15, value=5, step=1, label="Tắt cảnh báo sau M frame sạch liền nhau")
                        vid_stride = gr.Slider(1, 5, value=2, step=1, label="Bước nhảy frame (stride) để chạy nhanh trên CPU")
                        vid_btn = gr.Button("Phân tích Video", variant="primary")
                    with gr.Column():
                        out_vid = gr.Video(label="Video kết quả kèm thanh cảnh báo")
                        vid_summary = gr.Markdown()

                vid_btn.click(
                    fn=lambda v, c, n, m, st: inspect_video(v, c, n, m, st, weights_path),
                    inputs=[in_vid, vid_conf, vid_n, vid_m, vid_stride],
                    outputs=[out_vid, vid_summary],
                )

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CrackSeg Inspector Gradio App")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="Path to trained YOLO-seg .pt file")
    parser.add_argument("--conf-file", type=Path, default=DEFAULT_CONF_FILE, help="Path to locked conf.txt")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Server host")
    parser.add_argument("--port", type=int, default=7860, help="Server port")
    parser.add_argument("--share", action="store_true", help="Create public Gradio share link")
    args = parser.parse_args()

    locked_conf = load_locked_conf(args.conf_file)
    app = build_ui(args.weights, locked_conf)
    app.launch(server_name=args.host, server_port=args.port, share=args.share, theme=gr.themes.Soft())


if __name__ == "__main__":
    main()
