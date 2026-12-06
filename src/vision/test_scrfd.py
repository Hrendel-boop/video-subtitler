import argparse
import os
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


MODEL_PATH = Path("models/scrfd34g/34g.onnx")
INPUT_SIZE = (640, 640)
STRIDES = [8, 16, 32]
NUM_ANCHORS = 2


def create_anchors():
    anchors = {}

    for stride in STRIDES:
        height = INPUT_SIZE[1] // stride
        width = INPUT_SIZE[0] // stride

        y, x = np.mgrid[:height, :width]
        centers = np.stack((x, y), axis=-1).reshape(-1, 2)
        centers = np.repeat(centers, NUM_ANCHORS, axis=0)
        anchors[stride] = (centers * stride).astype(np.float32)

    return anchors


def preprocess(frame):
    h, w = frame.shape[:2]
    target_w, target_h = INPUT_SIZE

    scale = min(target_w / w, target_h / h)
    new_w = int(w * scale)
    new_h = int(h * scale)

    resized = cv2.resize(frame, (new_w, new_h))

    padded = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    padded[:new_h, :new_w] = resized

    blob = (padded.astype(np.float32) - 127.5) / 128.0
    blob = blob[:, :, ::-1].transpose(2, 0, 1)

    return np.expand_dims(blob, axis=0).astype(np.float32), scale


def decode_faces(outputs, anchors, scale, threshold=0.65):
    all_boxes = []
    all_scores = []

    for i, stride in enumerate(STRIDES):
        scores = outputs[i].reshape(-1)
        distances = outputs[i + 3].reshape(-1, 4)
        centers = anchors[stride]

        selected = scores >= threshold

        if not np.any(selected):
            continue

        scores = scores[selected]
        distances = distances[selected] * stride
        centers = centers[selected]

        boxes = np.stack([
            centers[:, 0] - distances[:, 0],
            centers[:, 1] - distances[:, 1],
            centers[:, 0] + distances[:, 2],
            centers[:, 1] + distances[:, 3]
        ], axis=1)

        boxes /= scale

        all_boxes.extend(boxes.tolist())
        all_scores.extend(scores.tolist())

    if not all_boxes:
        return []

    boxes = np.asarray(all_boxes, dtype=np.float32)
    scores = np.asarray(all_scores, dtype=np.float32)

    xywh = [
        [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]
        for x1, y1, x2, y2 in boxes
    ]

    indices = cv2.dnn.NMSBoxes(
        xywh,
        scores.tolist(),
        threshold,
        0.4
    )

    if len(indices) == 0:
        return []

    return [
        (boxes[i], float(scores[i]))
        for i in np.asarray(indices).reshape(-1)
    ]


def main():
    parser = argparse.ArgumentParser(
        description="SCRFD-34G: РѕР±РЅР°СЂСѓР¶РµРЅРёРµ Р»РёС† РІ РІРёРґРµРѕ"
    )

    parser.add_argument(
        "--video",
        required=True,
        help="РџСѓС‚СЊ Рє РІС…РѕРґРЅРѕРјСѓ РІРёРґРµРѕ"
    )

    parser.add_argument(
        "--start",
        type=float,
        default=0,
        help="РќР°С‡Р°Р»Рѕ РѕР±СЂР°Р±РѕС‚РєРё РІ СЃРµРєСѓРЅРґР°С…"
    )

    parser.add_argument(
        "--end",
        type=float,
        default=None,
        help="РљРѕРЅРµС† РѕР±СЂР°Р±РѕС‚РєРё РІ СЃРµРєСѓРЅРґР°С…. РџРѕ СѓРјРѕР»С‡Р°РЅРёСЋ РґРѕ РєРѕРЅС†Р° РІРёРґРµРѕ"
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.65,
        help="РџРѕСЂРѕРі СѓРІРµСЂРµРЅРЅРѕСЃС‚Рё РѕР±РЅР°СЂСѓР¶РµРЅРёСЏ"
    )

    parser.add_argument(
        "--output",
        default=None,
        help="РџСѓС‚СЊ Рє РІС‹С…РѕРґРЅРѕРјСѓ РІРёРґРµРѕ"
    )

    args = parser.parse_args()

    video_path = Path(args.video)

    if not video_path.is_file():
        raise FileNotFoundError(f"Р’РёРґРµРѕ РЅРµ РЅР°Р№РґРµРЅРѕ: {video_path}")

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"РњРѕРґРµР»СЊ РЅРµ РЅР°Р№РґРµРЅР°: {MODEL_PATH}")

    if args.start < 0:
        raise ValueError("--start РЅРµ РјРѕР¶РµС‚ Р±С‹С‚СЊ РѕС‚СЂРёС†Р°С‚РµР»СЊРЅС‹Рј")

    if args.end is not None and args.end <= args.start:
        raise ValueError("--end РґРѕР»Р¶РµРЅ Р±С‹С‚СЊ Р±РѕР»СЊС€Рµ --start")

    if not 0 < args.threshold <= 1:
        raise ValueError("--threshold РґРѕР»Р¶РµРЅ Р±С‹С‚СЊ РѕС‚ 0 РґРѕ 1")

    ort.preload_dlls(directory="")

    session = ort.InferenceSession(
        str(MODEL_PATH),
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
    )

    anchors = create_anchors()

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError("РќРµ СѓРґР°Р»РѕСЃСЊ РѕС‚РєСЂС‹С‚СЊ РІРёРґРµРѕ")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0 or total_frames <= 0:
        cap.release()
        raise RuntimeError("РќРµ СѓРґР°Р»РѕСЃСЊ РѕРїСЂРµРґРµР»РёС‚СЊ РїР°СЂР°РјРµС‚СЂС‹ РІРёРґРµРѕ")

    video_duration = total_frames / fps

    if args.start >= video_duration:
        cap.release()
        raise ValueError("РќР°С‡Р°Р»Рѕ РѕР±СЂР°Р±РѕС‚РєРё РІС‹С…РѕРґРёС‚ Р·Р° РґР»РёС‚РµР»СЊРЅРѕСЃС‚СЊ РІРёРґРµРѕ")

    start_time = args.start
    end_time = min(args.end, video_duration) if args.end is not None else video_duration

    start_frame = int(start_time * fps)
    end_frame = min(int(end_time * fps), total_frames)

    if end_frame <= start_frame:
        cap.release()
        raise ValueError("Р’С‹Р±СЂР°РЅРЅС‹Р№ РІСЂРµРјРµРЅРЅРѕР№ РёРЅС‚РµСЂРІР°Р» РїСѓСЃС‚")

    output_path = (
        Path(args.output)
        if args.output
        else Path("outputs") / f"{video_path.stem}_scrfd.mp4"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.resolve() == video_path.resolve():
        cap.release()
        raise ValueError("РќРµР»СЊР·СЏ РїРµСЂРµР·Р°РїРёСЃС‹РІР°С‚СЊ РёСЃС…РѕРґРЅРѕРµ РІРёРґРµРѕ")

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError("РќРµ СѓРґР°Р»РѕСЃСЊ СЃРѕР·РґР°С‚СЊ РІС‹С…РѕРґРЅРѕРµ РІРёРґРµРѕ")

    frame_number = start_frame
    total_detections = 0
    frames_with_faces = 0
    started = time.time()

    print(f"Р’РёРґРµРѕ: {video_path}")
    print(f"Р Р°Р·СЂРµС€РµРЅРёРµ: {width}x{height}")
    print(f"Р”Р»РёС‚РµР»СЊРЅРѕСЃС‚СЊ: {video_duration:.2f} СЃРµРє.")
    print(f"РћР±СЂР°Р±РѕС‚РєР°: {start_time:.2f} - {end_time:.2f} СЃРµРє.")
    print(f"РџСЂРѕРІР°Р№РґРµСЂС‹: {session.get_providers()}")

    try:
        while frame_number < end_frame:
            ret, frame = cap.read()

            if not ret:
                break

            blob, scale = preprocess(frame)

            outputs = session.run(
                None,
                {session.get_inputs()[0].name: blob}
            )

            faces = decode_faces(
                outputs,
                anchors,
                scale,
                args.threshold
            )

            if faces:
                frames_with_faces += 1

            total_detections += len(faces)

            for box, score in faces:
                x1, y1, x2, y2 = box.astype(int)

                x1 = max(0, min(width - 1, x1))
                y1 = max(0, min(height - 1, y1))
                x2 = max(0, min(width - 1, x2))
                y2 = max(0, min(height - 1, y2))

                cv2.rectangle(
                    frame, (x1, y1), (x2, y2), (0, 255, 0), 2
                )

                cv2.putText(
                    frame,
                    f"Face {score:.2f}",
                    (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

            writer.write(frame)
            frame_number += 1

            processed = frame_number - start_frame

            if processed % max(1, int(fps * 5)) == 0:
                elapsed = time.time() - started
                print(
                    f"РљР°РґСЂРѕРІ: {processed} | "
                    f"РЎРєРѕСЂРѕСЃС‚СЊ: {processed / max(elapsed, 0.001):.2f} FPS | "
                    f"РћР±РЅР°СЂСѓР¶РµРЅРёР№: {total_detections}"
                )

    finally:
        cap.release()
        writer.release()

    elapsed = time.time() - started
    processed = frame_number - start_frame

    print("\nРўР•РЎРў Р—РђР’Р•Р РЁРЃРќ")
    print(f"РћР±СЂР°Р±РѕС‚Р°РЅРѕ РєР°РґСЂРѕРІ: {processed}")
    print(f"РљР°РґСЂРѕРІ СЃ Р»РёС†Р°РјРё: {frames_with_faces}")
    print(f"Р’СЃРµРіРѕ РѕР±РЅР°СЂСѓР¶РµРЅРёР№: {total_detections}")
    print(f"РЎСЂРµРґРЅСЏСЏ СЃРєРѕСЂРѕСЃС‚СЊ: {processed / max(elapsed, 0.001):.2f} FPS")
    print(f"Р’СЂРµРјСЏ РѕР±СЂР°Р±РѕС‚РєРё: {elapsed:.2f} СЃРµРє.")
    print(f"Р РµР·СѓР»СЊС‚Р°С‚: {output_path}")


if __name__ == "__main__":
    main()


