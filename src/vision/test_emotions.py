import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from emotiefflib.facial_analysis import EmotiEffLibRecognizer

from test_scrfd import (
    MODEL_PATH,
    create_anchors,
    preprocess,
    decode_faces,
)


def calculate_iou(box_a, box_b):
    """Intersection over Union РґР»СЏ РґРІСѓС… СЂР°РјРѕРє [x1, y1, x2, y2]."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def assign_tracks(detections, tracks, frame_number, next_track_id,
                  max_age=10, iou_threshold=0.25):
    """
    РЎРѕРїРѕСЃС‚Р°РІР»СЏРµС‚ РѕР±РЅР°СЂСѓР¶РµРЅРЅС‹Рµ Р»РёС†Р° СЃ СЃСѓС‰РµСЃС‚РІСѓСЋС‰РёРјРё С‚СЂРµРєР°РјРё РїРѕ IoU.
    Р’РѕР·РІСЂР°С‰Р°РµС‚ ID С‚СЂРµРєР° РґР»СЏ РєР°Р¶РґРѕРіРѕ detection РІ РёСЃС…РѕРґРЅРѕРј РїРѕСЂСЏРґРєРµ.
    """
    candidates = []

    for detection_index, detection in enumerate(detections):
        for track_id, track in tracks.items():
            age = frame_number - track["last_seen"]
            if age <= max_age:
                iou = calculate_iou(detection["box"], track["box"])
                if iou >= iou_threshold:
                    candidates.append((iou, detection_index, track_id))

    candidates.sort(reverse=True)

    assignments = [None] * len(detections)
    used_detections = set()
    used_tracks = set()

    for _, detection_index, track_id in candidates:
        if detection_index in used_detections or track_id in used_tracks:
            continue
        assignments[detection_index] = track_id
        used_detections.add(detection_index)
        used_tracks.add(track_id)

    for detection_index in range(len(detections)):
        if assignments[detection_index] is None:
            assignments[detection_index] = next_track_id
            next_track_id += 1

    # РЈРґР°Р»СЏРµРј С‚СЂРµРєРё, РєРѕС‚РѕСЂС‹Рµ РґР°РІРЅРѕ РЅРµ РїРѕСЏРІР»СЏР»РёСЃСЊ.
    expired = [
        track_id
        for track_id, track in tracks.items()
        if frame_number - track["last_seen"] > max_age
    ]
    for track_id in expired:
        del tracks[track_id]

    return assignments, next_track_id


def main():
    parser = argparse.ArgumentParser(
        description="SCRFD-34G + EmotiEffLib: РѕР±РЅР°СЂСѓР¶РµРЅРёРµ Р»РёС† Рё СЂР°СЃРїРѕР·РЅР°РІР°РЅРёРµ СЌРјРѕС†РёР№"
    )

    parser.add_argument("--video", required=True, help="РџСѓС‚СЊ Рє РІРёРґРµРѕ")
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--end", type=float, default=None)
    parser.add_argument("--threshold", type=float, default=0.65)
    parser.add_argument("--output", default=None)
    parser.add_argument("--emotion-threshold", type=float, default=0.0)
    parser.add_argument(
        "--ema-alpha",
        type=float,
        default=0.25,
        help="РЎРєРѕСЂРѕСЃС‚СЊ РѕР±РЅРѕРІР»РµРЅРёСЏ EMA: РјРµРЅСЊС€Рµ Р·РЅР°С‡РµРЅРёРµ = СЃРёР»СЊРЅРµРµ СЃРіР»Р°Р¶РёРІР°РЅРёРµ"
    )
    parser.add_argument(
        "--track-iou",
        type=float,
        default=0.25,
        help="РњРёРЅРёРјР°Р»СЊРЅС‹Р№ IoU РґР»СЏ СЃРѕРїРѕСЃС‚Р°РІР»РµРЅРёСЏ Р»РёС†"
    )
    args = parser.parse_args()

    video_path = Path(args.video)

    if not video_path.is_file():
        raise FileNotFoundError(f"Р’РёРґРµРѕ РЅРµ РЅР°Р№РґРµРЅРѕ: {video_path}")

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"SCRFD-РјРѕРґРµР»СЊ РЅРµ РЅР°Р№РґРµРЅР°: {MODEL_PATH}")

    if args.start < 0:
        raise ValueError("--start РЅРµ РјРѕР¶РµС‚ Р±С‹С‚СЊ РѕС‚СЂРёС†Р°С‚РµР»СЊРЅС‹Рј")

    if args.end is not None and args.end <= args.start:
        raise ValueError("--end РґРѕР»Р¶РµРЅ Р±С‹С‚СЊ Р±РѕР»СЊС€Рµ --start")

    if not 0 < args.threshold <= 1:
        raise ValueError("--threshold РґРѕР»Р¶РµРЅ Р±С‹С‚СЊ РѕС‚ 0 РґРѕ 1")

    if not 0 <= args.emotion_threshold <= 1:
        raise ValueError("--emotion-threshold РґРѕР»Р¶РµРЅ Р±С‹С‚СЊ РѕС‚ 0 РґРѕ 1")

    if not 0 < args.ema_alpha <= 1:
        raise ValueError("--ema-alpha РґРѕР»Р¶РµРЅ Р±С‹С‚СЊ Р±РѕР»СЊС€Рµ 0 Рё РЅРµ Р±РѕР»СЊС€Рµ 1")

    if not 0 <= args.track_iou <= 1:
        raise ValueError("--track-iou РґРѕР»Р¶РµРЅ Р±С‹С‚СЊ РѕС‚ 0 РґРѕ 1")

    ort.preload_dlls(directory="")

    face_session = ort.InferenceSession(
        str(MODEL_PATH),
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
    )
    anchors = create_anchors()

    emotion_model = EmotiEffLibRecognizer(
        engine="torch",
        model_name="enet_b2_7",
        device="cuda"
    )

    print("SCRFD:", face_session.get_providers())
    print("EmotiEffLib:", emotion_model.device)
    print("РњРѕРґРµР»СЊ СЌРјРѕС†РёР№:", emotion_model.idx_to_emotion_class)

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

    duration = total_frames / fps

    if args.start >= duration:
        cap.release()
        raise ValueError("РќР°С‡Р°Р»Рѕ РѕР±СЂР°Р±РѕС‚РєРё РІС‹С…РѕРґРёС‚ Р·Р° РґР»РёС‚РµР»СЊРЅРѕСЃС‚СЊ РІРёРґРµРѕ")

    end_time = min(args.end, duration) if args.end is not None else duration
    start_frame = int(args.start * fps)
    end_frame = min(int(end_time * fps), total_frames)

    output_path = (
        Path(args.output)
        if args.output
        else Path("outputs") / f"{video_path.stem}_emotions.mp4"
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
    total_faces = 0
    frames_with_faces = 0
    started = time.time()

    # РЎРѕСЃС‚РѕСЏРЅРёРµ С‚СЂРµРєРѕРІ: СЂР°РјРєР°, СЃРіР»Р°Р¶РµРЅРЅС‹Рµ РІРµСЂРѕСЏС‚РЅРѕСЃС‚Рё Рё РїРѕСЃР»РµРґРЅРёР№ РєР°РґСЂ.
    tracks = {}
    next_track_id = 1

    class_names = [
        emotion_model.idx_to_emotion_class[i]
        for i in range(len(emotion_model.idx_to_emotion_class))
    ]

    print(f"Р’РёРґРµРѕ: {video_path}")
    print(f"Р Р°Р·СЂРµС€РµРЅРёРµ: {width}x{height}")
    print(f"Р”Р»РёС‚РµР»СЊРЅРѕСЃС‚СЊ: {duration:.2f} СЃРµРє.")
    print(f"РћР±СЂР°Р±РѕС‚РєР°: {args.start:.2f} - {end_time:.2f} СЃРµРє.")
    print(f"EMA alpha: {args.ema_alpha}")
    print(f"IoU threshold: {args.track_iou}")

    try:
        while frame_number < end_frame:
            ret, frame = cap.read()
            if not ret:
                break

            blob, scale = preprocess(frame)
            outputs = face_session.run(
                None,
                {face_session.get_inputs()[0].name: blob}
            )
            raw_faces = decode_faces(
                outputs,
                anchors,
                scale,
                args.threshold
            )

            detections = []
            for box, face_score in raw_faces:
                x1, y1, x2, y2 = box.astype(int)

                x1 = max(0, min(width - 1, x1))
                y1 = max(0, min(height - 1, y1))
                x2 = max(0, min(width, x2))
                y2 = max(0, min(height, y2))

                if x2 <= x1 or y2 <= y1:
                    continue

                face_crop = frame[y1:y2, x1:x2]
                if face_crop.size == 0:
                    continue

                detections.append({
                    "box": np.array([x1, y1, x2, y2], dtype=np.float32),
                    "crop": face_crop,
                })

            if detections:
                frames_with_faces += 1

            track_ids, next_track_id = assign_tracks(
                detections,
                tracks,
                frame_number,
                next_track_id,
                max_age=10,
                iou_threshold=args.track_iou
            )

            for detection, track_id in zip(detections, track_ids):
                x1, y1, x2, y2 = detection["box"].astype(int)
                face_rgb = cv2.cvtColor(
                    detection["crop"],
                    cv2.COLOR_BGR2RGB
                )

                labels, probabilities = emotion_model.predict_emotions(
                    face_rgb,
                    logits=False
                )

                current_scores = np.asarray(
                    probabilities[0],
                    dtype=np.float32
                )

                # РћР±РЅРѕРІР»СЏРµРј EMA РѕС‚РґРµР»СЊРЅРѕ РґР»СЏ РєР°Р¶РґРѕРіРѕ РѕС‚СЃР»РµР¶РёРІР°РµРјРѕРіРѕ Р»РёС†Р°.
                if track_id not in tracks:
                    tracks[track_id] = {
                        "box": detection["box"].copy(),
                        "scores": current_scores.copy(),
                        "last_seen": frame_number,
                    }
                else:
                    track = tracks[track_id]
                    track["scores"] = (
                        args.ema_alpha * current_scores
                        + (1.0 - args.ema_alpha) * track["scores"]
                    )
                    track["box"] = detection["box"].copy()
                    track["last_seen"] = frame_number

                smoothed_scores = tracks[track_id]["scores"]
                emotion_index = int(np.argmax(smoothed_scores))
                emotion = class_names[emotion_index]
                confidence = float(smoothed_scores[emotion_index])

                total_faces += 1

                color = (0, 255, 0)
                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2
                )

                label = (
                    f"ID {track_id} | {emotion}: "
                    f"{confidence * 100:.1f}%"
                )
                cv2.putText(
                    frame,
                    label,
                    (x1, max(25, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    color,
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
                    f"РћР±РЅР°СЂСѓР¶РµРЅРёР№ Р»РёС†: {total_faces} | "
                    f"РђРєС‚РёРІРЅС‹С… С‚СЂРµРєРѕРІ: {len(tracks)}"
                )

    finally:
        cap.release()
        writer.release()

    elapsed = time.time() - started
    processed = frame_number - start_frame

    print("\nРћР‘Р РђР‘РћРўРљРђ Р—РђР’Р•Р РЁР•РќРђ")
    print(f"РћР±СЂР°Р±РѕС‚Р°РЅРѕ РєР°РґСЂРѕРІ: {processed}")
    print(f"РљР°РґСЂРѕРІ СЃ Р»РёС†Р°РјРё: {frames_with_faces}")
    print(f"РћР±РЅР°СЂСѓР¶РµРЅРёР№ Р»РёС†: {total_faces}")
    print(f"РЎСЂРµРґРЅСЏСЏ СЃРєРѕСЂРѕСЃС‚СЊ: {processed / max(elapsed, 0.001):.2f} FPS")
    print(f"Р’СЂРµРјСЏ РѕР±СЂР°Р±РѕС‚РєРё: {elapsed:.2f} СЃРµРє.")
    print(f"Р РµР·СѓР»СЊС‚Р°С‚: {output_path}")


if __name__ == "__main__":
    main()

