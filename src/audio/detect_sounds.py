import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from panns_inference import SoundEventDetection


MODEL_PATH = Path.home() / "panns_data" / "Cnn14_DecisionLevelMax_mAP=0.385.pth"
SAMPLE_RATE = 32000
CHUNK_SECONDS = 10
HOP_SIZE = 320

# Пороговые значения для обнаружения интересующих событий
THRESHOLDS = {
    "Speech": 0.10,
    "Music": 0.10,
    "Laughter": 0.005,
    "Screaming": 0.005,
    "Crying, sobbing": 0.005,
    "Walk, footsteps": 0.005,
    "Clapping": 0.005,
    "Applause": 0.005,
    "Shatter": 0.005,
    "Smash, crash": 0.005,
    "Whack, thwack": 0.005,
    "Door": 0.005,
    "Dog": 0.005,
}


def merge_gaps(mask, max_gap_frames):
    mask = mask.copy()
    active = np.flatnonzero(mask)

    if len(active) < 2:
        return mask

    for left, right in zip(active[:-1], active[1:]):
        if right - left <= max_gap_frames + 1:
            mask[left:right + 1] = True

    return mask


def extract_events(results, labels):
    events = []
    frame_duration = HOP_SIZE / SAMPLE_RATE

    max_gap_frames = int(0.60 / frame_duration)
    min_duration_frames = int(0.15 / frame_duration)

    for label, threshold in THRESHOLDS.items():
        if label not in labels:
            continue

        index = labels.index(label)
        scores = results[:, index]

        mask = scores >= threshold
        mask = merge_gaps(mask, max_gap_frames)

        changes = np.diff(
            np.concatenate(([False], mask, [False])).astype(int)
        )

        starts = np.where(changes == 1)[0]
        ends = np.where(changes == -1)[0]

        for start, end in zip(starts, ends):
            if end - start < min_duration_frames:
                continue

            segment_scores = scores[start:end]

            events.append({
                "label": label,
                "start": round(start * frame_duration, 2),
                "end": round(end * frame_duration, 2),
                "duration": round((end - start) * frame_duration, 2),
                "max_score": round(float(segment_scores.max()), 4),
                "mean_score": round(float(segment_scores.mean()), 4),
            })

    events.sort(key=lambda event: event["start"])
    return events


def detect_sounds(audio_path):
    audio_path = Path(audio_path)

    if not audio_path.is_file():
        raise FileNotFoundError(f"Аудиофайл не найден: {audio_path}")

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Модель PANNs не найдена: {MODEL_PATH}")

    print("Загружаем модель PANNs...")

    model = SoundEventDetection(
        checkpoint_path=str(MODEL_PATH),
        device="cuda"
    )

    all_results = []

    with sf.SoundFile(str(audio_path)) as audio_file:
        if audio_file.samplerate != SAMPLE_RATE:
            raise ValueError("Ожидается аудио с частотой 32000 Гц.")

        if audio_file.channels != 1:
            raise ValueError("Ожидается монофоническое аудио.")

        total_frames = len(audio_file)
        total_seconds = total_frames / SAMPLE_RATE
        chunk_frames = SAMPLE_RATE * CHUNK_SECONDS
        total_chunks = (total_frames + chunk_frames - 1) // chunk_frames

        print(f"Длительность аудио: {total_seconds:.1f} секунд")
        print(f"Количество блоков: {total_chunks}")

        for chunk_number in range(total_chunks):
            samples = audio_file.read(
                frames=chunk_frames,
                dtype="float32"
            )

            if len(samples) == 0:
                break

            output = model.inference(samples[np.newaxis, :])
            all_results.append(output[0])

            processed = min(
                (chunk_number + 1) * CHUNK_SECONDS,
                total_seconds
            )

            print(
                f"Обработано: {processed:.1f} / "
                f"{total_seconds:.1f} секунд"
            )

    results = np.concatenate(all_results, axis=0)

    print(f"\nКоличество временных кадров: {results.shape[0]}")
    print(f"Количество звуковых классов: {results.shape[1]}")

    events = extract_events(results, model.labels)

    output_dir = Path("outputs") / "events"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / f"{audio_path.stem}_events.json"

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(events, file, ensure_ascii=False, indent=4)

    print(f"\nНайдено событий: {len(events)}")
    print("-" * 70)

    for event in events:
        print(
            f"{event['start']:7.2f} - {event['end']:7.2f} | "
            f"{event['label']:20} | "
            f"max={event['max_score']:.4f}"
        )

    print(f"\nРезультаты сохранены: {output_path}")

    return events


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(
            "Использование: "
            "python src/audio/detect_sounds.py путь_к_аудио.wav"
        )
        sys.exit(1)

    detect_sounds(sys.argv[1])



