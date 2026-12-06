import argparse
from pathlib import Path

from preprocess import preprocess_audio
from transcribe import transcribe_video
from detect_sounds import detect_sounds
from merge_subtitles import create_ass


def process_video(video_path, start_time=None, end_time=None, output_path=None):
    video_path = Path(video_path)

    if not video_path.is_file():
        raise FileNotFoundError(f"Видео не найдено: {video_path}")

    offset = start_time or 0

    print("\n" + "=" * 60)
    print("ЭТАП 1. ПОДГОТОВКА АУДИО")
    print("=" * 60)

    audio_path = preprocess_audio(
        video_path,
        start_time=start_time,
        end_time=end_time
    )

    print("\n" + "=" * 60)
    print("ЭТАП 2. РАСПОЗНАВАНИЕ РЕЧИ WHISPER")
    print("=" * 60)

    transcribe_video(audio_path)

    srt_path = Path("outputs") / f"{audio_path.stem}.srt"

    if not srt_path.is_file():
        raise RuntimeError("Whisper не создал SRT-файл.")

    print("\n" + "=" * 60)
    print("ЭТАП 3. РАСПОЗНАВАНИЕ ЗВУКОВ PANNs")
    print("=" * 60)

    detect_sounds(audio_path)

    events_path = (
        Path("outputs")
        / "events"
        / f"{audio_path.stem}_events.json"
    )

    if not events_path.is_file():
        raise RuntimeError("PANNs не создал JSON-файл.")

    print("\n" + "=" * 60)
    print("ЭТАП 4. ОБЪЕДИНЕНИЕ СУБТИТРОВ")
    print("=" * 60)

    if output_path is None:
        output_path = Path("outputs") / f"{video_path.stem}.ass"

    create_ass(
        srt_path=srt_path,
        events_path=events_path,
        output_path=output_path,
        video_path=video_path,
        offset=offset
    )

    print("\n" + "=" * 60)
    print("ОБРАБОТКА ЗАВЕРШЕНА")
    print("=" * 60)
    print(f"Исходное видео: {video_path}")
    print(f"Подготовленное аудио: {audio_path}")
    print(f"Субтитры Whisper: {srt_path}")
    print(f"События PANNs: {events_path}")
    print(f"Итоговый ASS: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Полный цикл обработки видео: Whisper + PANNs."
    )

    parser.add_argument(
        "video",
        help="Путь к исходному видео"
    )

    parser.add_argument(
        "--start",
        type=float,
        help="Начало обрабатываемого фрагмента в секундах"
    )

    parser.add_argument(
        "--end",
        type=float,
        help="Конец обрабатываемого фрагмента в секундах"
    )

    parser.add_argument(
        "--output",
        help="Путь к итоговому ASS-файлу"
    )

    args = parser.parse_args()

    if (args.start is None) != (args.end is None):
        parser.error("Для обработки фрагмента укажите одновременно --start и --end.")

    if args.start is not None and args.end <= args.start:
        parser.error("--end должен быть больше --start.")

    process_video(
        video_path=args.video,
        start_time=args.start,
        end_time=args.end,
        output_path=args.output
    )
