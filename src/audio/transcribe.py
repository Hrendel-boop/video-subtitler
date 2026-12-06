import sys
import torch
import whisper

from pathlib import Path


def format_timestamp(seconds):
    milliseconds = round(seconds * 1000)

    hours = milliseconds // 3600000
    milliseconds %= 3600000

    minutes = milliseconds // 60000
    milliseconds %= 60000

    secs = milliseconds // 1000
    milliseconds %= 1000

    return f"{hours:02}:{minutes:02}:{secs:02},{milliseconds:03}"


def transcribe_video(video_path):
    video_path = Path(video_path)

    if not video_path.exists():
        print("Ошибка: видеофайл не найден.")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Устройство: {device}")

    if device == "cuda":
        print(f"Видеокарта: {torch.cuda.get_device_name(0)}")

    print("Загрузка модели Whisper...")

    model = whisper.load_model("turbo", device=device)

    print("Начинаем распознавание речи...")

    result = model.transcribe(
    str(video_path),
    language="ru",
    task="transcribe",
    fp16=(device == "cuda"),
    beam_size=5,
    temperature=0,
    condition_on_previous_text=False,
    compression_ratio_threshold=None,
    logprob_threshold=None,
    no_speech_threshold=1.0
)

    print("\nОпределённый язык:", result.get("language"))
    print("Количество распознанных фрагментов:", len(result["segments"]))

    for i, segment in enumerate(result["segments"], start=1):
        print(
            f"{i}. {segment['start']:.2f}-{segment['end']:.2f} | "
            f"no_speech: {segment.get('no_speech_prob', 0):.3f} | "
            f"logprob: {segment.get('avg_logprob', 0):.3f} | "
            f"{segment['text']}"
        )


    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    output_path = output_dir / f"{video_path.stem}.srt"

    with open(output_path, "w", encoding="utf-8") as file:
        for index, segment in enumerate(result["segments"], start=1):
            start = format_timestamp(segment["start"])
            end = format_timestamp(segment["end"])
            text = segment["text"].strip()

            file.write(f"{index}\n")
            file.write(f"{start} --> {end}\n")
            file.write(f"{text}\n\n")

    print("\nРаспознавание завершено!")
    print(f"Субтитры сохранены: {output_path}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Использование: python src/audio/transcribe.py путь_к_видео")
    else:
        transcribe_video(sys.argv[1])
