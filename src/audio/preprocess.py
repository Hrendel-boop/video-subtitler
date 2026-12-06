import subprocess
import shutil
from pathlib import Path


def preprocess_audio(input_path, start_time=None, end_time=None):
    input_path = Path(input_path)

    if not input_path.is_file():
        raise FileNotFoundError(f"Файл не найден: {input_path}")

    if start_time is not None and start_time < 0:
        raise ValueError("Время начала не может быть отрицательным.")

    if end_time is not None and end_time <= 0:
        raise ValueError("Время окончания должно быть больше нуля.")

    if start_time is not None and end_time is not None:
        if end_time <= start_time:
            raise ValueError("Время окончания должно быть больше времени начала.")

    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")

    if not ffmpeg or not ffprobe:
        raise RuntimeError("FFmpeg и FFprobe не найдены в PATH.")

    output_dir = Path("outputs") / "audio"
    output_dir.mkdir(parents=True, exist_ok=True)

    suffix = (
        f"_{int(start_time or 0)}_{int(end_time)}"
        if end_time is not None
        else "_full"
    )
    output_path = output_dir / f"{input_path.stem}{suffix}_panns.wav"

    probe = subprocess.run(
        [
            ffprobe, "-v", "error",
            "-select_streams", "a:0",
            "-show_entries", "stream=index",
            "-of", "csv=p=0",
            str(input_path)
        ],
        capture_output=True,
        text=True
    )

    if probe.returncode != 0 or not probe.stdout.strip():
        raise RuntimeError("В файле не найдена аудиодорожка.")

    command = [ffmpeg, "-y", "-i", str(input_path)]

    if start_time is not None:
        command.extend(["-ss", str(start_time)])

    command.extend(["-map", "0:a:0"])

    if end_time is not None:
        duration = end_time - (start_time or 0)
        command.extend(["-t", str(duration)])

    command.extend([
        "-vn",
        "-ac", "1",
        "-ar", "32000",
        "-c:a", "pcm_s16le",
        str(output_path)
    ])

    result = subprocess.run(command)

    if result.returncode != 0:
        raise RuntimeError("Не удалось подготовить аудио.")

    print(f"Аудио подготовлено: {output_path}")

    return output_path


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Использование: python src/audio/preprocess.py video.mp4 [начало] [конец]")
        sys.exit(1)

    source = sys.argv[1]
    start = float(sys.argv[2]) if len(sys.argv) > 2 else None
    end = float(sys.argv[3]) if len(sys.argv) > 3 else None

    preprocess_audio(source, start, end)
