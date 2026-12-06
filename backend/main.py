import subprocess
import uuid
from pathlib import Path

from fastapi import FastAPI, BackgroundTasks, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse


PROJECT_ROOT = Path(__file__).resolve().parent.parent
UPLOADS_DIR = PROJECT_ROOT / "uploads"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

UPLOADS_DIR.mkdir(exist_ok=True)
OUTPUTS_DIR.mkdir(exist_ok=True)

ALLOWED_EXTENSIONS = {
    ".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".mpeg", ".mpg"
}

PYTHON_AUDIO = PROJECT_ROOT / "venv" / "Scripts" / "python.exe"
PYTHON_VISION = PROJECT_ROOT / "venv_vision" / "Scripts" / "python.exe"

tasks = {}

app = FastAPI(
    title="Video Processing API",
    description="Local video processing platform",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    return {
        "status": "ok",
        "message": "Video Processing API is running",
    }


@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "backend": "online",
    }


def run_processing(task_id, video_path, module, start_time, end_time, output_path):
    tasks[task_id]["status"] = "running"

    if module == "subtitles":
        python_executable = PYTHON_AUDIO
        script = PROJECT_ROOT / "src" / "audio" / "process_video.py"
        command = [
            str(python_executable),
            str(script),
            str(video_path),
            "--output",
            str(output_path),
        ]

    elif module == "faces":
        python_executable = PYTHON_VISION
        script = PROJECT_ROOT / "src" / "vision" / "test_emotions.py"
        command = [
            str(python_executable),
            str(script),
            "--video",
            str(video_path),
            "--output",
            str(output_path),
        ]

    else:
        tasks[task_id]["status"] = "failed"
        tasks[task_id]["error"] = "Неизвестный модуль обработки."
        return

    if not python_executable.is_file():
        tasks[task_id]["status"] = "failed"
        tasks[task_id]["error"] = (
            f"Python-интерпретатор не найден: {python_executable}"
        )
        return

    if start_time is not None and end_time is not None:
        command.extend(["--start", str(start_time), "--end", str(end_time)])

    try:
        result = subprocess.run(
            command,
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )

        if result.returncode != 0:
            tasks[task_id]["status"] = "failed"
            tasks[task_id]["error"] = (
                result.stderr[-5000:] or result.stdout[-5000:] or
                "Ошибка во время обработки видео."
            )
            return

        if not output_path.is_file():
            tasks[task_id]["status"] = "failed"
            tasks[task_id]["error"] = "Скрипт завершился, но выходной файл не найден."
            return

        tasks[task_id]["status"] = "completed"
        tasks[task_id]["output"] = output_path.name

    except Exception as error:
        tasks[task_id]["status"] = "failed"
        tasks[task_id]["error"] = str(error)


@app.post("/api/process")
async def process_video(
    background_tasks: BackgroundTasks,
    video: UploadFile = File(...),
    module: str = Form(...),
    start_time: float | None = Form(None),
    end_time: float | None = Form(None),
):
    if module not in {"subtitles", "faces"}:
        raise HTTPException(status_code=400, detail="Неизвестный модуль обработки.")

    if (start_time is None) != (end_time is None):
        raise HTTPException(
            status_code=400,
            detail="Для обработки фрагмента укажите начало и конец.",
        )

    if start_time is not None:
        if start_time < 0 or end_time <= start_time:
            raise HTTPException(
                status_code=400,
                detail="Некорректный временной диапазон.",
            )

    extension = Path(video.filename or "").suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Неподдерживаемый формат видео.",
        )

    task_id = uuid.uuid4().hex
    video_path = UPLOADS_DIR / f"{task_id}{extension}"
    output_extension = ".ass" if module == "subtitles" else ".mp4"
    output_path = OUTPUTS_DIR / f"{task_id}{output_extension}"

    try:
        with video_path.open("wb") as destination:
            while chunk := await video.read(1024 * 1024):
                destination.write(chunk)
    except Exception as error:
        video_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=500,
            detail=f"Не удалось сохранить видео: {error}",
        )

    tasks[task_id] = {
        "status": "queued",
        "module": module,
        "output": None,
        "error": None,
    }

    background_tasks.add_task(
        run_processing,
        task_id,
        video_path,
        module,
        start_time,
        end_time,
        output_path,
    )

    return {
        "task_id": task_id,
        "status": "queued",
    }


@app.get("/api/tasks/{task_id}")
async def get_task(task_id: str):
    task = tasks.get(task_id)

    if task is None:
        raise HTTPException(status_code=404, detail="Задача не найдена.")

    response = {
        "task_id": task_id,
        "status": task["status"],
        "module": task["module"],
    }

    if task["status"] == "completed":
        response["download_url"] = f"/api/tasks/{task_id}/download"

    if task["status"] == "failed":
        response["error"] = task["error"]

    return response


@app.get("/api/tasks/{task_id}/download")
async def download_result(task_id: str):
    task = tasks.get(task_id)

    if task is None:
        raise HTTPException(status_code=404, detail="Задача не найдена.")

    if task["status"] != "completed":
        raise HTTPException(status_code=400, detail="Результат ещё не готов.")

    output_path = OUTPUTS_DIR / task["output"]

    if not output_path.is_file():
        raise HTTPException(status_code=404, detail="Файл результата не найден.")

    return FileResponse(
        path=output_path,
        filename=output_path.name,
    )
