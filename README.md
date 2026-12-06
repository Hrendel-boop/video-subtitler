# Video Processing Platform

Модульная локальная платформа для обработки видео с использованием технологий искусственного интеллекта и компьютерного зрения.

Платформа включает два независимых модуля:

- **Субтитры и звуковые события** - распознавание речи с помощью Whisper и обнаружение звуковых событий с помощью PANNs.
- **Анализ лиц и эмоций** - обнаружение лиц с помощью SCRFD-34GF и анализ эмоциональных выражений с помощью EmotiEffLib.

Обработка выполняется локально на компьютере пользователя. Видеофайлы не отправляются на сторонние серверы.

## 1. Технологии

**Backend:**
- Python 3.12
- FastAPI
- Uvicorn

**Frontend:**
- React 19
- TypeScript
- Vite

**Обработка аудио:**
- OpenAI Whisper
- PANNs
- FFmpeg
- PyTorch

**Компьютерное зрение:**
- OpenCV
- ONNX Runtime GPU
- SCRFD-34GF
- EmotiEffLib
- PyTorch

## 2. Требования

Перед установкой необходимо подготовить:

- Windows 10/11
- Python 3.12
- Node.js и npm
- FFmpeg
- NVIDIA GPU с установленным драйвером, поддерживающим CUDA
- Git

Для GPU-ускорения используется CUDA. В проекте применялись PyTorch 2.7.1 и сборки CUDA 11.8, а также ONNX Runtime GPU 1.26.0.

Проверить установленные инструменты можно командами:

```powershell
python --version
node --version
npm --version
ffmpeg -version
nvidia-smi
```

## 3. Клонирование проекта

Склонируйте репозиторий:

```powershell
git clone https://github.com/YOUR_USERNAME/video-subtitler.git
```

Перейдите в каталог проекта:

```powershell
cd video-subtitler
```

Создайте необходимые каталоги, если они отсутствуют:

```powershell
New-Item -ItemType Directory -Force models, uploads, outputs
```

## 4. Установка FFmpeg

FFmpeg используется для извлечения аудиодорожки и предварительной обработки видео.

Скачать FFmpeg можно с официального сайта:

https://ffmpeg.org/download.html

После установки добавьте каталог `bin` в системную переменную PATH.

Проверьте установку:

```powershell
ffmpeg -version
ffprobe -version
```

## 5. Настройка Backend

В проекте используются два отдельных виртуальных окружения Python:

- `venv` - аудиообработка и backend.
- `venv_vision` - компьютерное зрение и анализ эмоций.

### 5.1. Создание окружения аудиообработки

В корневой папке проекта выполните:

```powershell
python -m venv venv
```

Установите PyTorch с поддержкой CUDA 11.8:

```powershell
.\venv\Scripts\python.exe -m pip install --upgrade pip
.\venv\Scripts\python.exe -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
```

Установите остальные зависимости:

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements-audio.txt
```

### 5.2. Создание окружения компьютерного зрения

Создайте второе окружение:

```powershell
python -m venv venv_vision
```

Установите PyTorch:

```powershell
.\venv_vision\Scripts\python.exe -m pip install --upgrade pip
.\venv_vision\Scripts\python.exe -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
```

Установите зависимости:

```powershell
.\venv_vision\Scripts\python.exe -m pip install -r requirements-vision.txt
```

## 6. Загрузка моделей

Веса моделей не хранятся в Git-репозитории из-за их размера. Перед использованием соответствующих модулей необходимо подготовить модели.

### 6.1. Whisper

Для распознавания речи используется модель `turbo`.

Отдельно скачивать её вручную не требуется. При первом запуске Whisper автоматически загрузит необходимые веса и сохранит их в локальном кэше.

Модель загружается при выполнении:

```python
whisper.load_model("turbo", device=device)
```

Обычно файлы модели располагаются в:

```text
%USERPROFILE%\.cache\whisper
```

### 6.2. PANNs

Для обнаружения звуковых событий используется модель:

`Cnn14_DecisionLevelMax_mAP=0.385.pth`

Создайте каталог для хранения весов:

```powershell
New-Item -ItemType Directory -Force "$HOME\panns_data"
```

Скачайте модель:

```powershell
Invoke-WebRequest `
  -Uri "https://zenodo.org/record/3987831/files/Cnn14_DecisionLevelMax_mAP%3D0.385.pth?download=1" `
  -OutFile "$HOME\panns_data\Cnn14_DecisionLevelMax_mAP=0.385.pth"
```

После загрузки файл должен находиться по адресу:

```text
%USERPROFILE%\panns_data\Cnn14_DecisionLevelMax_mAP=0.385.pth
```

### 6.3. SCRFD-34GF

Для обнаружения лиц используется модель SCRFD-34GF в формате ONNX.

Необходимое имя файла:

`34g.onnx`

Создайте каталог:

```powershell
New-Item -ItemType Directory -Force ".\models\scrfd34g"
```

Поместите файл `34g.onnx` в:

```text
models/scrfd34g/34g.onnx
```

Важно: проект использует именно ONNX-файл. Официальная таблица SCRFD также распространяет исходные предварительно обученные веса, поэтому файл `.pth` нельзя просто переименовать в `.onnx`. Необходимо получить совместимую ONNX-версию модели.

Официальная страница SCRFD:

https://github.com/deepinsight/insightface/tree/master/detection/scrfd

### 6.4. EmotiEffLib

Для распознавания эмоций используется EmotiEffLib с моделью:

`enet_b2_7`

Отдельно скачивать файл весов вручную не требуется. Библиотека загружает необходимые веса модели при первой инициализации.

В проекте используется конфигурация:

```python
EmotiEffLibRecognizer(
    engine="torch",
    model_name="enet_b2_7",
    device="cuda"
)
```

Необходимо подключение к интернету при первой загрузке модели.

## 7. Структура каталогов моделей

После подготовки файлов структура должна выглядеть следующим образом:

```text
video-subtitler/
├── models/
│   └── scrfd34g/
│       └── 34g.onnx
├── uploads/
├── outputs/
└── ...
```

Модель PANNs хранится отдельно в пользовательском каталоге `panns_data`, а модели Whisper и EmotiEffLib загружаются в кэш соответствующих библиотек.

## 8. Запуск приложения

Для запуска проекта необходимо открыть два отдельных терминала PowerShell.

### 8.1. Запуск Backend

Из корневой папки проекта выполните:

```powershell
.\venv\Scripts\python.exe -m uvicorn backend.main:app --reload
```

Backend будет доступен по адресу:

```text
http://127.0.0.1:8000
```

Проверить состояние сервера можно по адресу:

```text
http://127.0.0.1:8000/api/health
```

### 8.2. Запуск Frontend

Откройте второй терминал:

```powershell
cd frontend
```

Установите зависимости:

```powershell
npm install
```

Запустите frontend:

```powershell
npm run dev
```

Веб-интерфейс будет доступен по адресу:

```text
http://localhost:5173
```

## 9. Проверка установки

Для проверки установленных библиотек можно выполнить:

```powershell
.\venv\Scripts\python.exe -c "import torch, whisper; print('Audio:', torch.__version__); print('CUDA:', torch.cuda.is_available())"
```

Проверка окружения компьютерного зрения:

```powershell
.\venv_vision\Scripts\python.exe -c "import torch, cv2, onnxruntime; print('Torch:', torch.__version__); print('CUDA:', torch.cuda.is_available()); print('ONNX providers:', onnxruntime.get_available_providers())"
```

В списке ONNX Runtime должен присутствовать:

```text
CUDAExecutionProvider
```

## 10. Результаты обработки

Входные видеофайлы сохраняются во временном каталоге:

```text
uploads/
```

Результаты обработки сохраняются в:

```text
outputs/
```

В зависимости от выбранного модуля создаются:

- `.ass` - файл субтитров с объединёнными результатами распознавания речи и звуковых событий.
- `.mp4` - видео с визуализированными результатами обнаружения лиц и анализа эмоций.

## 11. Структура проекта

```text
video-subtitler/
├── backend/
│   └── main.py
├── frontend/
│   ├── src/
│   ├── package.json
│   └── ...
├── models/
│   └── scrfd34g/
│       └── 34g.onnx
├── outputs/
├── uploads/
├── src/
│   ├── audio/
│   │   ├── preprocess.py
│   │   ├── transcribe.py
│   │   ├── detect_sounds.py
│   │   ├── merge_subtitles.py
│   │   └── process_video.py
│   └── vision/
│       ├── test_scrfd.py
│       └── test_emotions.py
├── requirements-audio.txt
├── requirements-vision.txt
├── .gitignore
└── README.md
```

## 12. Примечания

- Виртуальные окружения Python не включаются в репозиторий. Они создаются отдельно при установке.
- Веса моделей не включаются в репозиторий и загружаются отдельно.
- Каталоги `uploads` и `outputs` предназначены для пользовательских видео и результатов обработки.
- Для работы GPU-ускорения необходим совместимый драйвер NVIDIA.
- При первом запуске отдельных моделей может потребоваться подключение к интернету для загрузки весов.
- Для обработки видео используются локальные ресурсы компьютера пользователя.
