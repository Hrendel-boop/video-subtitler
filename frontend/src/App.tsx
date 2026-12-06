import { useRef, useState } from 'react'
import './App.css'

type Module = 'subtitles' | 'faces'

type TaskResponse = {
  task_id: string
  status: 'queued' | 'running' | 'completed' | 'failed'
  module?: Module
  download_url?: string
  error?: string
}

const API_URL = 'http://127.0.0.1:8000'

function parseTime(value: string): number | null {
  const parts = value.trim().split(':').map(Number)

  if (
    parts.length < 2 ||
    parts.length > 3 ||
    parts.some((part) => !Number.isFinite(part) || part < 0)
  ) {
    return null
  }

  if (parts.some((part) => !Number.isInteger(part))) {
    return null
  }

  if (parts.length === 2) {
    const [minutes, seconds] = parts
    if (seconds >= 60) return null
    return minutes * 60 + seconds
  }

  const [hours, minutes, seconds] = parts
  if (minutes >= 60 || seconds >= 60) return null

  return hours * 3600 + minutes * 60 + seconds
}

function App() {
  const [file, setFile] = useState<File | null>(null)
  const [module, setModule] = useState<Module>('subtitles')
  const [fullVideo, setFullVideo] = useState(true)
  const [startTime, setStartTime] = useState('00:00')
  const [endTime, setEndTime] = useState('00:30')
  const [message, setMessage] = useState('')
  const [isProcessing, setIsProcessing] = useState(false)
  const [downloadUrl, setDownloadUrl] = useState('')
  const inputRef = useRef<HTMLInputElement>(null)

  const handleFile = (selectedFile?: File) => {
    if (!selectedFile) return

    if (!selectedFile.type.startsWith('video/')) {
      setMessage('Пожалуйста, выберите видеофайл.')
      return
    }

    setFile(selectedFile)
    setMessage('')
    setDownloadUrl('')
  }

  const formatSize = (bytes: number) => {
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
  }

  const wait = (milliseconds: number) =>
    new Promise((resolve) => setTimeout(resolve, milliseconds))

  const handleStart = async () => {
    if (!file || isProcessing) return

    let startSeconds: number | null = null
    let endSeconds: number | null = null

    if (!fullVideo) {
      startSeconds = parseTime(startTime)
      endSeconds = parseTime(endTime)

      if (startSeconds === null || endSeconds === null) {
        setMessage('Введите корректное время. Формат: 00:30 или 01:02:30.')
        return
      }

      if (endSeconds <= startSeconds) {
        setMessage('Время окончания должно быть больше времени начала.')
        return
      }
    }

    setIsProcessing(true)
    setMessage('Загрузка видео на локальный сервер...')
    setDownloadUrl('')

    try {
      const formData = new FormData()
      formData.append('video', file)
      formData.append('module', module)

      if (!fullVideo && startSeconds !== null && endSeconds !== null) {
        formData.append('start_time', String(startSeconds))
        formData.append('end_time', String(endSeconds))
      }

      const response = await fetch(`${API_URL}/api/process`, {
        method: 'POST',
        body: formData,
      })

      if (!response.ok) {
        const error = await response.json()
        throw new Error(error.detail || 'Не удалось отправить видео.')
      }

      const task: TaskResponse = await response.json()

      setMessage('Видео получено. Обработка запущена...')

      while (true) {
        await wait(2000)

        const statusResponse = await fetch(
          `${API_URL}/api/tasks/${task.task_id}`
        )

        if (!statusResponse.ok) {
          throw new Error('Не удалось получить статус обработки.')
        }

        const status: TaskResponse = await statusResponse.json()

        if (status.status === 'completed') {
          if (!status.download_url) {
            throw new Error('Сервер не вернул ссылку на результат.')
          }

          setDownloadUrl(`${API_URL}${status.download_url}`)
          setMessage('Обработка успешно завершена.')
          break
        }

        if (status.status === 'failed') {
          throw new Error(status.error || 'Ошибка во время обработки видео.')
        }

        setMessage(
          status.status === 'queued'
            ? 'Задача ожидает запуска...'
            : 'Видео обрабатывается. Пожалуйста, подождите...'
        )
      }
    } catch (error) {
      setMessage(
        error instanceof Error
          ? `Ошибка: ${error.message}`
          : 'Произошла неизвестная ошибка.'
      )
    } finally {
      setIsProcessing(false)
    }
  }

  return (
    <div className="app">
      <aside className="sidebar">
        <nav>
          <button className="nav-item active">
            <span className="nav-icon">▦</span>
            Обработка видео
          </button>
        </nav>
      </aside>

      <main className="main">
        <header className="topbar">
          <div className="breadcrumb">
            <span>Обработка видео</span>
          </div>
        </header>

        <div className="content">
          <section className="page-heading">
            <div className="eyebrow">VIDEO PROCESSING PLATFORM</div>
            <h1>Обработка видео</h1>
            <p>Загрузите видео и выберите инструмент для его анализа.</p>
          </section>

          <section className="panel">
            <div className="section-heading">
              <div className="step-number">01</div>
              <div>
                <h2>Загрузка видео</h2>
                <p>Выберите видеофайл для обработки</p>
              </div>
            </div>

            <div
              className={`upload-zone ${file ? 'has-file' : ''}`}
              onDragOver={(event) => event.preventDefault()}
              onDrop={(event) => {
                event.preventDefault()
                handleFile(event.dataTransfer.files[0])
              }}
              onClick={() => !isProcessing && inputRef.current?.click()}
              role="button"
              tabIndex={0}
              onKeyDown={(event) => {
                if (
                  !isProcessing &&
                  (event.key === 'Enter' || event.key === ' ')
                ) {
                  inputRef.current?.click()
                }
              }}
            >
              <input
                ref={inputRef}
                type="file"
                accept="video/*"
                hidden
                disabled={isProcessing}
                onChange={(event) => handleFile(event.target.files?.[0])}
              />

              {file ? (
                <>
                  <div className="upload-icon success">✓</div>
                  <h3>{file.name}</h3>
                  <p>{formatSize(file.size)} · Видео выбрано</p>
                  <span className="change-file">
                    Нажмите, чтобы выбрать другой файл
                  </span>
                </>
              ) : (
                <>
                  <div className="upload-icon">↑</div>
                  <h3>Перетащите видео сюда</h3>
                  <p>или нажмите, чтобы выбрать файл на компьютере</p>
                  <span className="file-formats">
                    Поддерживаются видеоформаты вашего браузера
                  </span>
                </>
              )}
            </div>
          </section>

          <section className="panel">
            <div className="section-heading">
              <div className="step-number">02</div>
              <div>
                <h2>Выбор модуля</h2>
                <p>Выберите тип анализа видео</p>
              </div>
            </div>

            <div className="module-grid">
              <button
                className={`module-card ${module === 'subtitles' ? 'selected' : ''}`}
                onClick={() => {
                  setModule('subtitles')
                  setDownloadUrl('')
                  setMessage('')
                }}
                disabled={isProcessing}
              >
                <div className="module-top">
                  <div className="module-icon">CC</div>
                  {module === 'subtitles' && (
                    <span className="selected-check">✓</span>
                  )}
                </div>
                <h3>Субтитры и звуки</h3>
                <p>
                  Распознавание речи и обнаружение звуковых событий в видео.
                </p>
              </button>

              <button
                className={`module-card ${module === 'faces' ? 'selected' : ''}`}
                onClick={() => {
                  setModule('faces')
                  setDownloadUrl('')
                  setMessage('')
                }}
                disabled={isProcessing}
              >
                <div className="module-top">
                  <div className="module-icon">◉</div>
                  {module === 'faces' && (
                    <span className="selected-check">✓</span>
                  )}
                </div>
                <h3>Анализ лиц</h3>
                <p>
                  Обнаружение лиц и анализ эмоциональных выражений.
                </p>
              </button>
            </div>
          </section>

          <section className="panel">
            <div className="section-heading">
              <div className="step-number">03</div>
              <div>
                <h2>Параметры обработки</h2>
                <p>Укажите необходимый фрагмент видео</p>
              </div>
            </div>

            <div className="range-options">
              <label className={`range-option ${fullVideo ? 'selected' : ''}`}>
                <input
                  type="radio"
                  checked={fullVideo}
                  disabled={isProcessing}
                  onChange={() => setFullVideo(true)}
                />
                <span>
                  <strong>Полное видео</strong>
                  <small>Обработать видео целиком</small>
                </span>
              </label>

              <label className={`range-option ${!fullVideo ? 'selected' : ''}`}>
                <input
                  type="radio"
                  checked={!fullVideo}
                  disabled={isProcessing}
                  onChange={() => setFullVideo(false)}
                />
                <span>
                  <strong>Отдельный фрагмент</strong>
                  <small>Указать временной интервал</small>
                </span>
              </label>
            </div>

            {!fullVideo && (
              <div className="time-fields">
                <label>
                  Начало
                  <input
                    type="text"
                    value={startTime}
                    disabled={isProcessing}
                    onChange={(event) => setStartTime(event.target.value)}
                    placeholder="00:00"
                  />
                </label>
                <label>
                  Конец
                  <input
                    type="text"
                    value={endTime}
                    disabled={isProcessing}
                    onChange={(event) => setEndTime(event.target.value)}
                    placeholder="00:30"
                  />
                </label>
              </div>
            )}
          </section>

          <section className="action-section">
            <div className="action-info">
              <strong>{file ? file.name : 'Видео не выбрано'}</strong>
              <span>
                {module === 'subtitles'
                  ? 'Модуль субтитров и звуков'
                  : 'Модуль анализа лиц'}
              </span>
            </div>

            <button
              className="start-button"
              disabled={!file || isProcessing}
              onClick={handleStart}
            >
              {isProcessing ? 'Обработка...' : 'Начать обработку'}
              {!isProcessing && <span>→</span>}
            </button>
          </section>

          {message && <div className="message">{message}</div>}

          {downloadUrl && (
            <div className="message">
              <a href={downloadUrl} download>
                Скачать результат ({module === 'subtitles' ? 'ASS' : 'MP4'})
              </a>
            </div>
          )}
        </div>
      </main>
    </div>
  )
}

export default App
