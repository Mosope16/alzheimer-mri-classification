import { useCallback, useEffect, useRef, useState } from 'react'
import {
  fileToBase64,
  generateGradCAM,
  getHealth,
  predictScan,
  urlToBase64,
  type HealthResponse,
  type ModelName,
  type PredictionResponse,
  type SampleScan,
} from './lib/api'
import { TopBar } from './components/TopBar'
import { ScanInputPanel } from './components/ScanInputPanel'
import { GradCAMViewer, type ViewerMode } from './components/GradCAMViewer'
import { PredictionPanel } from './components/PredictionPanel'

const ALLOWED_TYPES = new Set(['image/jpeg', 'image/png', 'image/webp'])
const MAX_FILE_BYTES = 10 * 1024 * 1024
const VALID_MODELS = new Set<ModelName>(['custom_cnn', 'resnet50', 'efficientnet_b0'])
const VALID_VIEWS = new Set<ViewerMode>(['overlay', 'original', 'split'])

function getInitialUrlState(): {
  model: ModelName
  view: ViewerMode
  target: number | null
} {
  const params = new URLSearchParams(window.location.search)
  const rawModel = params.get('model') as ModelName | null
  const rawView = params.get('view') as ViewerMode | null
  const rawTarget = params.get('target')
  const parsedTarget =
    rawTarget !== null && /^[0-2]$/.test(rawTarget) ? Number(rawTarget) : null

  return {
    model: rawModel && VALID_MODELS.has(rawModel) ? rawModel : 'custom_cnn',
    view: rawView && VALID_VIEWS.has(rawView) ? rawView : 'overlay',
    target: parsedTarget,
  }
}

export function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [healthError, setHealthError] = useState<string | null>(null)
  const [checkingHealth, setCheckingHealth] = useState(true)

  const [selectedModel, setSelectedModel] = useState<ModelName>(
    () => getInitialUrlState().model,
  )
  const [imageBase64, setImageBase64] = useState<string | null>(null)
  const [previewUrl, setPreviewUrl] = useState<string | null>(null)
  const [activeSampleId, setActiveSampleId] = useState<string | null>(null)
  const [activeFileName, setActiveFileName] = useState<string | null>(null)
  const [fileError, setFileError] = useState<string | null>(null)

  const [prediction, setPrediction] = useState<PredictionResponse | null>(null)
  const [latencyMs, setLatencyMs] = useState<number | null>(null)
  const [predictLoading, setPredictLoading] = useState(false)
  const [predictError, setPredictError] = useState<string | null>(null)

  const [heatmap, setHeatmap] = useState<number[][] | null>(null)
  const [gradcamLoading, setGradcamLoading] = useState(false)
  const [gradcamError, setGradcamError] = useState<string | null>(null)

  const [viewMode, setViewMode] = useState<ViewerMode>(
    () => getInitialUrlState().view,
  )
  const [opacity, setOpacity] = useState(0.55)
  const [targetClass, setTargetClass] = useState<number | null>(
    () => getInitialUrlState().target,
  )

  useEffect(() => {
    const params = new URLSearchParams(window.location.search)
    params.set('model', selectedModel)
    params.set('view', viewMode)
    if (targetClass === null) {
      params.delete('target')
    } else {
      params.set('target', String(targetClass))
    }
    const nextSearch = params.toString()
    const nextUrl = nextSearch
      ? `${window.location.pathname}?${nextSearch}`
      : window.location.pathname
    window.history.replaceState(null, '', nextUrl)
  }, [selectedModel, viewMode, targetClass])

  const requestSeqRef = useRef(0)

  const applyHealthResult = useCallback(
    (data: HealthResponse) => {
      setHealth(data)
      setHealthError(null)
      if (
        data.models_loaded.length > 0 &&
        !data.models_loaded.includes(selectedModel)
      ) {
        setSelectedModel(data.models_loaded[0] as ModelName)
      }
    },
    [selectedModel],
  )

  const checkHealth = useCallback(async () => {
    setCheckingHealth(true)
    setHealthError(null)
    try {
      const data = await getHealth()
      applyHealthResult(data)
    } catch (err) {
      setHealth(null)
      setHealthError(
        err instanceof Error
          ? err.message
          : 'Could not reach FastAPI backend at localhost:8000',
      )
    } finally {
      setCheckingHealth(false)
    }
  }, [applyHealthResult])

  useEffect(() => {
    let cancelled = false
    getHealth()
      .then((data) => {
        if (!cancelled) applyHealthResult(data)
      })
      .catch((err) => {
        if (!cancelled) {
          setHealth(null)
          setHealthError(
            err instanceof Error
              ? err.message
              : 'Could not reach FastAPI backend at localhost:8000',
          )
        }
      })
      .finally(() => {
        if (!cancelled) setCheckingHealth(false)
      })
    return () => {
      cancelled = true
    }
  }, [applyHealthResult])

  const runGradCAM = useCallback(
    async (
      b64: string,
      model: ModelName,
      target: number | null,
      seq: number,
    ) => {
      setGradcamLoading(true)
      setGradcamError(null)
      try {
        const res = await generateGradCAM(b64, model, target)
        if (requestSeqRef.current !== seq) return
        setHeatmap(res.heatmap)
      } catch (err) {
        if (requestSeqRef.current !== seq) return
        setHeatmap(null)
        setGradcamError(
          err instanceof Error ? err.message : 'Grad-CAM request failed',
        )
      } finally {
        if (requestSeqRef.current === seq) {
          setGradcamLoading(false)
        }
      }
    },
    [],
  )

  const runAnalysis = useCallback(
    async (b64: string, model: ModelName, target: number | null) => {
      const seq = ++requestSeqRef.current
      setPredictLoading(true)
      setPredictError(null)
      setGradcamLoading(true)
      setGradcamError(null)

      const t0 = performance.now()
      const predictPromise = predictScan(b64, model)
        .then((res) => {
          if (requestSeqRef.current !== seq) return
          setPrediction(res)
          setLatencyMs(Math.round(performance.now() - t0))
        })
        .catch((err) => {
          if (requestSeqRef.current !== seq) return
          setPrediction(null)
          setLatencyMs(null)
          setPredictError(
            err instanceof Error ? err.message : 'Prediction request failed',
          )
        })
        .finally(() => {
          if (requestSeqRef.current === seq) {
            setPredictLoading(false)
          }
        })

      const gradcamPromise = runGradCAM(b64, model, target, seq)
      await Promise.all([predictPromise, gradcamPromise])
    },
    [runGradCAM],
  )

  const handleSelectFile = async (file: File) => {
    setFileError(null)
    if (!ALLOWED_TYPES.has(file.type)) {
      setFileError('Unsupported format. Use a JPEG, PNG, or WebP MRI image.')
      return
    }
    if (file.size > MAX_FILE_BYTES) {
      setFileError('File exceeds 10\u00A0MB limit.')
      return
    }
    try {
      const { base64, previewUrl: url } = await fileToBase64(file)
      setImageBase64(base64)
      setPreviewUrl(url)
      setActiveSampleId(null)
      setActiveFileName(file.name)
      void runAnalysis(base64, selectedModel, targetClass)
    } catch (err) {
      setFileError(err instanceof Error ? err.message : 'Could not load image')
    }
  }

  const handleSelectSample = async (sample: SampleScan) => {
    setFileError(null)
    try {
      const { base64, previewUrl: url } = await urlToBase64(sample.path)
      setImageBase64(base64)
      setPreviewUrl(url)
      setActiveSampleId(sample.id)
      setActiveFileName(`${sample.id}.jpg`)
      void runAnalysis(base64, selectedModel, targetClass)
    } catch (err) {
      setFileError(
        err instanceof Error ? err.message : 'Could not load sample slice',
      )
    }
  }

  const handleSelectModel = (model: ModelName) => {
    setSelectedModel(model)
    if (imageBase64) {
      void runAnalysis(imageBase64, model, targetClass)
    }
  }

  const handleTargetClassChange = (nextTarget: number | null) => {
    setTargetClass(nextTarget)
    if (imageBase64) {
      const seq = ++requestSeqRef.current
      void runGradCAM(imageBase64, selectedModel, nextTarget, seq)
    }
  }

  return (
    <div className="shell">
      <a href="#main-content" className="skip-link">
        Skip to main content
      </a>
      <TopBar
        health={health}
        healthError={healthError}
        checkingHealth={checkingHealth}
        selectedModel={selectedModel}
        isBusy={predictLoading || gradcamLoading}
        onSelectModel={handleSelectModel}
        onRetryHealth={() => void checkHealth()}
      />

      <main id="main-content" className="instrument-surface">
        <GradCAMViewer
          previewUrl={previewUrl}
          heatmap={heatmap}
          loading={gradcamLoading}
          error={gradcamError}
          mode={viewMode}
          opacity={opacity}
          targetClass={targetClass}
          onModeChange={setViewMode}
          onOpacityChange={setOpacity}
          onTargetClassChange={handleTargetClassChange}
          onRetry={() => {
            if (imageBase64) {
              const seq = ++requestSeqRef.current
              void runGradCAM(imageBase64, selectedModel, targetClass, seq)
            }
          }}
        />

        <div className="surface-stack">
          <PredictionPanel
            hasImage={Boolean(previewUrl)}
            selectedModel={selectedModel}
            prediction={prediction}
            latencyMs={latencyMs}
            loading={predictLoading}
            error={predictError}
            onRetry={() => {
              if (imageBase64) {
                void runAnalysis(imageBase64, selectedModel, targetClass)
              }
            }}
          />

          <ScanInputPanel
            activeSampleId={activeSampleId}
            activeFileName={activeFileName}
            fileError={fileError}
            isBusy={predictLoading || gradcamLoading}
            onSelectFile={(f) => void handleSelectFile(f)}
            onSelectSample={(s) => void handleSelectSample(s)}
          />
        </div>
      </main>
    </div>
  )
}

export default App
