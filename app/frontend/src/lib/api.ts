export const CLASS_NAMES = [
  'Mild Dementia',
  'Moderate Dementia',
  'Non Demented',
  'Very mild Dementia',
] as const

export type ModelName = 'custom_cnn' | 'resnet50' | 'efficientnet_b0'

export interface ModelOption {
  id: ModelName
  label: string
  detail: string
}

export const MODEL_OPTIONS: ModelOption[] = [
  { id: 'custom_cnn', label: 'Custom CNN', detail: '3-block convolutional' },
  { id: 'resnet50', label: 'ResNet50', detail: 'Residual backbone' },
  { id: 'efficientnet_b0', label: 'EfficientNet-B0', detail: 'Compound-scaled' },
]

export interface SampleScan {
  id: string
  label: string
  path: string
}

export const SAMPLE_SCANS: SampleScan[] = [
  { id: 'non-demented', label: 'Non Demented', path: '/samples/non-demented.jpg' },
  { id: 'very-mild', label: 'Very Mild', path: '/samples/very-mild.jpg' },
  { id: 'mild', label: 'Mild', path: '/samples/mild.jpg' },
  { id: 'moderate', label: 'Moderate', path: '/samples/moderate.jpg' },
]

export interface HealthResponse {
  status: string
  models_loaded: string[]
  device: string
}

export interface PredictionResponse {
  predicted_class: string
  confidence: number
  probabilities: Record<string, number>
}

export interface GradCAMResponse {
  heatmap: number[][]
  predicted_class: string
  confidence: number
}

const API_BASE =
  (import.meta.env.VITE_API_URL as string | undefined)?.replace(/\/$/, '') ||
  'http://localhost:8000'

async function requestJson<T>(
  path: string,
  init?: RequestInit,
): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      'Content-Type': 'application/json',
      ...(init?.headers ?? {}),
    },
  })

  if (!response.ok) {
    let detail = `Request failed (${response.status})`
    try {
      const body = (await response.json()) as { detail?: string; error?: string }
      if (body.detail) detail = body.detail
      else if (body.error) detail = body.error
    } catch {
      // Keep status message when response body is not JSON
    }
    throw new Error(detail)
  }

  return (await response.json()) as T
}

export function getHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>('/health')
}

export function predictScan(
  imageBase64: string,
  modelName: ModelName,
): Promise<PredictionResponse> {
  return requestJson<PredictionResponse>('/predict', {
    method: 'POST',
    body: JSON.stringify({
      image: imageBase64,
      model_name: modelName,
    }),
  })
}

export function generateGradCAM(
  imageBase64: string,
  modelName: ModelName,
  targetClass: number | null = null,
): Promise<GradCAMResponse> {
  return requestJson<GradCAMResponse>('/gradcam', {
    method: 'POST',
    body: JSON.stringify({
      image: imageBase64,
      model_name: modelName,
      target_class: targetClass,
    }),
  })
}

export function fileToBase64(file: File): Promise<{ base64: string; previewUrl: string }> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => {
      const dataUrl = reader.result
      if (typeof dataUrl !== 'string') {
        reject(new Error('Could not read file as data URL'))
        return
      }
      const commaIdx = dataUrl.indexOf(',')
      const base64 = commaIdx >= 0 ? dataUrl.slice(commaIdx + 1) : dataUrl
      resolve({ base64, previewUrl: dataUrl })
    }
    reader.onerror = () => reject(new Error('Failed to read image file'))
    reader.readAsDataURL(file)
  })
}

export async function urlToBase64(
  url: string,
): Promise<{ base64: string; previewUrl: string }> {
  const response = await fetch(url)
  if (!response.ok) {
    throw new Error(`Failed to load sample scan (${response.status})`)
  }
  const blob = await response.blob()
  const file = new File([blob], 'sample.jpg', { type: blob.type || 'image/jpeg' })
  return fileToBase64(file)
}
