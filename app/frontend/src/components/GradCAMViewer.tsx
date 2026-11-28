import { useEffect, useRef } from 'react'
import { CLASS_NAMES } from '../lib/api'

export type ViewerMode = 'overlay' | 'original' | 'split'

interface GradCAMViewerProps {
  previewUrl: string | null
  heatmap: number[][] | null
  loading: boolean
  error: string | null
  mode: ViewerMode
  opacity: number
  targetClass: number | null
  onModeChange: (mode: ViewerMode) => void
  onOpacityChange: (opacity: number) => void
  onTargetClassChange: (targetClass: number | null) => void
  onRetry: () => void
}

/** Map a normalized [0, 1] activation to a Jet-style RGBA tuple. */
function jetColor(value: number): [number, number, number, number] {
  const v = Math.max(0, Math.min(1, value))
  const r = Math.max(0, Math.min(1, 1.5 - Math.abs(4 * v - 3)))
  const g = Math.max(0, Math.min(1, 1.5 - Math.abs(4 * v - 2)))
  const b = Math.max(0, Math.min(1, 1.5 - Math.abs(4 * v - 1)))
  return [Math.round(r * 255), Math.round(g * 255), Math.round(b * 255), 255]
}

function HeatmapCanvas({
  heatmap,
  opacity,
}: {
  heatmap: number[][]
  opacity: number
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas || heatmap.length === 0 || heatmap[0].length === 0) return

    const height = heatmap.length
    const width = heatmap[0].length
    canvas.width = width
    canvas.height = height

    const ctx = canvas.getContext('2d')
    if (!ctx) return

    const imgData = ctx.createImageData(width, height)
    const data = imgData.data

    for (let y = 0; y < height; y++) {
      const row = heatmap[y]
      for (let x = 0; x < width; x++) {
        const [r, g, b, a] = jetColor(row[x])
        const idx = (y * width + x) * 4
        data[idx] = r
        data[idx + 1] = g
        data[idx + 2] = b
        data[idx + 3] = a
      }
    }

    ctx.putImageData(imgData, 0, 0)
  }, [heatmap])

  return (
    <canvas
      ref={canvasRef}
      className="viewer-canvas"
      style={{ opacity }}
      aria-label="Grad-CAM activation heatmap overlay"
    />
  )
}

export function GradCAMViewer({
  previewUrl,
  heatmap,
  loading,
  error,
  mode,
  opacity,
  targetClass,
  onModeChange,
  onOpacityChange,
  onTargetClassChange,
  onRetry,
}: GradCAMViewerProps) {
  const hasImage = Boolean(previewUrl)

  return (
    <section className="surface-pane" aria-label="Grad-CAM attribution">
      <div className="pane-head">
        <h2 className="pane-title">Grad-CAM attribution</h2>
        <span className="label measured">
          {heatmap ? `${heatmap[0]?.length ?? 0}×${heatmap.length}` : '—'}
        </span>
      </div>

      {!hasImage && (
        <div className="state-box">
          <p className="state-box__title">No MRI slice selected</p>
          <p className="state-box__desc">
            Upload an axial brain MRI scan or pick an OASIS sample to inspect
            spatial attribution.
          </p>
        </div>
      )}

      {hasImage && (
        <>
          <div className="viewer-well">
            {mode === 'split' ? (
              <div className="viewer-frame--split">
                <div className="viewer-pane">
                  <img
                    src={previewUrl!}
                    alt="Original axial brain MRI slice"
                    className="viewer-img"
                    width={224}
                    height={224}
                  />
                </div>
                <div className="viewer-pane">
                  <img
                    src={previewUrl!}
                    alt="Brain MRI slice with Grad-CAM overlay"
                    className="viewer-img"
                    width={224}
                    height={224}
                  />
                  {heatmap && (
                    <HeatmapCanvas heatmap={heatmap} opacity={opacity} />
                  )}
                </div>
              </div>
            ) : (
              <div className="viewer-frame">
                <img
                  src={previewUrl!}
                  alt="Axial brain MRI slice"
                  className="viewer-img"
                  width={224}
                  height={224}
                />
                {mode === 'overlay' && heatmap && (
                  <HeatmapCanvas heatmap={heatmap} opacity={opacity} />
                )}
              </div>
            )}

            <div className="viewer-strip">
              <span className="label">
                {loading
                  ? 'Computing Grad-CAM…'
                  : mode === 'original'
                    ? 'Original input'
                    : mode === 'split'
                      ? 'Original / Grad-CAM'
                      : 'Grad-CAM overlay'}
              </span>
              <span className="label measured">
                opacity {Math.round(opacity * 100)}%
              </span>
            </div>
          </div>

          {error && (
            <div className="state-box state-box--error" role="alert">
              <p className="state-box__title">Grad-CAM failed</p>
              <p className="state-box__desc">{error}</p>
              <button
                type="button"
                className="btn"
                onClick={onRetry}
                disabled={loading}
              >
                Retry Grad-CAM
              </button>
            </div>
          )}

          <div className="viewer-controls">
            <fieldset className="seg-group">
              <legend className="label">View mode</legend>
              <div className="seg-group__list">
                {(
                  [
                    { id: 'overlay', label: 'Overlay' },
                    { id: 'split', label: 'Side-by-side' },
                    { id: 'original', label: 'Original' },
                  ] as const
                ).map((option) => (
                  <div key={option.id} className="seg" style={{ flex: '1 1 0' }}>
                    <input
                      type="radio"
                      name="view-mode"
                      id={`view-${option.id}`}
                      checked={mode === option.id}
                      onChange={() => onModeChange(option.id)}
                    />
                    <label htmlFor={`view-${option.id}`}>{option.label}</label>
                  </div>
                ))}
              </div>
            </fieldset>

            <div className="control-field">
              <div className="control-field__head">
                <label htmlFor="gradcam-opacity" className="label">
                  Heatmap opacity
                </label>
                <span className="label measured">
                  {Math.round(opacity * 100)}%
                </span>
              </div>
              <input
                id="gradcam-opacity"
                type="range"
                min={0}
                max={100}
                value={Math.round(opacity * 100)}
                disabled={mode === 'original'}
                className="range-input"
                onChange={(e) => onOpacityChange(Number(e.target.value) / 100)}
              />
            </div>
          </div>

          <div className="control-field">
            <label htmlFor="target-class" className="label">
              Target class for attribution
            </label>
            <select
              id="target-class"
              className="select-input"
              value={targetClass === null ? 'auto' : String(targetClass)}
              disabled={loading}
              onChange={(e) => {
                const val = e.target.value
                onTargetClassChange(val === 'auto' ? null : Number(val))
              }}
            >
              <option value="auto">Predicted class (automatic)</option>
              {CLASS_NAMES.map((name, index) => (
                <option key={name} value={String(index)}>
                  {name}
                </option>
              ))}
            </select>
          </div>

          <div className="colorbar" aria-hidden="true">
            <div className="colorbar__ramp" />
            <div className="colorbar__labels measured">
              <span>0.00 low</span>
              <span>0.50</span>
              <span>1.00 high</span>
            </div>
          </div>
        </>
      )}
    </section>
  )
}
