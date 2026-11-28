import { CLASS_NAMES, type ModelName, type PredictionResponse } from '../lib/api'

interface PredictionPanelProps {
  hasImage: boolean
  selectedModel: ModelName
  prediction: PredictionResponse | null
  latencyMs: number | null
  loading: boolean
  error: string | null
  onRetry: () => void
}

export function PredictionPanel({
  hasImage,
  selectedModel,
  prediction,
  latencyMs,
  loading,
  error,
  onRetry,
}: PredictionPanelProps) {
  return (
    <section
      className="surface-pane"
      aria-label="Classification result"
      aria-live="polite"
    >
      <div className="pane-head">
        <h2 className="pane-title">Classification</h2>
        <span className="label measured">{selectedModel}</span>
      </div>

      {!hasImage && (
        <div className="state-box">
          <p className="state-box__title">Awaiting scan</p>
          <p className="state-box__desc">
            Class probabilities and confidence will appear here once a slice is
            submitted for inference.
          </p>
        </div>
      )}

      {hasImage && loading && (
        <div className="prob-list" aria-busy="true">
          <div className="skeleton-block" style={{ height: '64px' }} />
          {CLASS_NAMES.map((name) => (
            <div
              key={name}
              className="skeleton-block"
              style={{ height: '28px' }}
            />
          ))}
        </div>
      )}

      {hasImage && !loading && error && (
        <div className="state-box state-box--error" role="alert">
          <p className="state-box__title">Inference failed</p>
          <p className="state-box__desc">{error}</p>
          <button type="button" className="btn btn--primary" onClick={onRetry}>
            Retry inference
          </button>
        </div>
      )}

      {hasImage && !loading && !error && prediction && (
        <>
          <div className="reading-block">
            <span className="label">Predicted stage</span>
            <div className="reading-row">
              <p className="reading-class">{prediction.predicted_class}</p>
              <span className="reading-value">
                {(prediction.confidence * 100).toFixed(1)}%
              </span>
            </div>
            {latencyMs !== null && (
              <span className="label measured">{latencyMs} ms</span>
            )}
          </div>

          <div className="control-field">
            <span className="label">Class probabilities</span>
            <ul className="prob-list">
              {CLASS_NAMES.map((className) => {
                const prob = prediction.probabilities[className] ?? 0
                const pct = Math.max(0, Math.min(100, prob * 100))
                const isPredicted = prediction.predicted_class === className
                return (
                  <li key={className} className="prob-row">
                    <div className="prob-row__meta">
                      <span
                        className={`prob-row__name${
                          isPredicted ? ' prob-row__name--active' : ''
                        }`}
                      >
                        {className}
                      </span>
                      <span className="label measured">{pct.toFixed(2)}%</span>
                    </div>
                    <div className="prob-bar" aria-hidden="true">
                      <div
                        className={`prob-bar__fill${
                          isPredicted ? ' prob-bar__fill--active' : ''
                        }`}
                        style={{
                          transform: `scaleX(${Math.max(0, Math.min(1, prob))})`,
                        }}
                      />
                    </div>
                  </li>
                )
              })}
            </ul>
          </div>
        </>
      )}
    </section>
  )
}
