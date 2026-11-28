import { MODEL_OPTIONS, type HealthResponse, type ModelName } from '../lib/api'

interface TopBarProps {
  health: HealthResponse | null
  healthError: string | null
  checkingHealth: boolean
  selectedModel: ModelName
  isBusy: boolean
  onSelectModel: (model: ModelName) => void
  onRetryHealth: () => void
}

export function TopBar({
  health,
  healthError,
  checkingHealth,
  selectedModel,
  isBusy,
  onSelectModel,
  onRetryHealth,
}: TopBarProps) {
  const availableModels = health ? health.models_loaded : null

  return (
    <header className="topbar">
      <div className="topbar__title-group">
        <h1 className="topbar__title">Alzheimer’s MRI Classification</h1>
        <p className="topbar__subtitle">
          Subject-split axial slice inference and Grad-CAM attribution
        </p>
      </div>

      <div className="topbar__controls">
        <fieldset className="seg-group" aria-label="Model architecture">
          <div className="seg-group__list">
            {MODEL_OPTIONS.map((model) => {
              const isLoaded =
                availableModels === null || availableModels.includes(model.id)
              return (
                <div key={model.id} className="seg">
                  <input
                    type="radio"
                    name="model-select"
                    id={`model-${model.id}`}
                    value={model.id}
                    checked={selectedModel === model.id}
                    disabled={!isLoaded || isBusy}
                    onChange={() => onSelectModel(model.id)}
                  />
                  <label htmlFor={`model-${model.id}`}>
                    <span>{model.label}</span>
                  </label>
                </div>
              )
            })}
          </div>
        </fieldset>

        <div aria-live="polite">
          {checkingHealth && !health && !healthError && (
            <div className="status-chip">
              <span>API</span>
              <span className="measured">checking</span>
            </div>
          )}

          {health && (
            <div className="status-chip">
              <span>API</span>
              <span className="measured">
                {health.models_loaded.length} models · {health.device}
              </span>
            </div>
          )}

          {healthError && (
            <div className="status-chip status-chip--error">
              <span>API offline</span>
              <button
                type="button"
                className="btn btn--compact"
                onClick={onRetryHealth}
                disabled={checkingHealth}
              >
                {checkingHealth ? 'Checking…' : 'Retry'}
              </button>
            </div>
          )}
        </div>
      </div>
    </header>
  )
}
