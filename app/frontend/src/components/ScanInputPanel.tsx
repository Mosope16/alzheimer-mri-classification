import { useRef, useState } from 'react'
import { SAMPLE_SCANS, type SampleScan } from '../lib/api'

interface ScanInputPanelProps {
  activeSampleId: string | null
  activeFileName: string | null
  fileError: string | null
  isBusy: boolean
  onSelectFile: (file: File) => void
  onSelectSample: (sample: SampleScan) => void
}

export function ScanInputPanel({
  activeSampleId,
  activeFileName,
  fileError,
  isBusy,
  onSelectFile,
  onSelectSample,
}: ScanInputPanelProps) {
  const inputRef = useRef<HTMLInputElement>(null)
  const [dragActive, setDragActive] = useState(false)

  const handleFiles = (files: FileList | null) => {
    if (!files || files.length === 0) return
    onSelectFile(files[0])
  }

  return (
    <section className="surface-pane" aria-label="MRI slice input">
      <div className="pane-head">
        <h2 className="pane-title">MRI slice</h2>
        {activeFileName && (
          <span className="label measured truncate" title={activeFileName}>
            {activeFileName}
          </span>
        )}
      </div>

      <button
        type="button"
        aria-label="Upload brain MRI image"
        className={`dropzone${dragActive ? ' dropzone--active' : ''}`}
        onClick={() => inputRef.current?.click()}
        onDragOver={(e) => {
          e.preventDefault()
          setDragActive(true)
        }}
        onDragLeave={() => setDragActive(false)}
        onDrop={(e) => {
          e.preventDefault()
          setDragActive(false)
          handleFiles(e.dataTransfer.files)
        }}
      >
        <span>Drop or browse MRI slice</span>
      </button>
      <p className="dropzone__hint">JPEG, PNG, or WebP · resized to 224×224</p>

      <input
        ref={inputRef}
        type="file"
        name="mri-file"
        aria-label="Brain MRI image file"
        accept="image/jpeg,image/png,image/webp"
        className="dropzone__input"
        onChange={(e) => {
          handleFiles(e.target.files)
          e.target.value = ''
        }}
      />

      {fileError && (
        <p className="inline-error" role="alert">
          {fileError}
        </p>
      )}

      <div className="control-field">
        <span className="label">OASIS sample slices</span>
        <div className="samples-grid">
          {SAMPLE_SCANS.map((sample) => (
            <button
              key={sample.id}
              type="button"
              className={`sample-btn${
                activeSampleId === sample.id ? ' sample-btn--selected' : ''
              }`}
              onClick={() => onSelectSample(sample)}
              disabled={isBusy}
            >
              <img
                src={sample.path}
                alt=""
                className="sample-btn__thumb"
                width={32}
                height={32}
              />
              <span>{sample.label}</span>
            </button>
          ))}
        </div>
      </div>
    </section>
  )
}
