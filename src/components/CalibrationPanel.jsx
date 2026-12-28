import { calibrationPoints } from '../lib/calibration.js'

function CalibrationPanel({ calibration, disabled }) {
  const { status, pointIndex, start, reset } = calibration
  const total = calibrationPoints.length

  return (
    <section className="calibration-controls">
      <div className="calibration-copy">
        <h2>Calibration</h2>
        <p>
          Improve gaze accuracy by following the highlighted targets. Allow roughly 1–2
          seconds per point.
        </p>
      </div>
      <div className="calibration-actions">
        <button
          type="button"
          className="control-btn primary"
          onClick={start}
          disabled={disabled || status === 'running'}
        >
          {status === 'running' ? 'Calibrating…' : 'Start Calibration'}
        </button>
        {status === 'complete' && (
          <button
            type="button"
            className="control-btn secondary"
            onClick={reset}
            disabled={disabled}
          >
            Clear Calibration
          </button>
        )}
      </div>
      {status === 'running' && (
        <>
          <div className="calibration-progress">
            <span style={{ width: `${(pointIndex / total) * 100}%` }} />
          </div>
          <p className="calibration-message">
            Focus on the {calibrationPoints[pointIndex].label.replace('-', ' ')} target (
            {pointIndex + 1} / {total})
          </p>
        </>
      )}
      {status === 'complete' && (
        <p className="calibration-message success">
          Calibration complete. Metrics now use corrected gaze coordinates.
        </p>
      )}
    </section>
  )
}

export default CalibrationPanel
