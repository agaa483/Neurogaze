import { MAX_AGE, MIN_AGE } from '../lib/participant.js'
import PredictionResult from './PredictionResult.jsx'

function AssessmentPanel({ assessment, isCalibrated, isParticipantValid }) {
  const { status, timeLeftMs, samplesCaptured, prediction, summary, start, reset } =
    assessment
  const isRunning = status === 'running'
  const secondsLeft = Math.ceil(timeLeftMs / 1000)

  return (
    <section className="assessment-runner">
      <div className="assessment-header">
        <h2>30-Second Data Capture</h2>
        <p>
          Collects calibrated gaze samples for 30 seconds and analyzes them using the ASD
          prediction model.
        </p>
      </div>
      <div className="assessment-timer">
        <span className="timer-value">{secondsLeft.toString().padStart(2, '0')}</span>
        <span className="timer-label">seconds left</span>
      </div>
      <div className="assessment-details">
        <span>Status: {status}</span>
        <span>Samples: {samplesCaptured}</span>
      </div>
      <div className="assessment-buttons">
        <button
          type="button"
          className="control-btn primary"
          onClick={start}
          disabled={isRunning || !isCalibrated || !isParticipantValid}
        >
          {isRunning ? 'Capturing…' : 'Start 30s Capture'}
        </button>
        <button
          type="button"
          className="control-btn secondary"
          onClick={reset}
          disabled={status === 'idle'}
        >
          {isRunning ? 'Cancel Capture' : 'Reset'}
        </button>
        <PredictionResult prediction={prediction} summary={summary} />
      </div>
      {!isCalibrated && (
        <p className="assessment-hint">
          Complete calibration before starting the capture run.
        </p>
      )}
      {!isParticipantValid && status === 'idle' && (
        <p className="assessment-hint">
          Please enter a valid age ({MIN_AGE}-{MAX_AGE}) and gender in the Participant
          Information section above.
        </p>
      )}
      {status === 'complete' && (
        <p className="assessment-hint success">
          Capture finished with {samplesCaptured} samples.
        </p>
      )}
    </section>
  )
}

export default AssessmentPanel
