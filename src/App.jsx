import { useRef, useState } from 'react'
import './App.css'
import AssessmentPanel from './components/AssessmentPanel.jsx'
import CalibrationPanel from './components/CalibrationPanel.jsx'
import LiveMetrics from './components/LiveMetrics.jsx'
import ParticipantForm from './components/ParticipantForm.jsx'
import Viewer from './components/Viewer.jsx'
import { useAssessment } from './hooks/useAssessment.js'
import { useCalibration } from './hooks/useCalibration.js'
import { isCameraSupported, useEyeTracker } from './hooks/useEyeTracker.js'
import { calibrationPoints } from './lib/calibration.js'
import { isValidAge } from './lib/participant.js'

function App() {
  const videoRef = useRef(null)
  const canvasRef = useRef(null)
  const [error, setError] = useState('')
  const [participant, setParticipant] = useState({ age: '', gender: '' })

  const calibration = useCalibration()
  const assessment = useAssessment({ participant, onError: setError })
  const { status, metrics } = useEyeTracker({
    videoRef,
    canvasRef,
    isCapturing: assessment.isRunning,
    onFrame: calibration.addFrame,
    onSample: assessment.addSample,
    correctGaze: calibration.correct,
    onError: setError,
  })

  const isCapturing = assessment.status === 'running'

  return (
    <div className="app">
      <header className="header">
        <h1>NeuroGaze</h1>
        <p>
          Webcam eye tracking for early autism screening. Grant camera access to begin.
        </p>
      </header>

      <ParticipantForm
        participant={participant}
        onChange={setParticipant}
        disabled={isCapturing}
        showHints={assessment.status === 'idle'}
      />

      <CalibrationPanel
        calibration={calibration}
        disabled={!isCameraSupported || isCapturing}
      />

      <div className="viewer-metrics-container">
        <LiveMetrics metrics={metrics} />
        <Viewer
          videoRef={videoRef}
          canvasRef={canvasRef}
          status={status}
          calibrationTarget={
            calibration.status === 'running'
              ? calibrationPoints[calibration.pointIndex]
              : null
          }
          imageIndex={isCapturing ? assessment.imageIndex : null}
        />
      </div>

      <AssessmentPanel
        assessment={assessment}
        isCalibrated={calibration.status === 'complete'}
        isParticipantValid={isValidAge(participant.age) && !!participant.gender}
      />

      {error && (
        <div className="error-message">
          <strong>Heads up:</strong> {error}
        </div>
      )}

      <footer className="footer">
        <p>
          Tip: Make sure you have good lighting and keep your face within the frame for
          best results.
        </p>
      </footer>
    </div>
  )
}

export default App
