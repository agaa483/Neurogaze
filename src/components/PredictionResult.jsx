import { API_URL } from '../lib/predictionApi.js'

const percent = (value) => `${(value * 100).toFixed(1)}%`

function Summary({ summary }) {
  if (summary.loading) {
    return (
      <div className="neuro-summary-loading">
        <p>Generating AI interpretation...</p>
      </div>
    )
  }
  if (summary.error) {
    return (
      <div className="neuro-summary-error">
        <p>
          <strong>Note:</strong> {summary.error}
        </p>
      </div>
    )
  }
  if (!summary.result) {
    return null
  }
  return (
    <div className="neuro-summary">
      <h4>AI-Generated Interpretation</h4>
      <div className="neuro-summary-content">
        {summary.result
          .split('\n')
          .filter((paragraph) => paragraph.trim())
          .map((paragraph, index) => (
            <p key={index}>{paragraph.trim()}</p>
          ))}
      </div>
    </div>
  )
}

function PredictionResult({ prediction, summary }) {
  if (prediction.loading) {
    return (
      <div className="prediction-loading">
        <p>Analyzing eye-tracking data...</p>
      </div>
    )
  }
  if (prediction.error) {
    return (
      <div className="prediction-error">
        <p>Error: {prediction.error}</p>
        <p className="error-hint">Make sure the API server is running at {API_URL}</p>
      </div>
    )
  }
  if (!prediction.result) {
    return null
  }

  const { prediction: label, probability_asd, probability_td, confidence } =
    prediction.result

  return (
    <div className="prediction-result">
      <h3>Assessment Result</h3>
      <div className="prediction-card">
        <div className="prediction-main">
          <span className="prediction-label">Prediction:</span>
          <span className={`prediction-value prediction-${label.toLowerCase()}`}>
            {label}
          </span>
        </div>
        <div className="prediction-probabilities">
          <div className="probability-item">
            <span className="probability-label">ASD Probability:</span>
            <span className="probability-value">{percent(probability_asd)}</span>
          </div>
          <div className="probability-item">
            <span className="probability-label">TD Probability:</span>
            <span className="probability-value">{percent(probability_td)}</span>
          </div>
        </div>
        <div className="prediction-confidence">
          <span className="confidence-label">Confidence:</span>
          <span className={`confidence-value confidence-${confidence.toLowerCase()}`}>
            {confidence}
          </span>
        </div>
      </div>
      <div className="prediction-disclaimer">
        <p>
          <strong>Not a diagnosis.</strong> NeuroGaze is a research prototype. Speak to a
          qualified clinician about any concerns.
        </p>
      </div>
      <Summary summary={summary} />
    </div>
  )
}

export default PredictionResult
