function LiveMetrics({ metrics }) {
  const cards = [
    ['Recording time', `${(metrics.recordingTimeMs / 1000).toFixed(2)}s`],
    ['Right eye state', metrics.categoryRight],
    ['Left eye state', metrics.categoryLeft],
    ['Right gaze', `${metrics.pointOfRegardRightX}, ${metrics.pointOfRegardRightY}`],
    ['Left gaze', `${metrics.pointOfRegardLeftX}, ${metrics.pointOfRegardLeftY}`],
    ['Tracking', `${metrics.trackingRatio.toFixed(2)}%`],
  ]

  return (
    <section className="metrics metrics-side">
      <h2>Live Biomarkers</h2>
      <div className="metrics-grid">
        {cards.map(([label, value]) => (
          <div className="metric-card" key={label}>
            <span className="metric-label">{label}</span>
            <span className="metric-value">{value}</span>
          </div>
        ))}
      </div>
    </section>
  )
}

export default LiveMetrics
