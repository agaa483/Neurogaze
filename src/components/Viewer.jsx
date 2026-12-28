import { ASSESSMENT_IMAGES } from '../lib/stimuli.js'

const statusLabels = {
  idle: 'Waiting for camera',
  requesting: 'Requesting camera access…',
  ready: 'Tracking eyes',
  error: 'Camera error',
  unsupported: 'Camera not supported',
}

/** Camera view with the eye overlay, calibration targets and assessment images. */
function Viewer({ videoRef, canvasRef, status, calibrationTarget, imageIndex }) {
  const image = ASSESSMENT_IMAGES[imageIndex]

  return (
    <div className="viewer">
      {image && (
        <div className="assessment-image-container">
          <img src={image.src} alt={image.name} className="assessment-image" />
        </div>
      )}
      <video
        ref={videoRef}
        className={`video ${image ? 'video-hidden' : ''}`}
        playsInline
        muted
        autoPlay
        aria-hidden
      />
      <canvas ref={canvasRef} className="overlay" />
      <span className={`status-badge status-${status}`}>{statusLabels[status]}</span>
      {calibrationTarget && (
        <div
          className="calibration-target"
          style={{
            left: `${calibrationTarget.x * 100}%`,
            top: `${calibrationTarget.y * 100}%`,
          }}
        />
      )}
      {image && (
        <div className="image-navigation">
          <div className="image-counter">
            Image {imageIndex + 1} of {ASSESSMENT_IMAGES.length}
          </div>
        </div>
      )}
    </div>
  )
}

export default Viewer
