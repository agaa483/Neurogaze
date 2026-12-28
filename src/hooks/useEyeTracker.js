import { useEffect, useState } from 'react'
import { FaceMesh } from '@mediapipe/face_mesh'
import { Camera } from '@mediapipe/camera_utils'
import { drawFrame } from '../lib/drawing.js'
import { classifyMovement, measureEyes } from '../lib/landmarks.js'

export const isCameraSupported = !!navigator.mediaDevices?.getUserMedia

const SAMPLE_INTERVAL_MS = 100

const initialMetrics = {
  recordingTimeMs: 0,
  categoryRight: 'Unknown',
  categoryLeft: 'Unknown',
  pointOfRegardRightX: 0,
  pointOfRegardRightY: 0,
  pointOfRegardLeftX: 0,
  pointOfRegardLeftY: 0,
  trackingRatio: 0,
}

const createFaceMesh = () => {
  const faceMesh = new FaceMesh({
    locateFile: (file) =>
      `https://cdn.jsdelivr.net/npm/@mediapipe/face_mesh/${file}`,
  })
  faceMesh.setOptions({
    maxNumFaces: 1,
    refineLandmarks: true,
    minDetectionConfidence: 0.5,
    minTrackingConfidence: 0.5,
  })
  return faceMesh
}

/** Distance moved per second, in normalized image units. */
const irisVelocity = (previous, current, deltaMs) =>
  previous && current
    ? (Math.hypot(current.x - previous.x, current.y - previous.y) / deltaMs) * 1000
    : 0

const toPixels = (point, image) =>
  point
    ? { x: Math.round(point.x * image.width), y: Math.round(point.y * image.height) }
    : { x: 0, y: 0 }

/**
 * Runs the webcam through MediaPipe FaceMesh, draws the overlay, and reports
 * gaze metrics about 10 times a second.
 *
 * The callbacks must be stable (useCallback): the camera restarts if they change.
 */
export const useEyeTracker = ({
  videoRef,
  canvasRef,
  isCapturing,
  onFrame,
  onSample,
  correctGaze,
  onError,
}) => {
  const [status, setStatus] = useState(isCameraSupported ? 'idle' : 'unsupported')
  const [metrics, setMetrics] = useState(initialMetrics)

  useEffect(() => {
    if (!isCameraSupported) {
      onError('This browser does not expose the required camera APIs.')
      return undefined
    }

    const video = videoRef.current
    const canvas = canvasRef.current
    const ctx = canvas.getContext('2d')

    let isActive = true
    let camera = null
    let faceMesh
    try {
      faceMesh = createFaceMesh()
    } catch (err) {
      console.error('Unable to initialize MediaPipe FaceMesh', err)
      onError(err.message || 'Unable to initialize the eye tracking model.')
      setStatus('error')
      return undefined
    }

    const startTime = Date.now()
    let framesTotal = 0
    let framesTracked = 0
    let lastSampleAt = 0
    let previous = null

    faceMesh.onResults(({ image, multiFaceLandmarks }) => {
      if (!isActive || !image) {
        return
      }

      const landmarks = multiFaceLandmarks?.[0]
      // The images cover the video during a capture, so only draw the eyes then
      drawFrame(ctx, { image, landmarks, showVideo: !isCapturing() })

      framesTotal += 1
      if (!landmarks) {
        return
      }
      framesTracked += 1

      const { left, right } = measureEyes(landmarks)
      onFrame(left.iris, right.iris)

      const now = performance.now()
      if (now - lastSampleAt <= SAMPLE_INTERVAL_MS) {
        return
      }
      lastSampleAt = now

      const timestamp = Date.now()
      const deltaMs = previous ? Math.max(1, timestamp - previous.timestamp) : 1
      const gazeLeft = toPixels(correctGaze('left', left.iris), image)
      const gazeRight = toPixels(correctGaze('right', right.iris), image)

      const sample = {
        recordingTimeMs: timestamp - startTime,
        categoryRight: classifyMovement(
          irisVelocity(previous?.right, right.iris, deltaMs),
          right.openness
        ),
        categoryLeft: classifyMovement(
          irisVelocity(previous?.left, left.iris, deltaMs),
          left.openness
        ),
        pointOfRegardRightX: gazeRight.x,
        pointOfRegardRightY: gazeRight.y,
        pointOfRegardLeftX: gazeLeft.x,
        pointOfRegardLeftY: gazeLeft.y,
        trackingRatio: Number(((framesTracked / framesTotal) * 100).toFixed(2)),
      }
      previous = { left: left.iris, right: right.iris, timestamp }

      onSample(sample)
      setMetrics(sample)
    })

    const startCamera = async () => {
      setStatus('requesting')
      try {
        camera = new Camera(video, {
          onFrame: async () => {
            if (isActive) {
              await faceMesh.send({ image: video })
            }
          },
          width: 640,
          height: 480,
        })
        await camera.start()
        if (isActive) setStatus('ready')
      } catch (err) {
        if (!isActive) {
          return
        }
        onError(err instanceof Error ? err.message : 'Unable to connect to the camera.')
        setStatus('error')
      }
    }

    startCamera()

    return () => {
      isActive = false
      faceMesh.close()
      camera?.stop()
      video.srcObject?.getTracks?.().forEach((track) => track.stop())
      video.srcObject = null
      ctx.clearRect(0, 0, canvas.width, canvas.height)
    }
  }, [videoRef, canvasRef, isCapturing, onFrame, onSample, correctGaze, onError])

  return { status, metrics }
}
