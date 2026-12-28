import { clamp } from './math.js'

// MediaPipe FaceMesh landmark indices
export const leftIrisIndices = [468, 469, 470, 471]
export const rightIrisIndices = [473, 474, 475, 476]

const leftEyeTopIndices = [159, 160]
const leftEyeBottomIndices = [145, 144]
const leftEyeInnerCorner = 133
const leftEyeOuterCorner = 33

const rightEyeTopIndices = [386, 387]
const rightEyeBottomIndices = [374, 380]
const rightEyeInnerCorner = 362
const rightEyeOuterCorner = 263

const BLINK_THRESHOLD = 0.18
// Normalized image units per second
const FIXATION_VELOCITY_THRESHOLD = 0.015

export const classifyMovement = (velocity, openness) => {
  if (openness < BLINK_THRESHOLD) {
    return 'Blink'
  }
  if (velocity < FIXATION_VELOCITY_THRESHOLD) {
    return 'Fixation'
  }
  return 'Saccade'
}

const getAverageLandmark = (landmarks, indices) => {
  const points = indices
    .map((index) => landmarks[index])
    .filter((point) => point)

  if (!points.length) {
    return null
  }

  const sum = points.reduce(
    (acc, point) => ({
      x: acc.x + point.x,
      y: acc.y + point.y,
      z: acc.z + (point.z ?? 0),
    }),
    { x: 0, y: 0, z: 0 }
  )

  return {
    x: sum.x / points.length,
    y: sum.y / points.length,
    z: sum.z / points.length,
  }
}

const getDistance = (a, b) => {
  if (!a || !b) {
    return 0
  }
  return Math.hypot(a.x - b.x, a.y - b.y)
}

/** Iris position and eye openness (height / width, 0 to 1) for one eye. */
const measureEye = (landmarks, { iris, top, bottom, inner, outer }) => {
  const width = getDistance(landmarks[inner], landmarks[outer])
  const height = getDistance(
    getAverageLandmark(landmarks, top),
    getAverageLandmark(landmarks, bottom)
  )
  return {
    iris: getAverageLandmark(landmarks, iris),
    openness: width > 0 ? clamp(height / width, 0, 1) : 0,
  }
}

export const measureEyes = (landmarks) => ({
  left: measureEye(landmarks, {
    iris: leftIrisIndices,
    top: leftEyeTopIndices,
    bottom: leftEyeBottomIndices,
    inner: leftEyeInnerCorner,
    outer: leftEyeOuterCorner,
  }),
  right: measureEye(landmarks, {
    iris: rightIrisIndices,
    top: rightEyeTopIndices,
    bottom: rightEyeBottomIndices,
    inner: rightEyeInnerCorner,
    outer: rightEyeOuterCorner,
  }),
})
