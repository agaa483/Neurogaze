import { FACEMESH_LEFT_EYE, FACEMESH_RIGHT_EYE } from '@mediapipe/face_mesh'
import { drawConnectors } from '@mediapipe/drawing_utils'
import { leftIrisIndices, rightIrisIndices } from './landmarks.js'

const EYE_OUTLINE = { color: '#14ffec', lineWidth: 1.5 }
const IRIS_COLOR = '#ff4ecd'

const drawIris = (ctx, landmarks, indices) => {
  const { width, height } = ctx.canvas
  const points = indices.map((index) => landmarks[index]).filter(Boolean)
  if (points.length !== indices.length) {
    return
  }

  const x = (points.reduce((sum, p) => sum + p.x, 0) / points.length) * width
  const y = (points.reduce((sum, p) => sum + p.y, 0) / points.length) * height
  const radius =
    points.reduce(
      (sum, p) => sum + Math.hypot(p.x * width - x, p.y * height - y),
      0
    ) / points.length

  ctx.fillStyle = IRIS_COLOR
  ctx.beginPath()
  ctx.arc(x, y, Math.max(2, radius * 0.6), 0, 2 * Math.PI)
  ctx.fill()
}

/** Draw the mirrored camera frame (optional) with the eye overlay on top. */
export const drawFrame = (ctx, { image, landmarks, showVideo }) => {
  const { canvas } = ctx
  canvas.width = image.width
  canvas.height = image.height

  ctx.save()
  ctx.clearRect(0, 0, canvas.width, canvas.height)
  ctx.scale(-1, 1)
  ctx.translate(-canvas.width, 0)

  if (showVideo) {
    ctx.drawImage(image, 0, 0, canvas.width, canvas.height)
  }
  if (landmarks) {
    drawConnectors(ctx, landmarks, FACEMESH_LEFT_EYE, EYE_OUTLINE)
    drawConnectors(ctx, landmarks, FACEMESH_RIGHT_EYE, EYE_OUTLINE)
    drawIris(ctx, landmarks, leftIrisIndices)
    drawIris(ctx, landmarks, rightIrisIndices)
  }
  ctx.restore()
}
