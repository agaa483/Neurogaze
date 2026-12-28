import { clamp, mean } from './math.js'

export const calibrationPoints = [
  { x: 0.5, y: 0.5, label: 'center' },
  { x: 0.2, y: 0.2, label: 'top-left' },
  { x: 0.8, y: 0.2, label: 'top-right' },
  { x: 0.2, y: 0.8, label: 'bottom-left' },
  { x: 0.8, y: 0.8, label: 'bottom-right' },
]

export const FRAMES_PER_CAL_POINT = 45

export const defaultCalibrationModel = () => ({
  scaleX: 1,
  offsetX: 0,
  scaleY: 1,
  offsetY: 0,
})

const computeAxisMapping = (measuredValues, targetValues) => {
  const meanMeasured = mean(measuredValues)
  const meanTarget = mean(targetValues)
  const variance =
    measuredValues.reduce(
      (acc, value) => acc + (value - meanMeasured) * (value - meanMeasured),
      0
    ) || 0

  if (variance < 1e-6) {
    return { scale: 1, offset: meanTarget - meanMeasured }
  }

  const covariance = measuredValues.reduce(
    (acc, value, index) =>
      acc + (value - meanMeasured) * (targetValues[index] - meanTarget),
    0
  )

  const scale = covariance / variance
  const offset = meanTarget - scale * meanMeasured
  return { scale, offset }
}

export const computeLinearMapping = (pairs) => {
  if (!pairs.length) {
    return defaultCalibrationModel()
  }
  const measuredX = pairs.map((pair) => pair.measured.x)
  const targetX = pairs.map((pair) => pair.target.x)
  const measuredY = pairs.map((pair) => pair.measured.y)
  const targetY = pairs.map((pair) => pair.target.y)

  const mapX = computeAxisMapping(measuredX, targetX)
  const mapY = computeAxisMapping(measuredY, targetY)

  return {
    scaleX: mapX.scale,
    offsetX: mapX.offset,
    scaleY: mapY.scale,
    offsetY: mapY.offset,
  }
}

export const applyCalibration = (model, point) => {
  if (!point || !model) {
    return point ?? null
  }
  // Check if model is valid (has been calibrated, not just default)
  const isDefaultModel = model.scaleX === 1 && model.offsetX === 0 && model.scaleY === 1 && model.offsetY === 0
  if (isDefaultModel) {
    // Return uncalibrated point if using default model
    return point
  }
  return {
    x: clamp(model.scaleX * point.x + model.offsetX, 0, 1),
    y: clamp(model.scaleY * point.y + model.offsetY, 0, 1),
  }
}

export const averagePoint = (samples, key) => {
  const valid = samples
    .map((sample) => sample[key])
    .filter((samplePoint) => !!samplePoint)
  if (!valid.length) {
    return null
  }
  const accumulator = valid.reduce(
    (acc, point) => ({
      x: acc.x + point.x,
      y: acc.y + point.y,
    }),
    { x: 0, y: 0 }
  )
  return {
    x: accumulator.x / valid.length,
    y: accumulator.y / valid.length,
  }
}
