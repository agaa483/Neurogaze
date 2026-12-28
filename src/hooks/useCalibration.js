import { useCallback, useRef, useState } from 'react'
import {
  FRAMES_PER_CAL_POINT,
  applyCalibration,
  averagePoint,
  calibrationPoints,
  computeLinearMapping,
  defaultCalibrationModel,
} from '../lib/calibration.js'

const initialProgress = (status) => ({ status, pointIndex: 0 })

const initialData = () => ({
  running: false,
  pointIndex: 0,
  frames: [],
  recorded: [],
  models: null,
})

const fitModel = (recorded, eye) =>
  computeLinearMapping(
    recorded
      .filter((entry) => entry[eye])
      .map((entry) => ({ measured: entry[eye], target: entry.target }))
  )

/**
 * Five-point calibration. Averages the iris position while the participant looks
 * at each target, then fits a linear mapping from iris to screen position per eye.
 */
export const useCalibration = () => {
  // Updated on every camera frame, so it lives in a ref instead of state
  const dataRef = useRef(initialData())
  const [progress, setProgress] = useState(initialProgress('idle'))

  const start = useCallback(() => {
    dataRef.current = { ...initialData(), running: true }
    setProgress(initialProgress('running'))
  }, [])

  const reset = useCallback(() => {
    dataRef.current = initialData()
    setProgress(initialProgress('idle'))
  }, [])

  const addFrame = useCallback((left, right) => {
    const data = dataRef.current
    if (!data.running || !left || !right) {
      return
    }

    data.frames.push({ left, right })
    if (data.frames.length < FRAMES_PER_CAL_POINT) {
      return
    }

    data.recorded.push({
      target: calibrationPoints[data.pointIndex],
      left: averagePoint(data.frames, 'left'),
      right: averagePoint(data.frames, 'right'),
    })
    data.frames = []
    data.pointIndex += 1

    const done = data.pointIndex >= calibrationPoints.length
    if (done) {
      data.running = false
      data.models = {
        left: fitModel(data.recorded, 'left'),
        right: fitModel(data.recorded, 'right'),
      }
    }
    setProgress({
      status: done ? 'complete' : 'running',
      pointIndex: data.pointIndex,
    })
  }, [])

  /** Map an iris position to a calibrated one. Unchanged before calibration. */
  const correct = useCallback((eye, point) => {
    const model = dataRef.current.models?.[eye] ?? defaultCalibrationModel()
    return applyCalibration(model, point)
  }, [])

  return { ...progress, start, reset, addFrame, correct }
}
