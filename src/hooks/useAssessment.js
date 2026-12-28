import { useCallback, useEffect, useRef, useState } from 'react'
import { computeAggregatedFeatures } from '../lib/features.js'
import { requestPrediction } from '../lib/predictionApi.js'
import { requestSummary } from '../lib/summary.js'
import { ASSESSMENT_DURATION_MS, imageIndexAt } from '../lib/stimuli.js'

const idleRequest = { loading: false, result: null, error: null }

const idleAssessment = {
  status: 'idle',
  timeLeftMs: ASSESSMENT_DURATION_MS,
  samplesCaptured: 0,
  imageIndex: 0,
}

/**
 * Runs the 30-second capture, then requests a prediction and a written summary.
 */
export const useAssessment = ({ participant, onError }) => {
  // Samples arrive on camera frames, so they live in a ref instead of state
  const captureRef = useRef({ running: false, samples: [], startedAt: 0 })
  // Changes on start and reset, so late responses from an old run are ignored
  const runIdRef = useRef(0)
  const [assessment, setAssessment] = useState(idleAssessment)
  const [prediction, setPrediction] = useState(idleRequest)
  const [summary, setSummary] = useState(idleRequest)

  const clear = useCallback((running) => {
    runIdRef.current += 1
    captureRef.current = { running, samples: [], startedAt: performance.now() }
    setAssessment({ ...idleAssessment, status: running ? 'running' : 'idle' })
    setPrediction(idleRequest)
    setSummary(idleRequest)
  }, [])

  const start = useCallback(() => {
    clear(true)
    onError('')
  }, [clear, onError])

  const reset = useCallback(() => clear(false), [clear])

  const isRunning = useCallback(() => captureRef.current.running, [])

  const addSample = useCallback((sample) => {
    const capture = captureRef.current
    if (!capture.running) {
      return
    }
    const elapsed = Math.min(
      ASSESSMENT_DURATION_MS,
      performance.now() - capture.startedAt
    )
    capture.samples.push({
      ...sample,
      recordingTimeMs: Number(elapsed.toFixed(2)),
    })
    setAssessment((prev) => ({
      ...prev,
      samplesCaptured: capture.samples.length,
    }))
  }, [])

  const finish = useCallback(async () => {
    const capture = captureRef.current
    if (!capture.running) {
      return
    }
    capture.running = false
    const runId = runIdRef.current
    const isStale = () => runIdRef.current !== runId

    setAssessment((prev) => ({ ...prev, status: 'complete', timeLeftMs: 0 }))

    const features = computeAggregatedFeatures(
      capture.samples,
      participant.age,
      participant.gender
    )
    if (!features) {
      onError('No eye-tracking data was captured. Check the camera and try again.')
      return
    }

    let result
    setPrediction({ ...idleRequest, loading: true })
    try {
      result = await requestPrediction(features)
      if (isStale()) return
      setPrediction({ ...idleRequest, result })
    } catch (err) {
      if (isStale()) return
      setPrediction({ ...idleRequest, error: err.message })
      onError(`Prediction failed: ${err.message}`)
      return
    }

    setSummary({ ...idleRequest, loading: true })
    try {
      const text = await requestSummary(result, participant)
      if (!isStale()) setSummary({ ...idleRequest, result: text })
    } catch (err) {
      if (!isStale()) {
        setSummary({
          ...idleRequest,
          error: err.message || 'Failed to generate summary',
        })
      }
    }
  }, [participant, onError])

  // Countdown and image changes
  useEffect(() => {
    if (assessment.status !== 'running') {
      return undefined
    }

    let rafId = 0
    const tick = () => {
      if (!captureRef.current.running) {
        return
      }
      const elapsed = performance.now() - captureRef.current.startedAt
      if (elapsed >= ASSESSMENT_DURATION_MS) {
        finish()
        return
      }
      setAssessment((prev) => ({
        ...prev,
        timeLeftMs: ASSESSMENT_DURATION_MS - elapsed,
        imageIndex: imageIndexAt(elapsed),
      }))
      rafId = requestAnimationFrame(tick)
    }

    rafId = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(rafId)
  }, [assessment.status, finish])

  return { ...assessment, prediction, summary, start, reset, isRunning, addSample }
}
