import { computeStats } from './math.js'

/**
 * Summarise gaze samples as the 58 numeric features the prediction API expects.
 * See docs/prediction-api.md for what each one means.
 */
export const computeAggregatedFeatures = (samples, age, gender) => {
  if (!samples || samples.length === 0) {
    return null
  }

  // Extract arrays for each metric
  const trackingRatios = samples.map(s => s.trackingRatio).filter(v => v != null)
  const porRightX = samples.map(s => s.pointOfRegardRightX).filter(v => v != null)
  const porRightY = samples.map(s => s.pointOfRegardRightY).filter(v => v != null)
  const porLeftX = samples.map(s => s.pointOfRegardLeftX).filter(v => v != null)
  const recordingTimes = samples.map(s => s.recordingTimeMs).filter(v => v != null)

  // Compute gaze velocities and movements
  const gazeVelocitiesRight = []
  const gazeVelocitiesLeft = []
  const gazeHorizontalRight = []
  const gazeVerticalRight = []
  const gazeHorizontalLeft = []
  const gazeVerticalLeft = []
  const fixDurations = []

  for (let i = 1; i < samples.length; i++) {
    const prev = samples[i - 1]
    const curr = samples[i]
    const dt = (curr.recordingTimeMs - prev.recordingTimeMs) / 1000

    if (dt > 0) {
      // Right eye velocity
      const dxRight = curr.pointOfRegardRightX - prev.pointOfRegardRightX
      const dyRight = curr.pointOfRegardRightY - prev.pointOfRegardRightY
      const velocityRight = Math.hypot(dxRight, dyRight) / dt
      gazeVelocitiesRight.push(velocityRight)
      gazeHorizontalRight.push(dxRight / dt)
      gazeVerticalRight.push(dyRight / dt)

      // Left eye velocity
      const dxLeft = curr.pointOfRegardLeftX - prev.pointOfRegardLeftX
      const dyLeft = curr.pointOfRegardLeftY - prev.pointOfRegardLeftY
      const velocityLeft = Math.hypot(dxLeft, dyLeft) / dt
      gazeVelocitiesLeft.push(velocityLeft)
      gazeHorizontalLeft.push(dxLeft / dt)
      gazeVerticalLeft.push(dyLeft / dt)

      // Fixation duration (time spent in fixation)
      if (curr.categoryRight === 'Fixation' && prev.categoryRight === 'Fixation') {
        fixDurations.push(dt)
      }
    }
  }

  // Count eye movement categories (split into 4 time segments)
  const segmentSize = Math.ceil(samples.length / 4)
  const blinkCounts = [0, 0, 0, 0]
  const fixCounts = [0, 0, 0, 0]
  const sacCounts = [0, 0, 0, 0]

  samples.forEach((sample, idx) => {
    const segment = Math.min(3, Math.floor(idx / segmentSize))
    if (sample.categoryRight === 'Blink' || sample.categoryLeft === 'Blink') blinkCounts[segment]++
    if (sample.categoryRight === 'Fixation' || sample.categoryLeft === 'Fixation') fixCounts[segment]++
    if (sample.categoryRight === 'Saccade' || sample.categoryLeft === 'Saccade') sacCounts[segment]++
  })

  // Compute statistics
  const trackingStats = computeStats(trackingRatios)
  const porRightXStats = computeStats(porRightX)
  const porRightYStats = computeStats(porRightY)
  const porLeftXStats = computeStats(porLeftX)
  const recordingTimeStats = {
    count: recordingTimes.length,
    min: recordingTimes.length > 0 ? Math.min(...recordingTimes) : 0,
    max: recordingTimes.length > 0 ? Math.max(...recordingTimes) : 0,
  }

  const gazeHorizontalRightStats = computeStats(gazeHorizontalRight)
  const gazeVerticalRightStats = computeStats(gazeVerticalRight)
  const gazeVelocityRightStats = computeStats(gazeVelocitiesRight)
  const gazeHorizontalLeftStats = computeStats(gazeHorizontalLeft)
  const gazeVerticalLeftStats = computeStats(gazeVerticalLeft)
  const gazeVelocityLeftStats = computeStats(gazeVelocitiesLeft)

  // Trial duration
  const trialDurationMs = recordingTimeStats.max - recordingTimeStats.min
  const trialDurationSec = trialDurationMs > 0 ? trialDurationMs / 1000 : 1
  const samplingRate = trialDurationSec > 0 ? samples.length / trialDurationSec : 0

  // Rates per second
  const blinkRate = trialDurationSec > 0 ? blinkCounts.reduce((a, b) => a + b, 0) / trialDurationSec : 0
  const fixationRate = trialDurationSec > 0 ? fixCounts.reduce((a, b) => a + b, 0) / trialDurationSec : 0
  const saccadeRate = trialDurationSec > 0 ? sacCounts.reduce((a, b) => a + b, 0) / trialDurationSec : 0

  // Average fixation duration
  const fixDurAvg = fixDurations.length > 0 ? fixDurations.reduce((a, b) => a + b, 0) / fixDurations.length : 0

  // Eye coordinates (mean, std, range)
  const rightEyeC = {
    mean: porRightXStats.mean,
    std: porRightXStats.std,
    range: porRightXStats.max - porRightXStats.min,
  }
  const leftEyeC = {
    mean: porLeftXStats.mean,
    std: porLeftXStats.std,
    range: porLeftXStats.max - porLeftXStats.min,
  }

  // Gender encoding (M=1, F=0, based on typical encoding)
  const genderEncoded = gender === 'M' ? 1 : (gender === 'F' ? 0 : 0.5)

  // Build feature array in the order the prediction API lists them
  return {
    'Tracking_F_1': trackingStats.mean,
    'Tracking_F_2': trackingStats.std,
    'Tracking_F_3': trackingStats.min,
    'Tracking_F_4': trackingStats.max,
    'GazePoint_of_I_1': porRightXStats.mean,
    'GazePoint_of_I_2': porRightXStats.std,
    'GazePoint_of_I_3': porRightXStats.min,
    'GazePoint_of_I_4': porRightXStats.max,
    'GazePoint_of_I_5': porRightYStats.mean,
    'GazePoint_of_I_6': porRightYStats.std,
    'GazePoint_of_I_7': porRightYStats.min,
    'GazePoint_of_I_8': porRightYStats.max,
    'GazePoint_of_I_9': porLeftXStats.mean,
    'GazePoint_of_I_10': porLeftXStats.std,
    'GazePoint_of_I_11': porLeftXStats.min,
    'GazePoint_of_I_12': porLeftXStats.max,
    'Recording_1': recordingTimeStats.count,
    'Recording_2': recordingTimeStats.min,
    'Recording_3': recordingTimeStats.max,
    'gaze_hori_1': gazeHorizontalRightStats.mean,
    'gaze_hori_2': gazeHorizontalRightStats.std,
    'gaze_hori_3': gazeHorizontalLeftStats.mean,
    'gaze_hori_4': gazeHorizontalLeftStats.std,
    'gaze_vert_1': gazeVerticalRightStats.mean,
    'gaze_vert_2': gazeVerticalRightStats.std,
    'gaze_vert_3': gazeVerticalLeftStats.mean,
    'gaze_vert_4': gazeVerticalLeftStats.std,
    'gaze_velo_1': gazeVelocityRightStats.mean,
    'gaze_velo_2': gazeVelocityRightStats.max,
    'gaze_velo_3': gazeVelocityLeftStats.mean,
    'gaze_velo_4': gazeVelocityLeftStats.max,
    'blink_count_1': blinkCounts[0],
    'blink_count_2': blinkCounts[1],
    'blink_count_3': blinkCounts[2],
    'blink_count_4': blinkCounts[3],
    'fix_count_1': fixCounts[0],
    'fix_count_2': fixCounts[1],
    'fix_count_3': fixCounts[2],
    'fix_count_4': fixCounts[3],
    'sac_count_1': sacCounts[0],
    'sac_count_2': sacCounts[1],
    'sac_count_3': sacCounts[2],
    'sac_count_4': sacCounts[3],
    'trial_dur_1': trialDurationMs,
    'trial_dur_2': trialDurationSec,
    'sampling_rate_1': samplingRate,
    'blink_rate_1': blinkRate,
    'fixation_rate_1': fixationRate,
    'saccade_rate_1': saccadeRate,
    'fix_dur_avg_1': fixDurAvg,
    'right_eye_c_1': rightEyeC.mean,
    'right_eye_c_2': rightEyeC.std,
    'right_eye_c_3': rightEyeC.range,
    'left_eye_c_1': leftEyeC.mean,
    'left_eye_c_2': leftEyeC.std,
    'left_eye_c_3': leftEyeC.range,
    'Age': parseFloat(age) || 0,
    'Gender_encoded': genderEncoded,
  }
}
