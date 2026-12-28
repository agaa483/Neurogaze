import assert from 'node:assert/strict'
import { test } from 'node:test'
import { computeAggregatedFeatures } from '../src/lib/features.js'

const sample = (recordingTimeMs, x, category = 'Fixation') => ({
  recordingTimeMs,
  categoryRight: category,
  categoryLeft: category,
  pointOfRegardRightX: x,
  pointOfRegardRightY: 100,
  pointOfRegardLeftX: x + 10,
  pointOfRegardLeftY: 100,
  trackingRatio: 100,
})

test('returns null when nothing was captured', () => {
  assert.equal(computeAggregatedFeatures([], '5', 'M'), null)
})

test('produces 58 finite numbers', () => {
  const features = computeAggregatedFeatures(
    [sample(0, 100), sample(100, 120), sample(200, 90)],
    '5.5',
    'F'
  )
  assert.equal(Object.keys(features).length, 58)
  for (const [name, value] of Object.entries(features)) {
    assert.ok(Number.isFinite(value), `${name} is ${value}`)
  }
  assert.equal(features.Age, 5.5)
  assert.equal(features.Gender_encoded, 0)
})

test('summarises position, velocity and timing', () => {
  const features = computeAggregatedFeatures(
    [sample(0, 100), sample(1000, 200), sample(2000, 300)],
    '5',
    'M'
  )
  assert.equal(features.GazePoint_of_I_1, 200)
  assert.equal(features.GazePoint_of_I_9, 210)
  assert.equal(features.gaze_hori_1, 100)
  assert.equal(features.gaze_velo_2, 100)
  assert.equal(features.right_eye_c_3, 200)
  assert.equal(features.trial_dur_2, 2)
  assert.equal(features.fix_dur_avg_1, 1)
})

test('counts each eye state per quarter of the recording', () => {
  const states = ['Blink', 'Fixation', 'Saccade', 'Fixation']
  const samples = states.map((state, i) => sample(i * 100, 100, state))
  const features = computeAggregatedFeatures(samples, '5', 'M')
  const counts = (prefix) => [1, 2, 3, 4].map((i) => features[`${prefix}_${i}`])
  assert.deepEqual(counts('blink_count'), [1, 0, 0, 0])
  assert.deepEqual(counts('fix_count'), [0, 1, 0, 1])
  assert.deepEqual(counts('sac_count'), [0, 0, 1, 0])
})
