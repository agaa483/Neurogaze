import assert from 'node:assert/strict'
import { test } from 'node:test'
import {
  applyCalibration,
  averagePoint,
  calibrationPoints,
  computeLinearMapping,
  defaultCalibrationModel,
} from '../src/lib/calibration.js'

const near = (actual, expected) =>
  assert.ok(Math.abs(actual - expected) < 1e-9, `${actual} is not ${expected}`)

test('recovers a linear distortion', () => {
  const pairs = calibrationPoints.map((target) => ({
    target,
    measured: { x: 0.45 + target.x * 0.1, y: 0.4 + target.y * 0.2 },
  }))
  const model = computeLinearMapping(pairs)
  for (const { target, measured } of pairs) {
    const corrected = applyCalibration(model, measured)
    near(corrected.x, target.x)
    near(corrected.y, target.y)
  }
})

test('keeps corrected points on screen', () => {
  const model = { scaleX: 10, offsetX: 0, scaleY: 10, offsetY: -5 }
  assert.deepEqual(applyCalibration(model, { x: 0.5, y: 0.1 }), { x: 1, y: 0 })
})

test('leaves points unchanged before calibration', () => {
  const point = { x: 1.2, y: -0.1 }
  assert.deepEqual(applyCalibration(defaultCalibrationModel(), point), point)
  assert.equal(applyCalibration(defaultCalibrationModel(), null), null)
})

test('averages only the frames that have a point', () => {
  const frames = [{ left: { x: 0, y: 0 } }, { left: null }, { left: { x: 1, y: 2 } }]
  assert.deepEqual(averagePoint(frames, 'left'), { x: 0.5, y: 1 })
  assert.equal(averagePoint([], 'left'), null)
})
