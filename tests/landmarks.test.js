import assert from 'node:assert/strict'
import { test } from 'node:test'
import { classifyMovement, measureEyes } from '../src/lib/landmarks.js'

test('classifies blinks before movement', () => {
  assert.equal(classifyMovement(5, 0.1), 'Blink')
  assert.equal(classifyMovement(0.001, 0.3), 'Fixation')
  assert.equal(classifyMovement(0.5, 0.3), 'Saccade')
})

test('measures iris position and eye openness', () => {
  const landmarks = []
  landmarks[133] = { x: 0.4, y: 0.5 }
  landmarks[33] = { x: 0.3, y: 0.5 }
  for (const i of [159, 160]) landmarks[i] = { x: 0.35, y: 0.49 }
  for (const i of [145, 144]) landmarks[i] = { x: 0.35, y: 0.52 }
  for (const i of [468, 469, 470, 471]) landmarks[i] = { x: 0.36, y: 0.5 }

  const { left, right } = measureEyes(landmarks)
  assert.ok(Math.abs(left.openness - 0.3) < 1e-9)
  assert.ok(Math.abs(left.iris.x - 0.36) < 1e-9)
  assert.deepEqual(right, { iris: null, openness: 0 })
})
