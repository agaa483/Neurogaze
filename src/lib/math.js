export const clamp = (value, min, max) => Math.min(Math.max(value, min), max)

export const mean = (values) =>
  values.reduce((acc, value) => acc + value, 0) / (values.length || 1)

/** Summary statistics, ignoring missing and non-finite values. */
export const computeStats = (values) => {
  if (!values || values.length === 0) {
    return { mean: 0, std: 0, min: 0, max: 0, q1: 0, q3: 0, median: 0 }
  }
  const validValues = values.filter(v => v != null && !Number.isNaN(v) && Number.isFinite(v))
  if (validValues.length === 0) {
    return { mean: 0, std: 0, min: 0, max: 0, q1: 0, q3: 0, median: 0 }
  }
  const sorted = [...validValues].sort((a, b) => a - b)
  const mean = sorted.reduce((a, b) => a + b, 0) / sorted.length
  const variance = sorted.reduce((acc, val) => acc + Math.pow(val - mean, 2), 0) / sorted.length
  const std = Math.sqrt(variance)
  const min = sorted[0]
  const max = sorted[sorted.length - 1]
  const q1 = sorted[Math.floor(sorted.length * 0.25)]
  const q3 = sorted[Math.floor(sorted.length * 0.75)]
  const median = sorted[Math.floor(sorted.length * 0.5)]
  return { mean, std, min, max, q1, q3, median }
}
