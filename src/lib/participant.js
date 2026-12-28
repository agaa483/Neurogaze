// Age range covered by the training data
export const MIN_AGE = 2.7
export const MAX_AGE = 12.9

export const isValidAge = (age) => {
  const value = parseFloat(age)
  return !Number.isNaN(value) && value >= MIN_AGE && value <= MAX_AGE
}
