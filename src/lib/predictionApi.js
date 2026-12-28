export const API_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000'

/** Send the features to the prediction server. See docs/prediction-api.md. */
export const requestPrediction = async (features) => {
  const response = await fetch(`${API_URL}/predict`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(features),
  })
  if (!response.ok) {
    const errorData = await response
      .json()
      .catch(() => ({ detail: `API error: ${response.statusText}` }))
    throw new Error(errorData.detail || `API error: ${response.statusText}`)
  }
  return response.json()
}
