// The key is bundled into the browser build, so only use this for local demos.
const API_KEY = import.meta.env.VITE_OPENAI_API_KEY

const SYSTEM_PROMPT =
  'You are a helpful medical AI assistant that provides clear, empathetic interpretations of medical screening results.'

const buildPrompt = (result, { age, gender }) => `You are a medical AI assistant providing a clear, empathetic interpretation of eye-tracking assessment results for autism spectrum disorder (ASD) screening.

Assessment Results:
- Prediction: ${result.prediction}
- ASD Probability: ${(result.probability_asd * 100).toFixed(1)}%
- TD (Typically Developing) Probability: ${(result.probability_td * 100).toFixed(1)}%
- Confidence Level: ${result.confidence}
- Participant Age: ${age} years
- Participant Gender: ${gender}

Please provide a brief, professional, and compassionate summary (2-3 paragraphs) that:
1. Explains what these results mean in plain language
2. Interprets the probability scores and confidence level
3. Provides appropriate context about what this assessment does and does not indicate
4. Emphasizes that this is a screening tool and not a diagnostic tool
5. Suggests next steps if appropriate

Be empathetic, clear, and avoid medical jargon. Do not make definitive diagnoses.`

/** Ask OpenAI for a plain-language explanation of a prediction. */
export const requestSummary = async (result, participant) => {
  if (!API_KEY) {
    throw new Error(
      'OpenAI API key not found. Please set VITE_OPENAI_API_KEY in your .env file.'
    )
  }

  const response = await fetch('https://api.openai.com/v1/chat/completions', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Authorization: `Bearer ${API_KEY}`,
    },
    body: JSON.stringify({
      model: 'gpt-3.5-turbo',
      messages: [
        { role: 'system', content: SYSTEM_PROMPT },
        { role: 'user', content: buildPrompt(result, participant) },
      ],
      max_tokens: 500,
      temperature: 0.7,
    }),
  })

  if (!response.ok) {
    const errorData = await response.json().catch(() => null)
    throw new Error(
      errorData?.error?.message || `OpenAI API error: ${response.statusText}`
    )
  }

  const data = await response.json()
  const summary = data.choices?.[0]?.message?.content
  if (!summary) {
    throw new Error('No summary generated from OpenAI')
  }
  return summary
}
