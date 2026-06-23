const API_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000'

export async function predictBooking(formValues) {
  const response = await fetch(`${API_URL}/predict`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(formValues),
  })

  if (!response.ok) {
    const body = await response.json().catch(() => null)
    const error = new Error(body?.detail ? JSON.stringify(body.detail) : 'Prediction request failed')
    error.status = response.status
    error.body = body
    throw error
  }

  return response.json()
}
