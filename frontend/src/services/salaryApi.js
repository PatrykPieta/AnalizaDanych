const API_BASE = (import.meta.env.VITE_API_BASE_URL || '').replace(/\/$/, '')

async function requestJson(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: {
      'Content-Type': 'application/json',
      Accept: 'application/json',
      ...options.headers,
    },
    ...options,
  })

  if (!response.ok) {
    let detail = `HTTP ${response.status}`
    try {
      const errBody = await response.json()
      if (errBody?.detail) detail = String(errBody.detail)
    } catch {
      // ignore non-JSON error responses
    }
    throw new Error(detail)
  }

  return response.json()
}

export function checkHealth() {
  return requestJson('/health')
}

export function fetchMetadata() {
  return requestJson('/api/metadata')
}

export function fetchMetrics() {
  return requestJson('/api/metrics')
}

export function fetchMarketStats() {
  return requestJson('/api/market-stats')
}

export function predictSalary(payload) {
  return requestJson('/api/predict', {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

export function batchPredictSalaries(offers) {
  return requestJson('/api/batch-predict', {
    method: 'POST',
    body: JSON.stringify({ offers }),
  })
}
