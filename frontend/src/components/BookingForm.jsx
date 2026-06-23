import { useState } from 'react'
import { predictBooking } from '../api'

// Mirrors the category values defined in ml/features.py (CATEGORY_VALUES) so
// the form never sends a value the backend's Pydantic schema would reject.
const MEAL_OPTIONS = ['BB', 'FB', 'HB', 'SC', 'Undefined']
const MARKET_SEGMENT_OPTIONS = [
  'Direct',
  'Corporate',
  'Online TA',
  'Offline TA/TO',
  'Complementary',
  'Groups',
  'Undefined',
  'Aviation',
]
const DISTRIBUTION_CHANNEL_OPTIONS = ['Direct', 'Corporate', 'TA/TO', 'Undefined', 'GDS']
const ROOM_TYPE_OPTIONS = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'L', 'P']
const DEPOSIT_TYPE_OPTIONS = ['No Deposit', 'Refundable', 'Non Refund']
const CUSTOMER_TYPE_OPTIONS = ['Transient', 'Contract', 'Transient-Party', 'Group']
const MONTH_OPTIONS = [
  'January', 'February', 'March', 'April', 'May', 'June',
  'July', 'August', 'September', 'October', 'November', 'December',
]

const DEFAULT_VALUES = {
  lead_time: 30,
  stays_in_weekend_nights: 1,
  stays_in_week_nights: 2,
  adults: 2,
  children: 0,
  babies: 0,
  previous_cancellations: 0,
  total_of_special_requests: 0,
  meal: MEAL_OPTIONS[0],
  market_segment: MARKET_SEGMENT_OPTIONS[0],
  distribution_channel: DISTRIBUTION_CHANNEL_OPTIONS[0],
  reserved_room_type: ROOM_TYPE_OPTIONS[0],
  deposit_type: DEPOSIT_TYPE_OPTIONS[0],
  customer_type: CUSTOMER_TYPE_OPTIONS[0],
  arrival_date_month: MONTH_OPTIONS[6],
}

const NUMERIC_FIELDS = [
  ['lead_time', 'Lead time (days before arrival)'],
  ['stays_in_weekend_nights', 'Weekend nights'],
  ['stays_in_week_nights', 'Week nights'],
  ['adults', 'Adults'],
  ['children', 'Children'],
  ['babies', 'Babies'],
  ['previous_cancellations', 'Previous cancellations'],
  ['total_of_special_requests', 'Special requests'],
]

const SELECT_FIELDS = [
  ['meal', 'Meal plan', MEAL_OPTIONS],
  ['market_segment', 'Market segment', MARKET_SEGMENT_OPTIONS],
  ['distribution_channel', 'Distribution channel', DISTRIBUTION_CHANNEL_OPTIONS],
  ['reserved_room_type', 'Room type', ROOM_TYPE_OPTIONS],
  ['deposit_type', 'Deposit type', DEPOSIT_TYPE_OPTIONS],
  ['customer_type', 'Customer type', CUSTOMER_TYPE_OPTIONS],
  ['arrival_date_month', 'Arrival month', MONTH_OPTIONS],
]

export default function BookingForm() {
  const [values, setValues] = useState(DEFAULT_VALUES)
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)
  const [loading, setLoading] = useState(false)

  function handleNumberChange(name, value) {
    setValues((prev) => ({ ...prev, [name]: Number(value) }))
  }

  function handleSelectChange(name, value) {
    setValues((prev) => ({ ...prev, [name]: value }))
  }

  async function handleSubmit(event) {
    event.preventDefault()
    setLoading(true)
    setError(null)
    setResult(null)
    try {
      const prediction = await predictBooking(values)
      setResult(prediction)
    } catch (err) {
      setError(err.message || 'Something went wrong')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="booking-form">
      <form onSubmit={handleSubmit}>
        <fieldset>
          <legend>Booking details</legend>
          {NUMERIC_FIELDS.map(([name, label]) => (
            <label key={name}>
              {label}
              <input
                type="number"
                min="0"
                name={name}
                value={values[name]}
                onChange={(e) => handleNumberChange(name, e.target.value)}
              />
            </label>
          ))}
          {SELECT_FIELDS.map(([name, label, options]) => (
            <label key={name}>
              {label}
              <select
                name={name}
                value={values[name]}
                onChange={(e) => handleSelectChange(name, e.target.value)}
              >
                {options.map((option) => (
                  <option key={option} value={option}>
                    {option}
                  </option>
                ))}
              </select>
            </label>
          ))}
        </fieldset>
        <button type="submit" disabled={loading}>
          {loading ? 'Predicting…' : 'Predict'}
        </button>
      </form>

      {error && <p role="alert" className="error">{error}</p>}

      {result && (
        <div className="result" role="status">
          <p>
            Cancellation likelihood:{' '}
            <strong>{(result.cancellation_probability * 100).toFixed(1)}%</strong>{' '}
            ({result.cancellation_probability >= 0.5 ? 'Likely to cancel' : 'Likely to stay'})
          </p>
          <p>
            Predicted rate: <strong>${result.predicted_adr.toFixed(2)}</strong> / night
          </p>
        </div>
      )}
    </div>
  )
}
