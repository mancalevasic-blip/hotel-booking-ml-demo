import { describe, it, expect, vi, beforeEach } from 'vitest'
import { render, screen, fireEvent, waitFor } from '@testing-library/react'
import BookingForm from './BookingForm'
import * as api from '../api'

describe('BookingForm', () => {
  beforeEach(() => {
    vi.restoreAllMocks()
  })

  it('submits default values and renders both predictions on success', async () => {
    vi.spyOn(api, 'predictBooking').mockResolvedValue({
      cancellation_probability: 0.42,
      predicted_adr: 123.45,
    })

    render(<BookingForm />)
    fireEvent.click(screen.getByRole('button', { name: /predict/i }))

    await waitFor(() => screen.getByRole('status'))

    expect(api.predictBooking).toHaveBeenCalledTimes(1)
    const sentPayload = api.predictBooking.mock.calls[0][0]
    expect(sentPayload).toMatchObject({ lead_time: 30, adults: 2 })

    expect(screen.getByText(/42.0%/)).toBeInTheDocument()
    expect(screen.getByText(/\$123.45/)).toBeInTheDocument()
  })

  it('does not crash when submitted with minimum field values', async () => {
    vi.spyOn(api, 'predictBooking').mockResolvedValue({
      cancellation_probability: 0,
      predicted_adr: 0,
    })

    render(<BookingForm />)
    fireEvent.change(screen.getByLabelText(/lead time/i), { target: { value: '0' } })
    fireEvent.change(screen.getByLabelText(/^children$/i), { target: { value: '0' } })
    fireEvent.click(screen.getByRole('button', { name: /predict/i }))

    await waitFor(() => screen.getByRole('status'))
    expect(screen.getByText(/0.0%/)).toBeInTheDocument()
  })

  it('shows an inline error message when the API call fails (network error)', async () => {
    vi.spyOn(api, 'predictBooking').mockRejectedValue(new Error('Network request failed'))

    render(<BookingForm />)
    fireEvent.click(screen.getByRole('button', { name: /predict/i }))

    await waitFor(() => screen.getByRole('alert'))
    expect(screen.getByRole('alert')).toHaveTextContent('Network request failed')
  })

  it('surfaces a backend 422 validation error in a readable way', async () => {
    const error = new Error('["lead_time: field required"]')
    error.status = 422
    vi.spyOn(api, 'predictBooking').mockRejectedValue(error)

    render(<BookingForm />)
    fireEvent.click(screen.getByRole('button', { name: /predict/i }))

    await waitFor(() => screen.getByRole('alert'))
    expect(screen.getByRole('alert')).toHaveTextContent('lead_time')
  })
})
