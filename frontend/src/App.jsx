import BookingForm from './components/BookingForm'
import './App.css'

function App() {
  return (
    <div className="app">
      <header>
        <h1>Hotel Booking Predictor</h1>
        <p>
          Enter booking details to see a live cancellation-risk prediction and
          a predicted average daily rate, served by a real machine learning
          model trained on the Hotel Booking Demand dataset.
        </p>
      </header>
      <main>
        <BookingForm />
      </main>
    </div>
  )
}

export default App
