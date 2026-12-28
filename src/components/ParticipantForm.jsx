import { MAX_AGE, MIN_AGE, isValidAge } from '../lib/participant.js'

function ParticipantForm({ participant, onChange, disabled, showHints }) {
  const { age, gender } = participant

  const handleAgeChange = (event) => {
    const { value } = event.target
    // Allow only digits and one decimal point
    if (/^\d*\.?\d*$/.test(value)) {
      onChange({ ...participant, age: value })
    }
  }

  return (
    <section className="user-info-section">
      <div className="user-info-header">
        <h2>Participant Information</h2>
        <p>Please provide age and gender for accurate analysis</p>
      </div>
      <div className="user-info-inputs">
        <div className="input-group">
          <label htmlFor="age">Age (in years, decimal format)</label>
          <input
            id="age"
            type="text"
            inputMode="decimal"
            value={age}
            onChange={handleAgeChange}
            placeholder="e.g., 5.5"
            disabled={disabled}
          />
          <small className="age-example">Example: 3 years 6 months = 3.5</small>
        </div>
        <div className="input-group">
          <label htmlFor="gender">Gender</label>
          <select
            id="gender"
            value={gender}
            onChange={(event) => onChange({ ...participant, gender: event.target.value })}
            disabled={disabled}
          >
            <option value="">Select gender</option>
            <option value="M">Male</option>
            <option value="F">Female</option>
          </select>
        </div>
      </div>
      {showHints && (!age || !gender) && (
        <p className="user-info-hint">
          Please enter age ({MIN_AGE}-{MAX_AGE} years) and gender before starting the
          assessment.
        </p>
      )}
      {showHints && age && !isValidAge(age) && (
        <p className="user-info-hint error">
          Age must be between {MIN_AGE} and {MAX_AGE} years (model trained on pediatric
          data).
        </p>
      )}
    </section>
  )
}

export default ParticipantForm
