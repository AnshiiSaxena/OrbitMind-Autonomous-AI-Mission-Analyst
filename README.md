# Orbit Mind — Autonomous AI Mission Analyst

Orbit Mind is a multi-agent AI prototype that detects, investigates,
and explains anomalies in simulated satellite telemetry.

## Features

- Synthetic spacecraft telemetry generation
- Isolation Forest anomaly detection
- Sensor deviation investigation
- Multiple cooperating AI agents
- Optional Groq LLM integration
- Rule-based fallback analysis
- Interactive Streamlit mission dashboard
- Downloadable intelligence reports and telemetry CSV

## Architecture

Telemetry Agent → Anomaly Detection Agent → Investigation Agent
→ Mission Analyst Agent → Reporting Agent

## Technology Stack

Python, Pandas, NumPy, Scikit-learn, Isolation Forest,
LLM API, Streamlit, Plotly, Git and GitHub.

## Run locally

1. Install Python 3.10 or newer.
2. Clone this repository.
3. Install dependencies:

   `pip install -r requirements.txt`

4. Run:

   `streamlit run app.py`

5. Open the local URL displayed in the terminal.

## Optional LLM Integration

The dashboard accepts a Groq API key in its sidebar.
A key can be obtained at https://console.groq.com/

Without a key, the application uses its rule-based fallback.

## Important Limitations

This is an academic prototype using simulated telemetry.
The anomaly detector uses an Isolation Forest trained on an
initial simulated reference period. Root causes are hypotheses,
not confirmed physical faults. No live satellite connection,
spacecraft control or operational deployment is provided.

## Author

Add your name and college details here.
