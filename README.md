# Orbit Mind – Autonomous AI Mission Analyst

**An AI project by Anshi Saxena**

**College:** Sir M Visvesvaraya Institute Of Technology

## About the Project

Orbit Mind is a Python-based project that monitors simulated satellite data and identifies unusual changes in its readings.

The main idea behind this project is to make the process of monitoring satellite telemetry easier. Instead of manually checking every reading, the system analyses the data, detects unusual patterns, investigates possible reasons and generates a report.

The project combines machine learning, large language models and a simple dashboard to demonstrate how AI can assist in satellite mission monitoring.

## Dashboard Preview

![Orbit Mind Dashboard](<Screenshot 2026-12-04 012035.png>)

## What It Does

- Generates sample satellite telemetry data.
- Monitors readings from different satellite parameters.
- Uses the Isolation Forest algorithm to identify unusual readings.
- Examines detected anomalies and looks for possible causes.
- Uses an LLM to generate an explanation of the findings.
- Creates a report that can be downloaded.
- Displays the results through an interactive dashboard.

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- Streamlit
- Plotly
- Groq API (LLM integration)

## How the System Works

The project follows a sequence of five main stages:

1. **Telemetry Monitoring:** Collects and prepares simulated satellite readings.
2. **Anomaly Detection:** Checks the readings for unusual patterns using Isolation Forest.
3. **Investigation:** Examines the detected anomalies and identifies possible causes.
4. **Mission Analysis:** Uses an LLM to explain the findings in simple language.
5. **Report Generation:** Creates a report containing the analysis results.

These stages are connected through a central Python orchestrator.

## Running the Project

Clone the repository:

```bash
git clone https://github.com/AnshiiSaxena/OrbitMind-Autonomous-AI-Mission-Analyst.git
```

Open the project folder:

```bash
cd OrbitMind-Autonomous-AI-Mission-Analyst
```

Install the required packages:

```bash
pip install -r requirements.txt
```

Start the dashboard:

```bash
streamlit run app.py
```

If you want to use the LLM analysis feature, enter your Groq API key in the application. The project also includes a rule-based fallback when the API is unavailable.

## Note

This project currently works with simulated satellite telemetry data. It is a demonstration of anomaly detection and AI-assisted mission analysis, not a live satellite monitoring system.

## Author

**Anshi Saxena**

Sir M Visvesvaraya Institute Of Technology

Computer Science and Engineering
