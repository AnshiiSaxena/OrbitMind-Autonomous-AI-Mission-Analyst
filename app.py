import os
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import requests
from dotenv import load_dotenv
from sklearn.ensemble import IsolationForest

load_dotenv()

st.set_page_config(
    page_title="Orbit Mind | Mission Intelligence",
    page_icon="🛰️",
    layout="wide"
)

# ==========================================================
# 1. TELEMETRY GENERATOR
# ==========================================================

class TelemetryAgent:
    """Generates and validates simulated satellite telemetry."""

    def generate(self, seed=42):
        rng = np.random.default_rng(seed)
        n = 240

        df = pd.DataFrame({
            "timestamp": pd.date_range(
                end=pd.Timestamp.now(tz="UTC"),
                periods=n, freq="5min"
            ),
            "battery_voltage": rng.normal(28, 0.7, n),
            "battery_temp": rng.normal(24, 1.8, n),
            "power_draw": rng.normal(110, 7, n),
            "signal_strength": rng.normal(-65, 2.5, n),
            "attitude_error": abs(rng.normal(0.4, 0.12, n)),
            "solar_output": rng.normal(180, 9, n),
            "scenario": "Normal"
        })

        # Inject three simulated anomaly events.
        df.loc[190:209, "battery_temp"] += 19
        df.loc[190:209, "power_draw"] += 30
        df.loc[190:209, "scenario"] = "Thermal anomaly"

        df.loc[215:227, "battery_voltage"] -= 5
        df.loc[215:227, "solar_output"] -= 65
        df.loc[215:227, "scenario"] = "Power degradation"

        df.loc[230:239, "signal_strength"] -= 25
        df.loc[230:239, "scenario"] = "Communication anomaly"

        return df

    def validate(self, df):
        required = [
            "timestamp", "battery_voltage", "battery_temp",
            "power_draw", "signal_strength",
            "attitude_error", "solar_output"
        ]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"Missing telemetry columns: {missing}")
        if df[required[1:]].isnull().any().any():
            raise ValueError("Telemetry contains missing sensor values.")
        return True


# ==========================================================
# 2. MACHINE LEARNING ANOMALY DETECTION AGENT
# ==========================================================

class AnomalyDetectionAgent:

    def analyze(self, df):
        features = [
            "battery_voltage", "battery_temp",
            "power_draw", "signal_strength",
            "attitude_error", "solar_output"
        ]

        # Only the initial normal reference period is used for training.
        baseline = df.iloc[:180][features]
        model = IsolationForest(
            n_estimators=150,
            contamination=0.06,
            random_state=42
        )
        model.fit(baseline)

        result = df.copy()
        result["anomaly_score"] = model.score_samples(result[features])

        # Lower Isolation Forest scores indicate more unusual observations.
        threshold = np.quantile(
            model.score_samples(baseline), 0.02
        )
        result["is_anomaly"] = (
            result["anomaly_score"] < threshold
        )

        return result, threshold


# ==========================================================
# 3. INVESTIGATION AGENT
# ==========================================================

class InvestigationAgent:

    def investigate(self, df):
        features = [
            "battery_voltage", "battery_temp",
            "power_draw", "signal_strength",
            "attitude_error", "solar_output"
        ]

        baseline = df.iloc[:180]
        flagged = df[df["is_anomaly"]].copy()

        # If the model finds no anomaly, investigate its lowest-scoring
        # observations without falsely labelling them confirmed anomalies.
        if flagged.empty:
            flagged = df.nsmallest(5, "anomaly_score").copy()
            detection_status = "No observations crossed the anomaly threshold; showing the five most unusual readings."
        else:
            detection_status = "Anomalies detected by the Isolation Forest model."

        abnormal_mean = flagged[features].mean()
        normal_mean = baseline[features].mean()

        deviations = {}
        for feature in features:
            difference = abnormal_mean[feature] - normal_mean[feature]
            deviations[feature] = round(float(difference), 2)

        hypotheses = []

        if abnormal_mean["battery_temp"] > normal_mean["battery_temp"] + 5:
            hypotheses.append(
                "Thermal stress: battery temperature is substantially above its baseline."
            )

        if abnormal_mean["battery_voltage"] < normal_mean["battery_voltage"] - 2:
            hypotheses.append(
                "Power degradation: battery voltage has fallen below its normal operating level."
            )

        if abnormal_mean["signal_strength"] < normal_mean["signal_strength"] - 8:
            hypotheses.append(
                "Communication degradation: signal strength is significantly reduced."
            )

        if abnormal_mean["power_draw"] > normal_mean["power_draw"] + 15:
            hypotheses.append(
                "Excessive power consumption: the satellite is drawing more power than expected."
            )

        if abnormal_mean["solar_output"] < normal_mean["solar_output"] - 25:
            hypotheses.append(
                "Solar generation reduction: solar panel output is below baseline."
            )

        if abnormal_mean["attitude_error"] > normal_mean["attitude_error"] + 0.5:
            hypotheses.append(
                "Attitude instability: orientation error is higher than expected."
            )

        if not hypotheses:
            hypotheses.append(
                "No single sensor pattern provides a strong root-cause indication. Further telemetry review is recommended."
            )

        count = int(df["is_anomaly"].sum())
        ratio = count / len(df)

        severity = (
            "CRITICAL" if ratio >= 0.12
            else "HIGH" if ratio >= 0.07
            else "MEDIUM" if ratio >= 0.025
            else "LOW"
        )

        return {
            "status": detection_status,
            "anomaly_count": count,
            "severity": severity,
            "hypotheses": hypotheses,
            "deviations": deviations,
            "baseline": normal_mean.to_dict(),
            "observed": abnormal_mean.to_dict(),
            "evidence": flagged.tail(15),
            "detection_ratio": round(ratio * 100, 2)
        }


# ==========================================================
# 4. LLM-POWERED MISSION ANALYST AGENT
# ==========================================================

class MissionAnalystAgent:

    def analyze(self, findings, api_key=None):
        prompt = f"""
You are Orbit Mind, an AI satellite mission analyst.

Analyze the following machine-learning investigation findings.

DETECTION STATUS: {findings['status']}
SEVERITY: {findings['severity']}
ANOMALY COUNT: {findings['anomaly_count']}
SENSOR DEVIATIONS: {findings['deviations']}
POSSIBLE CAUSES: {findings['hypotheses']}

Produce a professional mission intelligence analysis with these sections:

1. Executive Summary
2. Observed Anomalies
3. Possible Root Causes
4. Mission Impact
5. Recommended Investigation Actions
6. Confidence and Limitations

Distinguish evidence from hypotheses.
Do not invent sensor readings or claim that a possible cause is confirmed.
This is simulated satellite telemetry, not live spacecraft data.
"""

        if not api_key:
            return self.fallback(findings), "Rule-based fallback"

        try:
            response = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": "openai/gpt-oss-120b",
                    "messages": [
                        {
                            "role": "system",
                            "content": "You are a careful aerospace mission intelligence analyst."
                        },
                        {"role": "user", "content": prompt}
                    ],
                    "temperature": 0.2,
                    "max_completion_tokens": 500
                },
                timeout=12
            )
            response.raise_for_status()
            result = response.json()["choices"][0]["message"]["content"]
            return result, "Groq LLM"

        except Exception as error:
            return (
                self.fallback(findings)
                + f"\n\nLLM connection unavailable: {str(error)[:250]}",
                "Rule-based fallback"
            )

    def fallback(self, findings):
        causes = "\n".join(
            f"- {item}" for item in findings["hypotheses"]
        )

        return f"""
### Executive Summary

Orbit Mind identified {findings['anomaly_count']} unusual telemetry observations.
The assigned severity is {findings['severity']}.

### Observed Anomalies

{findings['status']}

### Possible Root Causes

{causes}

### Mission Impact

The identified sensor deviations may affect spacecraft power,
thermal regulation or communication reliability, depending on
which underlying fault is confirmed.

### Recommended Investigation Actions

- Inspect battery temperature and voltage trends.
- Compare power consumption with historical operating conditions.
- Examine communication signal quality.
- Review attitude and solar panel performance.
- Escalate persistent or worsening deviations to mission engineers.

### Confidence and Limitations

These are preliminary hypotheses based on simulated telemetry.
The anomaly detector identifies unusual patterns, not confirmed
physical faults. Human engineering review is necessary.
"""


# ==========================================================
# 5. REPORTING AGENT
# ==========================================================

class ReportingAgent:

    def generate(self, findings, analysis, source):
        return f"""
# ORBIT MIND — MISSION INTELLIGENCE REPORT

**System:** Orbit Mind Autonomous AI Mission Analyst

**Severity:** {findings['severity']}

**Detection status:** {findings['status']}

**Anomalies detected:** {findings['anomaly_count']}

**LLM source:** {source}

---

{analysis}

---

## Sensor deviations from baseline

| Sensor | Difference |
|---|---:|
""" + "\n".join(
            f"| {key} | {value} |"
            for key, value in findings["deviations"].items()
        ) + """

---

**Disclaimer:** This report uses simulated satellite telemetry.
Possible causes are hypotheses, not confirmed spacecraft faults.
"""


# ==========================================================
# 6. MULTI-AGENT ORCHESTRATOR
# ==========================================================

class OrbitMindOrchestrator:

    def __init__(self):
        self.telemetry_agent = TelemetryAgent()
        self.detection_agent = AnomalyDetectionAgent()
        self.investigation_agent = InvestigationAgent()
        self.analyst_agent = MissionAnalystAgent()
        self.reporting_agent = ReportingAgent()

    def execute(self, seed=42, api_key=None):
        # Agent 1: Receive and validate telemetry.
        df = self.telemetry_agent.generate(seed)
        self.telemetry_agent.validate(df)

        # Agent 2: Detect unusual sensor behaviour.
        df, threshold = self.detection_agent.analyze(df)

        # Agent 3: Investigate the detected anomalies.
        findings = self.investigation_agent.investigate(df)

        # Agent 4: Interpret findings using an LLM or fallback.
        analysis, source = self.analyst_agent.analyze(
            findings, api_key
        )

        # Agent 5: Prepare the final incident report.
        report = self.reporting_agent.generate(
            findings, analysis, source
        )

        return df, findings, analysis, report, source


# ==========================================================
# 7. STREAMLIT MISSION INTELLIGENCE DASHBOARD
# ==========================================================

st.markdown(
    "<h1 style='text-align:center;'>🛰️ ORBIT MIND</h1>"
    "<p style='text-align:center;'>AUTONOMOUS AI MISSION ANALYST</p>",
    unsafe_allow_html=True
)

st.caption(
    "Satellite telemetry intelligence | Multi-agent investigation | "
    "Machine learning | LLM-powered reporting"
)

st.divider()

st.sidebar.title("Mission Control")
st.sidebar.write("Configure your analysis.")

seed = st.sidebar.number_input(
    "Simulation seed", min_value=1, max_value=9999, value=42
)

api_key = st.sidebar.text_input(
    "Groq API Key (optional)",
    type="password",
    help="Without an API key, Orbit Mind uses its rule-based fallback."
)

st.sidebar.caption(
    "Telemetry is simulated. No live spacecraft connection is used."
)

if st.sidebar.button("Run Mission Analysis", type="primary"):
    st.session_state["run_analysis"] = True

if "run_analysis" not in st.session_state:
    st.session_state["run_analysis"] = True

if st.session_state["run_analysis"]:

    with st.spinner("Orbit Mind agents are investigating telemetry..."):
        orchestrator = OrbitMindOrchestrator()

        try:
            df, findings, analysis, report, source = orchestrator.execute(
                int(seed), api_key.strip() or None
            )

            st.session_state["df"] = df
            st.session_state["findings"] = findings
            st.session_state["analysis"] = analysis
            st.session_state["report"] = report
            st.session_state["source"] = source

        except Exception as error:
            st.error(f"Mission analysis failed: {error}")
            st.stop()

    st.success("Mission analysis workflow completed.")

df = st.session_state["df"]
findings = st.session_state["findings"]
analysis = st.session_state["analysis"]
report = st.session_state["report"]
source = st.session_state["source"]

# Metrics
st.subheader("Mission Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Telemetry Records", len(df))
c2.metric("Detected Anomalies", findings["anomaly_count"])
c3.metric("Severity", findings["severity"])
c4.metric("Analysis Engine", source)

st.divider()

# Charts
st.subheader("Satellite Telemetry Monitoring")

sensor = st.selectbox(
    "Select telemetry parameter",
    [
        "battery_voltage", "battery_temp", "power_draw",
        "signal_strength", "attitude_error", "solar_output"
    ]
)

fig = go.Figure()

fig.add_trace(go.Scatter(
    x=df["timestamp"],
    y=df[sensor],
    mode="lines",
    name=sensor.replace("_", " ").title()
))

anomalies = df[df["is_anomaly"]]

fig.add_trace(go.Scatter(
    x=anomalies["timestamp"],
    y=anomalies[sensor],
    mode="markers",
    name="Detected anomaly",
    marker=dict(color="red", size=9, symbol="x")
))

fig.update_layout(
    template="plotly_dark",
    height=430,
    xaxis_title="Timestamp",
    yaxis_title=sensor.replace("_", " ").title(),
    legend_title="Telemetry"
)

st.plotly_chart(fig, use_container_width=True)

st.divider()

# Agent workflow
st.subheader("Autonomous Agent Workflow")

agents = [
    ("01", "Telemetry Monitoring Agent", "Telemetry received and validated"),
    ("02", "Anomaly Detection Agent", "Isolation Forest evaluated sensor patterns"),
    ("03", "Investigation Agent", "Sensor deviations and hypotheses identified"),
    ("04", "Mission Analyst Agent", f"Analysis generated using {source}"),
    ("05", "Reporting Agent", "Mission intelligence report generated")
]

for number, name, description in agents:
    with st.container(border=True):
        st.markdown(f"**{number} | {name}**")
        st.caption(description)

st.divider()

# Findings
st.subheader("Investigation Findings")

st.markdown(f"**Severity: {findings['severity']}**")
st.write(findings["status"])

for hypothesis in findings["hypotheses"]:
    st.markdown(f"- {hypothesis}")

with st.expander("Sensor deviation evidence"):
    st.json(findings["deviations"])

with st.expander("Raw telemetry data"):
    st.dataframe(df.tail(50), use_container_width=True)

st.divider()

# LLM report
st.subheader("AI Mission Intelligence Analysis")
st.markdown(analysis)

st.download_button(
    label="Download Mission Intelligence Report",
    data=report,
    file_name="orbit_mind_mission_report.md",
    mime="text/markdown"
)

st.download_button(
    label="Download Telemetry Dataset (CSV)",
    data=df.to_csv(index=False),
    file_name="orbit_mind_telemetry.csv",
    mime="text/csv"
)

st.divider()

st.caption(
    "ORBIT MIND | Autonomous AI Mission Analyst | "
    "Academic prototype using simulated telemetry"
)
