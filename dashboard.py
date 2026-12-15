"""Replay of one night: streamlit run dashboard.py"""

import io
from pathlib import Path

import pandas as pd
import streamlit as st

from sleep_sim.audio import binaural, write_wav
from sleep_sim.data import STAGES
from sleep_sim.device import FAULTS, run, simulate_biometrics
from sleep_sim.safety import Status

st.set_page_config(page_title="Sleep device simulation", layout="wide")
st.title("Sleep device simulation")
st.caption("Software simulation of the concept in the paper. No hardware or human trials.")

night = pd.read_csv(Path(__file__).parent / "results/example_night.csv")
last = len(night) - 1

with st.sidebar:
    fault = st.selectbox("Fault", FAULTS)
    start = st.slider("Fault starts at epoch", 0, last, last // 2)
    position = st.slider("Show epoch", 0, last, min(last // 2 + 10, last))
    wake = st.checkbox("Wake-up alarm near the end")

stages = night["predicted"].to_numpy()
readings = simulate_biometrics(stages, fault, start)
steps = run(stages, readings, wake_up_at=last - 20 if wake else None)
now = steps[position]

columns = st.columns(4)
columns[0].metric("Stage", now.stage)
columns[1].metric("Beat", f"{now.beat_hz:.0f} Hz" if now.beat_hz else "off")
columns[2].metric("Heart rate (simulated)", f"{readings[position].heart_rate:.0f}")
columns[3].metric("SpO2 (simulated)", f"{readings[position].spo2:.0f} %")
if now.status is Status.RUN:
    st.success("Stimulation allowed")
elif now.status is Status.HOLD:
    st.warning(f"On hold: {now.reason}")
else:
    st.error(f"Stopped until a person resets the device: {now.reason}")

hours = [i / 120 for i in range(len(steps))]
st.subheader("Sleep stage")
table = pd.DataFrame({"Hour": hours, "Expert": night["scored"], "Model": night["predicted"]})
st.line_chart(table, x="Hour", y=["Expert", "Model"])
st.caption(", ".join(f"{i} = {name}" for i, name in enumerate(STAGES)))
st.subheader("Beat frequency (Hz)")
st.line_chart(pd.DataFrame({"Hour": hours, "Beat": [s.beat_hz for s in steps]}), x="Hour", y="Beat")

if now.beat_hz:
    buffer = io.BytesIO()
    write_wav(buffer, binaural(now.beat_hz, 5))
    st.audio(buffer.getvalue(), format="audio/wav")
