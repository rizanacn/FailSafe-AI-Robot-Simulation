"""Streamlit dashboard: Section A (simulation) + Section B (AI intelligence panel). Run: streamlit run dashboard.py"""
import os, time
import streamlit as st, pandas as pd, matplotlib.pyplot as plt
from core import *

st.set_page_config("FailSafe", layout="wide"); ss = st.session_state
if "sim" not in ss: ss.sim, ss.run = Sim(failsafe=True, model=load_model()), False
def reset(): ss.sim, ss.run = Sim(failsafe=ss.fs, model=load_model()), False
sim = ss.sim; st.title("🤖 FailSafe – AI-Based Self-Recovering Robot")
if sim.model is None: st.error("No model found. Run `python train.py` first.")
sb = st.sidebar; ss.fs = sb.toggle("FailSafe AI", True, key="fs_t"); sim.failsafe = ss.fs
speed = sb.slider("Speed (steps/s)", 1, 10, 4)
c1, c2 = sb.columns(2)
if c1.button("▶ / ⏸"): ss.run = not ss.run
if c2.button("Reset"): reset(); st.rerun()
kind = sb.selectbox("Failure", ["block", "dynamic", "deadend", "slip", "loop", "goal"])
if sb.button("🚨 SIMULATE FAILURE", type="primary"): sim.inject(kind)
live, ev = st.tabs(["Live demo", "Evaluation"])
with live:
    if ss.run: sim.step()
    a, b = st.columns([3, 2])
    with a:
        st.subheader("Section A – Robot simulation"); fig, ax = plt.subplots(figsize=(7.5, 4.5))
        ax.imshow(~sim.truth, cmap="gray", vmin=-.5, vmax=1.2)
        for c in sim.hidden: ax.add_patch(plt.Rectangle((c[0]-.5, c[1]-.5), 1, 1, color="red"))
        if sim.plan: ax.plot(*zip(sim.pos, *sim.plan), "b--")
        ax.plot(*sim.goal, "g*", ms=22); ax.plot(*sim.pos, "ro" if sim.fault else "ko", ms=16); ax.axis("off")
        st.pyplot(fig); plt.close(fig)
    with b:
        st.subheader("Section B – AI intelligence panel")
        m = st.columns(2); m[0].metric("Robot status", sim.status); m[1].metric("Detected failure", sim.pred[0])
        m[0].metric("AI confidence", f"{sim.pred[1]:.0%}"); m[1].metric("Recovery attempts", sim.attempts)
        st.markdown("**AI decision log**"); st.code("\n".join(sim.log[-10:]) or "—")
with ev:
    st.write("Run `python train.py` then `python evaluate.py` to produce these results.")
    if os.path.exists("results/evaluation.csv"): st.dataframe(pd.read_csv("results/evaluation.csv"))
    if os.path.exists("results/confusion_matrix.png"): st.image("results/confusion_matrix.png")
if ss.run and sim.status not in END: time.sleep(1 / speed); st.rerun()
