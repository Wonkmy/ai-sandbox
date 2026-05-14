import streamlit as st
from datetime import datetime

st.title("打卡记录")
st.set_page_config(
    page_title="My Tool",
    page_icon="🔥",
    layout="wide"
)
hide = """
<style>
[data-testid="stToolbar"] {display: none;}
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
</style>
"""

st.markdown(hide, unsafe_allow_html=True)


if "records" not in st.session_state:
    st.session_state.records = []

if st.button("打卡"):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    st.session_state.records.append(now)

st.write("打卡记录")

for r in st.session_state.records:
    st.write(r)