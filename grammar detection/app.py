import difflib
import os
import streamlit as st
from grammar_checker import LM, DEMO, check, transformer_correct, load_transformer

st.set_page_config(page_title="Grammar & Typo Checker", page_icon="✍️")


@st.cache_resource
def load_lm():
    if os.path.exists("big.txt"):
        return LM(open("big.txt", encoding="utf8").read())
    return LM(DEMO)


@st.cache_resource
def get_transformer():
    load_transformer()  # downloads the model the first time
    return True


def show_changes(original, corrected):
    """Word-level diff: ~~old~~ -> **new**"""
    a, b = original.split(), corrected.split()
    out = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b).get_opcodes():
        if tag == "equal":
            out.append(" ".join(a[i1:i2]))
        else:
            if i2 > i1:
                out.append("~~" + " ".join(a[i1:i2]) + "~~")
            if j2 > j1:
                out.append("**" + " ".join(b[j1:j2]) + "**")
    return " ".join(out)


st.title("✍️ Grammar & Typo Checker")

mode = st.radio(
    "Mode",
    ["Transformer (accurate, rewrites whole sentences)", "Statistical (fast, rule-based)"],
    help="The transformer mode downloads a model the first time you use it.",
)

text = st.text_area("Type or paste your text", height=160,
                    placeholder="I don't want no food. She dont likes apples.")

if st.button("Check", type="primary") and text.strip():
    if mode.startswith("Transformer"):
        with st.spinner("Loading model (first time only) and correcting..."):
            get_transformer()
            fixed = transformer_correct(text)
        if fixed.strip() == text.strip():
            st.success("No problems found.")
        else:
            st.subheader("Corrected text")
            st.success(fixed)
            st.subheader("What changed")
            st.markdown(show_changes(text, fixed))
    else:
        issues, fixed = check(text, load_lm())
        if not issues:
            st.success("No problems found.")
        else:
            st.subheader("Corrected text")
            st.success(fixed)
            st.subheader(f"{len(issues)} issue(s)")
            st.table([
                {"Word": old, "Suggestion": new or "(delete)", "Reason": why}
                for _, old, new, why in issues
            ])
