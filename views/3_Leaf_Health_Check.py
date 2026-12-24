"""Leaf health check"""

import streamlit as st
from PIL import Image, UnidentifiedImageError

from utils.leaf_analysis import SYMPTOMS, LeafImageError, analyze_leaf
from utils.ui import hbar, header, show

Image.MAX_IMAGE_PIXELS = 60_000_000

header("🍃 Leaf health check", "Upload a photo of one leaf. The app measures discoloured areas and lists what could cause them.")
st.info("This measures colours. It is not a trained disease model and cannot confirm a disease.", icon="ℹ️")

left, right = st.columns([2, 3], gap="large")
with left:
    file = st.file_uploader("Leaf photo", type=["jpg", "jpeg", "png", "webp"])
    st.caption("Use daylight, fill the frame with one leaf, and choose a plain background. The app does not save the photo.")

if file is None:
    right.markdown("**You will see:** how much of the leaf is still green, where the marks are, and what to check next.")
    st.stop()

try:
    image = Image.open(file)
    image.load()
    result = analyze_leaf(image)
except LeafImageError as e:
    left.error(str(e))
    st.stop()
except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError, Image.DecompressionBombWarning):
    left.error("This file could not be opened as a photo. Try a JPG or PNG.")
    st.stop()

with left:
    st.image(result["overlay"], caption="Marked areas: yellow, brown (red), rust (orange), white (blue)", width="stretch")

with right:
    a, b = st.columns(2)
    a.metric("Still green", f"{result['green']:.0f}%")
    b.metric("Discoloured", f"{result['affected']:.0f}%")
    shares = result["shares"]
    names = {"yellow": "Yellow", "brown": "Brown or dead", "rust": "Rust-orange", "white": "White"}
    show(hbar([names[k] for k in shares], shares.values(), "Share of the leaf", [f"{v:.1f}%" for v in shares.values()], 260), "shares")
    for key in result["findings"]:
        info = SYMPTOMS[key]
        with st.container(border=True):
            st.subheader(info["title"])
            if info["causes"]:
                st.markdown("**Possible causes**\n" + "\n".join(f"- {c}" for c in info["causes"]))
            st.markdown(f"**What to do:** {info['action']}")
