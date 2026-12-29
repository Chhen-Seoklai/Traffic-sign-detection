from pathlib import Path

import streamlit as st
from PIL import Image, ImageOps
from ultralytics import YOLO

MODEL_PATH = Path(__file__).parent / "best.pt"

# The 21 classes, grouped for display: model name -> readable name
GROUPS = {
    "⛔ Prohibition": {
        "stop": "Stop",
        "do_not_enter": "Do not enter",
        "do_not_stop": "No stopping",
        "no_parking": "No parking",
        "do_not_turn_l": "No left turn",
        "do_not_turn_r": "No right turn",
        "do_not_u_turn": "No U-turn",
    },
    "⚠️ Warning": {
        "warning": "General warning",
        "ped_crossing": "Pedestrian crossing",
        "ped_zebra_cross": "Zebra crossing",
        "railway_crossing": "Railway crossing",
        "t_intersection_l": "T-junction (left)",
    },
    "🚦 Lights": {
        "traffic_light": "Traffic light",
        "red_light": "Red light",
        "yellow_light": "Yellow light",
        "green_light": "Green light",
    },
    "↪️ Direction": {
        "enter_left_lane": "Enter left lane",
        "left_right_lane": "Left or right lane",
        "u_turn": "U-turn",
    },
    "ℹ️ Information": {
        "parking": "Parking",
        "bus_stop": "Bus stop",
    },
}
LABELS = {key: label for group in GROUPS.values() for key, label in group.items()}

st.set_page_config(page_title="Traffic Sign Detection", page_icon="🚦", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 2.5rem; max-width: 1150px;}
.sign {padding: 6px 10px; margin-bottom: 6px; border-radius: 8px; font-size: 0.9rem;
       border: 1px solid rgba(128, 128, 128, 0.25);}
.sign.found {background: #1e8e5a; border-color: #1e8e5a; color: white; font-weight: 600;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource  # load the model only once
def load_model():
    return YOLO(MODEL_PATH)


st.title("🚦 Traffic Sign Detection")
st.caption("YOLO11n · 21 kinds of traffic signs and lights")

if not MODEL_PATH.exists():
    st.error("best.pt not found. Put your trained model in the same folder as app.py.")
    st.stop()
model = load_model()

with st.sidebar:
    st.header("Settings")
    conf = st.slider("Confidence threshold", 0.05, 0.95, 0.50, 0.05,
                     help="Only detections at least this certain are shown.")


def best_score(result):
    return max((float(b.conf) for b in result.boxes), default=0.0)


def detect(image):
    """A sign that fills most of the photo is easy to miss, so if the model is unsure,
    try again with some empty space around the picture."""
    result = model.predict(image, conf=conf, verbose=False)[0]
    picture = result.plot()[..., ::-1]  # plot() gives BGR, Streamlit needs RGB
    if best_score(result) >= 0.70:
        return result, picture
    w, h = image.size
    left, top = w // 4, h // 4
    padded = Image.new("RGB", (w + 2 * left, h + 2 * top), (114, 114, 114))
    padded.paste(image, (left, top))
    second = model.predict(padded, conf=conf, verbose=False)[0]
    if len(second.boxes) >= len(result.boxes) and best_score(second) > best_score(result):
        # cut the empty space off again before showing it
        return second, second.plot()[top:top + h, left:left + w, ::-1]
    return result, picture


def detect_image(file):
    """Show the result and return {class name: best confidence}."""
    image = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    result, picture = detect(image)
    found = {}
    for b in result.boxes:
        name = result.names[int(b.cls)]
        found[name] = max(found.get(name, 0), float(b.conf))
    left, right = st.columns([3, 2], gap="large")
    left.image(picture)
    with right:
        show_found(found)
    return found


def show_found(found):
    st.subheader("Result")
    if not found:
        st.warning("**No supported sign found.** It may not be one of the 21 signs, "
                   "or the photo is hard to read.")
    for name, score in sorted(found.items(), key=lambda x: -x[1]):
        note = "" if score >= 0.70 else " · not sure, please check"
        st.progress(score, text=f"**{LABELS.get(name, name)}** · {score:.0%}{note}")


def show_classes(found):
    st.divider()
    st.subheader("Signs the model knows (21)")
    st.caption("Green = found in your picture.")
    for column, (group, signs) in zip(st.columns(len(GROUPS)), GROUPS.items()):
        cards = "".join(
            f'<div class="sign{" found" if key in found else ""}">{label}</div>'
            for key, label in signs.items())
        column.markdown(f"**{group}**")
        column.markdown(cards, unsafe_allow_html=True)


st.info("This app only knows the **21 signs** listed below. Any other sign may be "
        "missed or given the wrong name.")

found = {}
file = st.file_uploader("Upload a picture", type=["jpg", "jpeg", "png"])
if file:
    found = detect_image(file)
show_classes(found)