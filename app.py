"""Streamlit demo for the trained GTSRB classifier."""

from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile

from PIL import Image, ImageOps
import streamlit as st
import torch

from train_detector import build_detector
from train_gtsrb import CLASSES, IMAGE_SIZE, TrafficSignCNN, preprocessing

CHECKPOINT = Path(__file__).resolve().parent / "models" / "gtsrb_classifier.pt"
PILOT_CHECKPOINT = CHECKPOINT.with_name("gtsrb_benign_detector.pt")
MAX_IMAGE_PIXELS = 12_000_000
SIGN_NAMES = (
    "Speed limit (20 km/h)", "Speed limit (30 km/h)", "Speed limit (50 km/h)",
    "Speed limit (60 km/h)", "Speed limit (70 km/h)", "Speed limit (80 km/h)",
    "End of speed limit (80 km/h)", "Speed limit (100 km/h)", "Speed limit (120 km/h)",
    "No passing", "No passing for vehicles over 3.5 t",
    "Right of way at the next intersection", "Priority road", "Yield", "Stop",
    "No vehicles", "Vehicles over 3.5 t prohibited", "No entry", "General warning",
    "Dangerous curve to the left", "Dangerous curve to the right", "Double curve",
    "Bumpy road", "Slippery road", "Road narrows on the right", "Road work",
    "Traffic signals", "Pedestrian crossing", "Children crossing", "Bicycles crossing",
    "Snow or ice", "Wild animals crossing", "End of speed and passing restrictions",
    "Turn right ahead", "Turn left ahead", "Ahead only", "Go straight or right",
    "Go straight or left", "Keep right", "Keep left", "Roundabout mandatory",
    "End of no passing", "End of no passing for vehicles over 3.5 t",
)


def decode_image(content):
    with Image.open(BytesIO(content), formats=("JPEG", "PNG")) as source:
        if source.width * source.height > MAX_IMAGE_PIXELS:
            raise ValueError("Choose an image with no more than 12 megapixels.")
        if getattr(source, "is_animated", False):
            raise ValueError("Choose a single-frame JPEG or PNG.")
        return ImageOps.exif_transpose(source).convert("RGB")


@st.cache_resource
def load_model():
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    if (checkpoint["classes"], checkpoint["image_size"]) != (CLASSES, IMAGE_SIZE):
        raise ValueError("Unexpected classifier checkpoint metadata.")
    model = TrafficSignCNN()
    model.load_state_dict(checkpoint["weights"], strict=True)
    return model.eval()


@torch.inference_mode()
def predict(model, image):
    tensor = preprocessing()(image).unsqueeze(0)
    scores = model(tensor).softmax(1)[0]
    values, indices = scores.topk(3)
    return [(int(index), float(value)) for index, value in zip(indices, values)]


def gradcam_overlay(model, image, preview, class_id):
    """Overlay positive contributions to the selected classifier logit."""
    tensor = preprocessing()(image).unsqueeze(0)
    with torch.enable_grad():
        # Explain the last ReLU activations before the final max pool.
        features = model.features[:-1](tensor)
        logits = model.classifier(model.features[-1](features))
        gradients, = torch.autograd.grad(logits[0, class_id], features)
        weights = gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * features).sum(dim=1, keepdim=True).relu().detach()

    peak = cam.amax().item()
    if peak <= 0 or not torch.isfinite(cam).all().item():
        return None

    resized = torch.nn.functional.interpolate(
        cam / peak, size=(preview.height, preview.width),
        mode="bilinear", align_corners=False,
    )
    alpha = (resized[0, 0] * 165).round().to(torch.uint8).numpy()
    mask = Image.frombytes("L", preview.size, alpha.tobytes())
    colour = Image.new("RGB", preview.size, (255, 88, 26))
    return Image.composite(colour, preview, mask)


@st.cache_resource
def load_pilot_detector():
    checkpoint = torch.load(PILOT_CHECKPOINT, map_location="cpu", weights_only=True)
    threshold = float(checkpoint["threshold"])
    if checkpoint["image_size"] != IMAGE_SIZE or not 0 <= threshold <= 1:
        raise ValueError("Unexpected pilot detector checkpoint metadata.")
    model = build_detector()
    model.load_state_dict(checkpoint["weights"], strict=True)
    return model.eval(), threshold


@torch.inference_mode()
def pilot_score(model, image):
    tensor = preprocessing()(image).unsqueeze(0)
    return model(tensor).reshape(()).sigmoid().item()


def show_pilot_result(image):
    st.subheader("Experimental edit check")
    st.caption("This CNN was tested on brightness and blur edits only.")
    try:
        model, threshold = load_pilot_detector()
    except (OSError, ValueError, TypeError, RuntimeError, KeyError, EOFError, BadZipFile):
        st.warning("The pilot detector couldn’t be loaded. The classifier result is shown above.")
        return

    score = pilot_score(model, image)
    if score > threshold:
        st.warning("Flagged for review by the pilot detector.")
    else:
        st.info("Below the pilot alert threshold.")
    st.caption(f"Detector score {score:.3f} · Alert threshold {threshold:.3f}")
    st.caption("On the held-out pilot, the detector caught 15.81% of edited images "
               "and flagged 6.63% of original images.")


def main():
    st.set_page_config(page_title="Traffic Sign Recognition")
    st.title("Traffic Sign Recognition")
    st.write("Upload a cropped image containing one traffic sign.")
    upload = st.file_uploader("Traffic sign image", type=("jpg", "jpeg", "png"), max_upload_size=8)
    if upload is None:
        return

    try:
        image = decode_image(upload.getvalue())
    except ValueError as exc:
        st.error(str(exc))
        return
    except (OSError, Image.DecompressionBombError):
        st.error("This image couldn’t be read. Choose a valid JPEG or PNG.")
        return

    try:
        model = load_model()
    except (OSError, ValueError, RuntimeError, KeyError, EOFError, BadZipFile):
        st.error("The classifier couldn’t be loaded. Check the deployed model file.")
        return

    predictions = predict(model, image)
    index, score = predictions[0]
    st.subheader(SIGN_NAMES[index])
    st.caption(f"GTSRB class {index} · Model score {score:.1%}")

    scale = min(3, 380 / max(image.size))
    size = tuple(max(1, round(side * scale)) for side in image.size)
    preview = image.resize(size, Image.Resampling.BILINEAR)
    if st.checkbox("Show Grad-CAM heatmap", value=True):
        overlay = gradcam_overlay(model, image, preview, index)
        if overlay is None:
            st.image(preview, caption="Uploaded crop")
            st.caption("Grad-CAM found no positive contributions to display for this prediction.")
        else:
            original_col, heatmap_col = st.columns(2)
            original_col.image(preview, caption="Uploaded crop")
            heatmap_col.image(overlay, caption=f"Grad-CAM · {SIGN_NAMES[index]}")
            st.caption("Warmer regions contributed positively to the classifier’s prediction.")
    else:
        st.image(preview, caption="Uploaded crop")
    with st.expander("Other predictions"):
        for alternative, value in predictions[1:]:
            st.write(f"{SIGN_NAMES[alternative]} · {value:.1%}")
    st.divider()
    show_pilot_result(image)


if __name__ == "__main__":
    main()
