from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from PIL import Image


MODEL_PATH = "best.pt"
BACKBONE = "efficientnet_b0"
IMG_SIZE = 380
N_CLASSES = 5
DROP_RATE = 0.35
DROP_PATH_RATE = 0.2

TEMPERATURE = 1.2557
T_AUTOMATED = 0.90
T_TECHNICIAN = 0.70

MC_PASSES = 30
ESS_PASSES = 10
ESS_TOPK = 0.20

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

CLASS_NAMES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]
CLASS_DESC = [
    "No visible diabetic retinopathy",
    "Microaneurysms only",
    "More than microaneurysms, less than severe",
    "Extensive haemorrhages or venous beading",
    "Neovascularisation or vitreous haemorrhage",
]


st.set_page_config(page_title="Eye Check", page_icon="eye", layout="wide",
                   initial_sidebar_state="collapsed")


class DRNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model(BACKBONE, pretrained=False, num_classes=0,
                                          drop_path_rate=DROP_PATH_RATE)
        self.head_drop = nn.Dropout(p=DROP_RATE)
        self.fc = nn.Linear(self.backbone.num_features, N_CLASSES)

    def forward(self, x):
        return self.fc(self.head_drop(self.backbone(x)))


def crop_black_border(img, tol=7):
    grey = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    mask = grey > tol
    if mask.sum() == 0:
        return img
    rows, cols = np.where(mask)
    return img[rows.min():rows.max() + 1, cols.min():cols.max() + 1]


def clahe_rgb(img, clip=2.0, grid=8):
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid)).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2RGB)


def preprocess(rgb):
    img = crop_black_border(rgb)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    return clahe_rgb(img)


def to_tensor(img):
    x = img.astype(np.float32) / 255.0
    x = (x - np.array(MEAN, np.float32)) / np.array(STD, np.float32)
    return torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0)


@st.cache_resource(show_spinner="Loading model...")
def load_model(path):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = DRNet().to(dev)
    blob = torch.load(path, map_location=dev, weights_only=True)
    model.load_state_dict(blob["model"])
    model.eval()
    return model, dev, blob.get("val_qwk"), blob.get("epoch")


def enable_mc_dropout(model):
    model.eval()
    n = 0
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()
            n += 1
    return n


def apply_T(probs, T):
    logp = np.log(np.clip(probs, 1e-12, 1.0)) / T
    e = np.exp(logp - logp.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def mc_predict(model, x, dev, passes):
    enable_mc_dropout(model)
    runs = []
    with torch.no_grad():
        for _ in range(passes):
            logits = model(x.to(dev))
            runs.append(torch.softmax(logits, 1).cpu().numpy()[0])
    return np.stack(runs)


def uncertainty(runs):
    eps = 1e-12
    mean = runs.mean(0)
    pred_ent = float(-(mean * np.log(mean + eps)).sum())
    exp_ent = float(-(runs * np.log(runs + eps)).sum(1).mean())
    k = int(mean.argmax())
    return {"predictive_entropy": pred_ent,
            "mutual_information": pred_ent - exp_ent,
            "pred_std": float(runs[:, k].std())}


class GradCAM:
    def __init__(self, model):
        self.model = model
        self.layer = self._last_conv()
        self.acts = None
        self.grads = None
        self._h = [self.layer.register_forward_hook(self._fwd),
                   self.layer.register_full_backward_hook(self._bwd)]

    def _last_conv(self):
        last = None
        for m in self.model.backbone.modules():
            if isinstance(m, nn.Conv2d):
                last = m
        return last

    def _fwd(self, m, i, o):
        self.acts = o.detach()

    def _bwd(self, m, gi, go):
        self.grads = go[0].detach()

    def remove(self):
        for h in self._h:
            h.remove()

    def __call__(self, x, class_idx=None):
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        probs = torch.softmax(logits, 1)
        k = int(probs.argmax(1)) if class_idx is None else int(class_idx)
        logits[0, k].backward()
        w = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self.acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0]
        cam = cam - cam.min()
        d = cam.max()
        cam = cam / d if d > 0 else cam
        return cam.detach().cpu().numpy(), k


def _pearson(a, b):
    a, b = a.ravel(), b.ravel()
    a, b = a - a.mean(), b - b.mean()
    d = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / d) if d > 0 else 0.0


def _topk_iou(a, b, frac):
    k = max(1, int(frac * a.size))
    ia = set(np.argpartition(a.ravel(), -k)[-k:].tolist())
    ib = set(np.argpartition(b.ravel(), -k)[-k:].tolist())
    return len(ia & ib) / len(ia | ib)


def mc_gradcam(model, x, dev, passes, topk):
    enable_mc_dropout(model)
    cam_fn = GradCAM(model)
    xd = x.to(dev)
    try:
        cam0, k0 = cam_fn(xd)
        maps = [cam0]
        for _ in range(passes - 1):
            c, _ = cam_fn(xd, class_idx=k0)
            maps.append(c)
    finally:
        cam_fn.remove()
    maps = np.stack(maps)
    pairs = list(combinations(range(len(maps)), 2))
    corr = [_pearson(maps[i], maps[j]) for i, j in pairs]
    iou = [_topk_iou(maps[i], maps[j], topk) for i, j in pairs]
    return {"mean_map": maps.mean(0),
            "ess_corr": float(np.clip(np.mean(corr), 0, 1)),
            "ess_iou": float(np.mean(iou)),
            "ess_corr_min": float(np.min(corr))}


def heatmap_only(cam):
    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    return cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)


def overlay(rgb, cam, alpha=0.75):
    heat = heatmap_only(cam).astype(np.float32)
    w = (alpha * np.clip(cam, 0, 1) ** 0.8)[..., None]
    return np.uint8(np.clip(rgb.astype(np.float32) * (1 - w) + heat * w, 0, 255))


def hotspot_box(cam, frac=0.90):
    mask = (cam >= frac * cam.max()).astype(np.uint8)
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def mark_hotspot(rgb, cam):
    out = rgb.copy()
    box = hotspot_box(cam)
    if box is not None:
        x0, y0, x1, y1 = box
        pad = 14
        x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
        x1, y1 = min(out.shape[1] - 1, x1 + pad), min(out.shape[0] - 1, y1 + pad)
        cv2.rectangle(out, (x0, y0), (x1, y1), (255, 255, 0), 3)
    return out


def recommend(conf, t_auto, t_tech):
    if conf >= t_auto:
        return ("AUTOMATED", "Automated grading acceptable",
                "Confidence is in the band where the system graded 96.1% of test cases "
                "correctly. No human review required for routine screening.", "success")
    if conf >= t_tech:
        return ("TECHNICIAN REVIEW", "Send to a trained technician",
                "Confidence is in the middle band, where accuracy on the test set was "
                "81.2%. A trained reader should confirm the grade.", "warning")
    return ("SPECIALIST REVIEW", "Refer to an ophthalmologist",
            "Confidence is low. In this band the system was correct only 53.8% of the "
            "time on the test set, so the grade below should not be relied on.", "error")


# ----------------------------------------------------------------- UI

GRADE_TITLE = ["No diabetic retinopathy seen",
               "Very early changes",
               "Moderate changes",
               "Severe changes",
               "Advanced changes"]

GRADE_DESC = ["The retina looks clear in this photo.",
              "A few tiny spots are visible. This is the earliest sign.",
              "More than the earliest changes, but not yet severe.",
              "Widespread bleeding or changes in the blood vessels.",
              "New fragile blood vessels have grown. This is the most serious stage."]

with st.sidebar:
    st.subheader("Advanced settings")
    st.caption("For the project demonstration. Everyday users can leave these alone.")
    model_path = st.text_input("Checkpoint path", MODEL_PATH)
    mc_passes = st.slider("MC Dropout passes", 5, 50, MC_PASSES, 5)
    ess_passes = st.slider("Grad-CAM passes", 4, 20, ESS_PASSES, 2)
    temperature = st.number_input("Temperature", 0.05, 10.0, TEMPERATURE, 0.0001,
                                  format="%.4f")
    t_auto = st.slider("Automated above", 0.50, 0.99, T_AUTOMATED, 0.01)
    t_tech = st.slider("Technician above", 0.30, 0.95, T_TECHNICIAN, 0.01)
    st.caption("Temperature was fitted on a held-out calibration split. The two "
               "thresholds come from the tiered referral analysis on the test split.")

st.title("Eye Check - Diabetic Retinopathy Screening")
st.caption("Upload a retina photo and get an instant check, with a picture of where "
           "the system looked. Student research tool, not a doctor.")

if not Path(model_path).exists():
    st.error("Model file not found at '%s'. Put best.pt next to app.py." % model_path)
    st.stop()

model, dev, val_qwk, epoch = load_model(model_path)

up = st.file_uploader("Upload the retina photograph",
                      type=["png", "jpg", "jpeg", "tif", "tiff"])

if up is None:
    st.info("Choose a fundus (retina) image to begin. Nothing is saved - the photo "
            "stays on this computer and is gone when you close the page.")
    st.stop()

rgb_raw = np.array(Image.open(up).convert("RGB"))
img = preprocess(rgb_raw)
x = to_tensor(img)

with st.spinner("Checking the photo..."):
    runs = mc_predict(model, x, dev, mc_passes)
    probs_mc = runs.mean(0)
    probs_cal = apply_T(probs_mc, temperature)
    pred = int(probs_cal.argmax())
    conf = float(probs_cal.max())
    unc = uncertainty(runs)
    cam = mc_gradcam(model, x, dev, ess_passes, ESS_TOPK)

CLINICAL = [
    "No signs of diabetic retinopathy were found in this photo. Carry on with "
    "routine screening at whatever interval the doctor has advised.",
    "Only the earliest changes were found. This normally means continued "
    "monitoring rather than treatment, but the result should be confirmed.",
    "Moderate changes were found. Someone with these signs should be seen by an "
    "eye doctor.",
    "Severe changes were found. This needs an eye doctor's attention.",
    "Advanced changes were found. This is the most serious stage and needs prompt "
    "attention from an eye doctor.",
]

if conf >= t_auto:
    word = "Very sure"
    tier = "Automated grading"
    tier_msg = ("The system is confident enough for this grade to stand on its own. "
                "In testing, answers in this band were correct about 96 times out "
                "of 100.")
    tier_kind = "success"
elif conf >= t_tech:
    word = "Fairly sure"
    tier = "Technician check"
    tier_msg = ("A trained eye-care worker should confirm this grade. In testing, "
                "answers in this band were correct about 81 times out of 100.")
    tier_kind = "warning"
else:
    word = "Not sure"
    tier = "Specialist check"
    tier_msg = ("The system could not read this photo reliably, so the grade above "
                "should not be relied on. In testing, answers in this band were "
                "correct only about 54 times out of 100.")
    tier_kind = "error"

if pred == 0 and conf < t_tech:
    tier_msg += (" In particular, it cannot confirm that this retina is clear - "
                 "a person should look at this photo.")

clinical = CLINICAL[pred]
clin_kind = "success" if pred == 0 else ("warning" if pred == 1 else "error")

st.divider()

a, b = st.columns([2, 1])
with a:
    st.subheader("What was found")
    st.markdown("## %s" % GRADE_TITLE[pred])
    st.write(GRADE_DESC[pred])
with b:
    st.subheader("How sure the system is")
    st.markdown("## %d%%" % round(100 * conf))
    st.write("**%s**" % word)
    st.progress(min(1.0, conf))

c1, c2 = st.columns(2)
with c1:
    st.subheader("Can the grade be trusted?")
    getattr(st, tier_kind)("**%s**  \n%s" % (tier, tier_msg))
    st.caption("This depends only on how certain the system is, not on what it found. "
               "It answers whether a person needs to check the machine's work.")
with c2:
    st.subheader("What it means for the patient")
    getattr(st, clin_kind)(clinical)
    st.caption("This depends only on the grade that was found, not on how certain the "
               "system is. A confident reading of a serious grade still needs a doctor.")

# ---------------- Explainable AI ----------------

st.divider()
st.header("Why the system gave this answer")
st.write("A result on its own is hard to trust. The pictures below open up the "
         "decision: they show which parts of the retina the system actually used, "
         "and how steady that choice was.")

e1, e2, e3 = st.columns(3)
with e1:
    st.markdown("**1. The photo, cleaned up**")
    st.image(img, use_container_width=True)
    st.caption("Dark edges removed, size standardised and contrast improved so small "
               "details show up.")
with e2:
    st.markdown("**2. Attention map**")
    st.image(heatmap_only(cam["mean_map"]), use_container_width=True)
    st.caption("Built with Grad-CAM. Red means a region pushed the decision hardest; "
               "blue means it barely mattered.")
with e3:
    st.markdown("**3. Map over the photo**")
    st.image(overlay(img, cam["mean_map"]), use_container_width=True)
    st.caption("The two combined, so you can see which part of the retina the red "
               "area falls on.")

st.image(mark_hotspot(overlay(img, cam["mean_map"]), cam["mean_map"]), width=430,
         caption="The yellow box marks the single strongest region the system used.")

st.info("**How to read this.** If the red area sits on the retina itself - near the "
        "vessels, the dark spots or the optic disc - the system looked somewhere "
        "sensible. If it sits on the black edge of the photo, on a bright camera "
        "reflection, or scattered all over, treat the answer with suspicion even when "
        "the confidence is high. This check is the point of explainable AI: it lets a "
        "person audit the machine instead of taking its word.")

st.subheader("How steady was the explanation")
ess = cam["ess_corr"]
sb1, sb2 = st.columns([1, 2])
with sb1:
    st.metric("Explanation Stability Score", "%.3f" % ess)
    st.progress(min(1.0, max(0.0, ess)))
with sb2:
    if ess >= 0.90:
        st.write("The system was shown this photo **%d times with small random changes "
                 "inside the network**, and each time it looked at almost exactly the "
                 "same place. The explanation above is steady." % ess_passes)
    elif ess >= 0.70:
        st.write("Across **%d passes** the attention moved around somewhat. The "
                 "explanation is broadly consistent but not fixed." % ess_passes)
    else:
        st.write("Across **%d passes** the attention jumped between different regions. "
                 "The system did not settle on one area, so the picture above is only "
                 "one of several it might have produced." % ess_passes)
    st.caption("ESS is the average agreement between the %d attention maps. It is "
               "reported for transparency. In our evaluation it did not predict "
               "mistakes better than confidence did (AUROC 0.59 against 0.80), so it "
               "does not change the advice above - and we report that openly rather "
               "than claiming otherwise." % ess_passes)

# ---------------- technical ----------------

st.divider()
with st.expander("Show the technical details"):
    st.markdown("**Class probabilities** (after MC averaging and temperature scaling)")
    st.bar_chart(pd.DataFrame({"probability": probs_cal}, index=CLASS_NAMES))

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Uncertainty** (%d MC Dropout passes)" % mc_passes)
        st.write({"predictive entropy": round(unc["predictive_entropy"], 4),
                  "mutual information": round(unc["mutual_information"], 4),
                  "std of predicted class": round(unc["pred_std"], 4),
                  "raw confidence (before T)": round(float(probs_mc.max()), 4),
                  "calibrated confidence": round(conf, 4)})
        st.caption("Predictive entropy is total uncertainty. Mutual information is the "
                   "part the model itself contributes, as opposed to the image.")
    with c2:
        st.markdown("**Explanation stability** (%d Grad-CAM passes)" % ess_passes)
        st.write({"ESS - mean correlation": round(cam["ess_corr"], 4),
                  "ESS - top-20% IoU": round(cam["ess_iou"], 4),
                  "ESS - worst pair": round(cam["ess_corr_min"], 4)})
        st.caption("Grad-CAM is computed inside each stochastic pass, not once on a "
                   "fixed model, so these numbers describe how reproducible the "
                   "explanation is.")

    st.markdown("**Model**")
    st.write({"architecture": "EfficientNet-B0, transfer learning",
              "checkpoint epoch": epoch, "validation QWK": val_qwk,
              "running on": dev, "temperature": temperature,
              "test accuracy": 0.8091, "test QWK": 0.8916})

st.divider()
st.caption("This is a student research project. It has not been approved for medical "
           "use and it can be wrong. Always see a qualified eye doctor for a real "
           "diagnosis.")
