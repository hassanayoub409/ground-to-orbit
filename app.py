"""Streamlit app: Ground to Orbit. Can a network that learned from everyday photos read satellite images?

Run with:  streamlit run app.py
"""
import base64
import io
import json

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from src import data, theme
from src.analysis import class_activation_map, features_and_logits, load_weights_npz, softmax
from src.mapping import area_km2, center_square, classify_tiles, cut_tiles, match_colours, to_tile
from src.model import data_augmenter, imagenet_classifier, imagenet_top_labels, landuse_model
from src.paths import MODELS_DIR, SCENES_DIR

st.set_page_config(page_title="Ground to Orbit", page_icon="🛰️", layout="wide")
st.markdown(theme.CSS, unsafe_allow_html=True)

NEEDED = ["results.json", "gallery.npz", "finetuned_weights.npz", "frozen_head.npz", "scratch_weights.npz"]
METHOD_KEYS = list(theme.METHODS)
METHOD_SHORT = [theme.METHODS[m]["short"] for m in METHOD_KEYS]
METHOD_COLOURS = [theme.METHODS[m]["colour"] for m in METHOD_KEYS]


# ------------------------------------------------------------------ loading
@st.cache_data
def load_results():
    return json.loads((MODELS_DIR / "results.json").read_text())


@st.cache_data
def load_gallery():
    g = np.load(MODELS_DIR / "gallery.npz")
    return {k: g[k] for k in g.files}


@st.cache_data
def load_scenes():
    index = SCENES_DIR / "scenes.json"
    return json.loads(index.read_text()) if index.exists() else []


@st.cache_resource(show_spinner="Loading the trained networks (the first time also downloads ImageNet weights)...")
def load_models():
    tuned = landuse_model(weights=None)
    load_weights_npz(tuned, MODELS_DIR / "finetuned_weights.npz")
    scratch = landuse_model(weights=None, base_training=True)
    load_weights_npz(scratch, MODELS_DIR / "scratch_weights.npz")
    frozen = landuse_model(weights="imagenet")       # the untouched ImageNet base...
    load_weights_npz(frozen.get_layer("classifier"), MODELS_DIR / "frozen_head.npz")  # ...plus the stage-1 head
    return {"finetuned": tuned, "frozen": frozen, "scratch": scratch}


@st.cache_resource(show_spinner="Loading the original ImageNet MobileNetV2...")
def load_imagenet():
    return imagenet_classifier()


if not all((MODELS_DIR / f).exists() for f in NEEDED):
    st.title("Ground to Orbit")
    st.error("The trained model files are missing from the `models/` folder.")
    st.markdown("Train them for free on Google Colab with `notebooks/train_on_colab.ipynb`, then copy the five files "
                "from `trained_models.zip` (" + ", ".join(f"`{f}`" for f in NEEDED) + ") into `models/`. "
                "The README has step-by-step instructions.")
    st.stop()

results, gallery, scenes = load_results(), load_gallery(), load_scenes()
models = load_models()
CLASSES = results["classes"]
NAME = dict(zip(CLASSES, results["display_names"]))
DISPLAY = [NAME[c] for c in CLASSES]
CLASS_COLOURS = [theme.CLASS_COLOUR[c] for c in CLASSES]
cfg, info = results["config"], results["models"]
n_base = int((~gallery["is_error_pick"]).sum())


# ------------------------------------------------------------------ helpers
def pct(x, digits=1):
    return f"{100 * x:.{digits}f}%"


def enlarge(tile, size=256):
    return np.asarray(Image.fromarray(tile).resize((size, size), Image.NEAREST))


def heat_overlay(tile, cam, size=256):
    base = np.asarray(Image.fromarray(tile).resize((size, size), Image.BICUBIC)).astype(float) * 0.75
    heat = np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize((size, size), Image.BICUBIC)) / 255.0
    a = (0.8 * heat)[..., None]
    return (base * (1 - a) + np.array([0xFF, 0xD1, 0x6A]) * a).astype(np.uint8)


def data_url(arr, max_side=900, quality=85):
    img = Image.fromarray(arr)
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def swatch(cls):
    return f'<span class="swatch" style="background:{theme.CLASS_COLOUR[cls]}"></span>'


def stat(value, label, colour):
    return f'<div class="stat" style="--c:{colour}"><div class="v">{value}</div><div class="l">{label}</div></div>'


def styled(chart):
    return (chart.configure_axis(labelColor=theme.MUTED, titleColor=theme.MUTED, gridColor=theme.GRID,
                                 domainColor=theme.GRID, tickColor=theme.GRID, labelFontSize=12, titleFontSize=12)
            .configure_legend(labelColor=theme.INK, titleColor=theme.MUTED, labelFontSize=12)
            .configure_view(strokeWidth=0))


def class_scale():
    return alt.Scale(domain=DISPLAY, range=CLASS_COLOURS)


def method_scale():
    return alt.Scale(domain=METHOD_SHORT, range=METHOD_COLOURS)


@st.cache_data(show_spinner=False)
def analyse(tile):
    """Probabilities from all three models and the fine-tuned model's feature map, for one 64x64 tile."""
    x = data.to_model_input(tile[None]).numpy()
    out = {}
    for name, model in models.items():
        feats, logits = features_and_logits(model, x)
        out[name] = (softmax(logits)[0], feats[0])
    return out


@st.cache_data(show_spinner=False)
def imagenet_guess(tile):
    return imagenet_top_labels(load_imagenet(), data.to_model_input(tile[None]), top=3)[0]


@st.cache_data(show_spinner=False)
def augmented_predictions(tile, seed):
    import tensorflow as tf
    tf.random.set_seed(seed)
    augment = data_augmenter()
    x = data.to_model_input(np.repeat(tile[None], 8, axis=0))
    variants = augment(x, training=True).numpy()
    probs = softmax(models["finetuned"](variants, training=False).numpy())
    return np.clip(variants, 0, 255).astype(np.uint8), probs


@st.cache_data(show_spinner=False)
def map_region(image, tile_px, stride, model_name, colour_match):
    if colour_match:
        image = match_colours(image, results["channel_mean"], results["channel_std"])
    tiles, rows, cols = cut_tiles(image, tile_px, stride)
    return classify_tiles(models[model_name], tiles), rows, cols, image


# ------------------------------------------------------------------ header
st.markdown(
    '<div class="hero"><span class="tag">Transfer learning · Sentinel-2 · MobileNetV2</span>'
    "<h1>Ground to Orbit</h1>"
    "<p>MobileNetV2 learned to see from 1.3 million everyday photos taken on the ground. Can that knowledge read the "
    "Earth from 786 km up? This app maps land use in satellite images and measures what the ImageNet pre-training "
    "is actually worth.</p></div>", unsafe_allow_html=True)

if cfg.get("fake_data") or cfg.get("smoke") or cfg.get("max_per_class"):
    st.warning("These model files come from a quick pipeline check (tiny data, one epoch), not a real training run. "
               "Train the real models (see the README) before trusting any number in this app.")

s1, s2, s3, s4 = st.columns(4)
s1.markdown(stat(pct(info["finetuned"]["test_accuracy"]), "Fine-tuned (the assignment's recipe)", theme.GREEN),
            unsafe_allow_html=True)
s2.markdown(stat(pct(info["frozen"]["test_accuracy"]), "Frozen ImageNet features + new head", theme.AMBER),
            unsafe_allow_html=True)
s3.markdown(stat(pct(info["scratch"]["test_accuracy"]), "Same network, trained from scratch", theme.RED),
            unsafe_allow_html=True)
s4.markdown(stat(f"{cfg['test']:,}", "test tiles never seen in training (accuracy above)", theme.SLATE),
            unsafe_allow_html=True)
st.write("")

tab_tile, tab_map, tab_worth, tab_inside, tab_about = st.tabs(
    ["🛰️ Classify a tile", "🗺️ Map a region", "📊 Is ImageNet worth it?", "🔬 Inside the network", "ℹ️ About"])


# ------------------------------------------------------------------ 1 · Classify a tile
with tab_tile:
    st.markdown("Every image here is a **640 m × 640 m** patch of Europe seen by the Sentinel-2 satellite "
                "(64 × 64 pixels, 10 m per pixel). Pick one, or upload your own satellite view.")
    left, right = st.columns([5, 7], gap="large")
    tile, true_label = None, None
    with left:
        source = st.segmented_control("Tile source", ["Example tiles", "Tiles it gets wrong", "Upload an image"],
                                      default="Example tiles") or "Example tiles"
        if source in ("Example tiles", "Tiles it gets wrong"):
            errors = source == "Tiles it gets wrong"
            cls_name = st.pills("Land-use class (true label)", DISPLAY, default=DISPLAY[0])
            cls = DISPLAY.index(cls_name or DISPLAY[0])
            pool = np.where((gallery["labels"] == cls) & (gallery["is_error_pick"] == errors))[0][:12]
            if not len(pool):
                st.info("The fine-tuned model made no saved mistakes on this class. Pick another one.")
            else:
                key = f"pick_{source}_{cls}"
                st.session_state.setdefault(key, int(pool[0]))
                for row_start in range(0, len(pool), 6):
                    cols = st.columns(6)
                    for col, gi in zip(cols, pool[row_start:row_start + 6]):
                        col.image(enlarge(gallery["tiles"][gi], 96), width="stretch")
                        chosen = st.session_state[key] == gi
                        if col.button("✓" if chosen else "Use", key=f"b{gi}", type="primary" if chosen else "secondary",
                                      width="stretch"):
                            st.session_state[key] = int(gi)
                            st.rerun()
                gi = st.session_state[key]
                tile, true_label = gallery["tiles"][gi], int(gallery["labels"][gi])
                if errors:
                    st.caption("These test tiles were classified wrongly by the fine-tuned model. Some are genuinely "
                               "ambiguous (a road through fields, a river bank); judge for yourself.")
        else:
            upload = st.file_uploader("Upload a satellite image", type=["png", "jpg", "jpeg", "webp"])
            st.caption("Works best with a top-down view about **640 m across**, e.g. a screenshot from "
                       "[Copernicus Browser](https://browser.dataspace.copernicus.eu) or Google Earth. The centre "
                       "square is used.")
            matched = st.toggle("Match colours to the training data", value=False,
                                help="Rescales each colour channel to the mean and spread of the EuroSAT tiles. "
                                     "Helps with imagery that is much brighter or more saturated than Sentinel-2.")
            if upload:
                img = center_square(ImageOps.exif_transpose(Image.open(upload)).convert("RGB"))
                tile = to_tile(img)
                if matched:
                    tile = match_colours(tile, results["channel_mean"], results["channel_std"])

    with right:
        if tile is None:
            st.info("Pick an example tile or upload an image to see what the networks think.")
        else:
            res = analyse(tile)
            probs, feats = res["finetuned"]
            top = int(probs.argmax())
            verdict_colour = theme.CLASS_COLOUR[CLASSES[top]]
            truth = ""
            if true_label is not None:
                ok = top == true_label
                truth = (f"✅ Correct: the label is {DISPLAY[true_label]}" if ok
                         else f"❌ Wrong: the label is <b>{DISPLAY[true_label]}</b>")
            st.markdown(
                f'<div class="verdict" style="--c:{verdict_colour}"><div class="sub">The fine-tuned network says</div>'
                f'<div class="name">{swatch(CLASSES[top])}{DISPLAY[top]} · {pct(probs[top], 0)}</div>'
                f'<div class="sub">{truth}</div></div>', unsafe_allow_html=True)
            st.write("")

            cam_for = st.selectbox("Show the evidence for", DISPLAY, index=top,
                                   help="Which parts of the tile pushed the network towards this class? "
                                        "(class activation map, 5×5 cells of 128 m)")
            cam = class_activation_map(models["finetuned"], feats, DISPLAY.index(cam_for))
            c1, c2, c3 = st.columns(3)
            c1.image(enlarge(tile), caption="The tile (64×64 px, 640 m)", width="stretch")
            c2.image(data.to_model_input(tile[None]).numpy()[0].astype(np.uint8),
                     caption="What MobileNetV2 receives (resized to 160×160)", width="stretch")
            c3.image(heat_overlay(tile, cam), caption=f"Evidence for “{cam_for}”: brighter = stronger",
                     width="stretch")

            show_all = st.toggle("Show all 10 classes", value=False)
            frame = pd.DataFrame([{"class": DISPLAY[i], "model": theme.METHODS[m]["short"],
                                   "probability": float(res[m][0][i])}
                                  for m in METHOD_KEYS for i in range(len(CLASSES))])
            ranking = frame.groupby("class")["probability"].max().sort_values(ascending=False)
            keep = list(ranking.index if show_all else ranking.index[:4])
            frame = frame[frame["class"].isin(keep)]
            bars = alt.Chart(frame).mark_bar(cornerRadiusEnd=4, height={"band": 0.8}).encode(
                y=alt.Y("class:N", sort=keep, title=None),
                yOffset=alt.YOffset("model:N", sort=METHOD_SHORT),
                x=alt.X("probability:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%"),
                        title="Probability"),
                color=alt.Color("model:N", scale=method_scale(), legend=alt.Legend(orient="top", title=None)),
                tooltip=[alt.Tooltip("model:N", title="Model"), alt.Tooltip("class:N", title="Class"),
                         alt.Tooltip("probability:Q", format=".1%", title="Probability")])
            labels = bars.mark_text(align="left", dx=4, fontSize=11, color=theme.MUTED).encode(
                text=alt.Text("probability:Q", format=".0%"), color=alt.value(theme.MUTED))
            st.altair_chart(styled((bars + labels).properties(height=34 * len(keep) * 2 + 40)), width="stretch")
            st.caption("One bar per model for each class: the fine-tuned network, the frozen ImageNet features with a "
                       "new head, and the same network trained from scratch. The most likely classes are shown first.")

            try:
                guesses = imagenet_guess(tile)
                chips = "".join(f'<span class="chip"><b>{name}</b> {pct(p, 0)}</span>' for name, p in guesses)
                st.markdown("**And the original ImageNet MobileNetV2?** It only knows 1,000 everyday categories, "
                            f"so it answers: {chips}", unsafe_allow_html=True)
            except Exception:  # offline: the ImageNet head could not be downloaded
                st.caption("The original ImageNet classifier could not be loaded (no internet connection?).")

            with st.expander("Does the answer survive the training augmentations?"):
                st.markdown("During training every tile was randomly **flipped and rotated** (the assignment's "
                            "`data_augmenter`). A robust model should give the same answer for all of these versions.")
                if st.button("Try 8 new random versions"):
                    st.session_state["aug_seed"] = st.session_state.get("aug_seed", 0) + 1
                variants, aug_probs = augmented_predictions(tile, st.session_state.get("aug_seed", 0))
                agree = int((aug_probs.argmax(1) == top).sum())
                cols = st.columns(8)
                for col, img, p in zip(cols, variants, aug_probs):
                    k = int(p.argmax())
                    col.image(img, width="stretch")
                    col.markdown(f'<div class="small">{"✓" if k == top else "✗"} {DISPLAY[k]} {pct(p[k], 0)}</div>',
                                 unsafe_allow_html=True)
                st.markdown(f"**{agree} of 8** versions get the same answer as the original tile.")


# ------------------------------------------------------------------ 2 · Map a region
with tab_map:
    st.markdown("A classifier that labels one 640 m tile becomes a **land-use map** when you slide it over a large "
                "satellite image. The example scenes are real Sentinel-2 images (12.8 km × 12.8 km) that the networks "
                "have never seen: they come from different dates and places than the training data.")
    options = [s["name"] for s in scenes] + ["Upload my own image"]
    c1, c2, c3 = st.columns([3, 2, 2])
    choice = c1.selectbox("Scene", options)
    detail = c2.segmented_control("Detail", ["Fast", "Detailed"], default="Fast",
                                  help="Fast: one tile every 640 m. Detailed: overlapping tiles every 320 m "
                                       "(4× more tiles, smoother map, slower).")
    model_label = c3.selectbox("Model", [theme.METHODS[m]["label"] for m in METHOD_KEYS])
    model_name = METHOD_KEYS[[theme.METHODS[m]["label"] for m in METHOD_KEYS].index(model_label)]

    scene_img, metres, attribution = None, 10.0, ""
    if choice == "Upload my own image":
        up = st.file_uploader("Upload a top-down satellite image (PNG or JPEG)", type=["png", "jpg", "jpeg", "webp"],
                              key="region_upload")
        metres = st.number_input("Metres per pixel in your image", min_value=0.5, max_value=60.0, value=10.0,
                                 step=0.5, help="Sentinel-2 is 10 m. A zoomed-in Google Earth screenshot may be 1 to "
                                                "2 m. The app makes each tile cover 640 m, whatever the resolution.")
        if up:
            img = ImageOps.exif_transpose(Image.open(up)).convert("RGB")
            if max(img.size) > 2400:          # keep it responsive
                scale = 2400 / max(img.size)
                metres /= scale
                img = img.resize((round(img.width * scale), round(img.height * scale)), Image.BOX)
            scene_img = np.asarray(img)
    else:
        scene = scenes[options.index(choice)]
        scene_img = np.asarray(Image.open(SCENES_DIR / scene["file"]).convert("RGB"))
        attribution = f"{scene['about']}. Sentinel-2 image of {scene['date']}. {scene['attribution']}."

    if scene_img is not None:
        tile_px = max(8, round(640 / metres))
        stride = tile_px if detail != "Detailed" else max(4, tile_px // 2)
        o1, o2, o3 = st.columns([2, 2, 3])
        colour_match = o1.toggle("Match colours to the training data", value=choice == "Upload my own image",
                                 help="Rescales each colour channel to the mean and spread of the EuroSAT tiles.")
        opacity = o2.slider("Map opacity", 0.0, 1.0, 0.55, 0.05)
        min_conf = o3.slider("Hide tiles where the model is less sure than", 0.0, 0.95, 0.0, 0.05, format="%.2f")
        try:
            with st.spinner("Classifying every tile..."):
                probs, rows, cols, shown = map_region(scene_img, tile_px, stride, model_name, colour_match)
        except ValueError as e:   # image smaller than one tile
            st.error(str(e))
            scene_img = None

    if scene_img is not None:
        H, W = shown.shape[:2]
        top = probs.argmax(1)
        second = np.argsort(-probs, axis=1)[:, 1]
        r, c = np.divmod(np.arange(len(top)), cols)
        off = (tile_px - stride) / 2
        cells = pd.DataFrame({
            "idx": np.arange(len(top)), "x": c * stride + off, "x2": c * stride + off + stride,
            "y": r * stride + off, "y2": r * stride + off + stride,
            "class": [DISPLAY[k] for k in top], "family": [theme.FAMILY_OF[CLASSES[k]] for k in top],
            "confidence": probs.max(1), "second": [DISPLAY[k] for k in second],
            "second_p": probs[np.arange(len(top)), second]})
        visible = cells[cells["confidence"] >= min_conf]

        width_px = 640
        height_px = round(width_px * H / W)
        xs = alt.Scale(domain=[0, W], nice=False, zero=False)
        ys = alt.Scale(domain=[0, H], nice=False, zero=False, reverse=True)
        legend_pick = alt.selection_point(name="legend", fields=["class"], bind="legend")
        cell_pick = alt.selection_point(name="cell", fields=["idx"], on="click", clear="dblclick")
        background = alt.Chart(pd.DataFrame({"x": [0], "x2": [W], "y": [0], "y2": [H],
                                             "url": [data_url(shown, max_side=1100)]})).mark_image(
            aspect=False).encode(x=alt.X("x:Q", scale=xs, axis=None), x2="x2:Q",
                                 y=alt.Y("y:Q", scale=ys, axis=None), y2="y2:Q", url="url:N")
        overlay = alt.Chart(visible).mark_rect(stroke="#FFFFFF", strokeWidth=0.4, strokeOpacity=0.5).encode(
            x=alt.X("x:Q", scale=xs, axis=None), x2="x2:Q", y=alt.Y("y:Q", scale=ys, axis=None), y2="y2:Q",
            color=alt.Color("class:N", scale=class_scale(),
                            legend=alt.Legend(title="Click a class to highlight it", orient="right", symbolSize=180,
                                              symbolOpacity=1, labelLimit=200)),
            opacity=alt.condition(legend_pick, alt.value(opacity), alt.value(0.04)),
            tooltip=[alt.Tooltip("class:N", title="Land use"), alt.Tooltip("confidence:Q", format=".0%"),
                     alt.Tooltip("second:N", title="Second guess"),
                     alt.Tooltip("second_p:Q", format=".0%", title="Second guess probability")],
        ).add_params(legend_pick, cell_pick)
        chart = (background + overlay).properties(width=width_px, height=height_px)
        event = st.altair_chart(styled(chart), on_select="rerun", key=f"map_{choice}_{detail}_{model_name}",
                                width=width_px + 230)
        st.caption(f"{attribution} Hover a tile for details, click it to zoom in (double-click to clear). "
                   f"{len(top):,} tiles of {tile_px} px.")

        picked = (event.selection.get("cell") or []) if event and event.selection else []
        info_col, area_col = st.columns([2, 3], gap="large")
        with info_col:
            if picked:
                i = int(picked[0]["idx"])
                rr, cc = divmod(i, cols)
                crop = shown[rr * stride:rr * stride + tile_px, cc * stride:cc * stride + tile_px]
                order = np.argsort(-probs[i])[:3]
                st.image(enlarge(to_tile(crop), 220), caption="The selected tile, as the network sees it")
                st.markdown("  \n".join(f"{swatch(CLASSES[k])}**{DISPLAY[k]}** {pct(probs[i, k], 0)}" for k in order),
                            unsafe_allow_html=True)
            else:
                unsure = float((probs.max(1) < 0.5).mean())
                st.markdown(f"**{pct(unsure, 0)} of tiles** get less than 50% confidence. Uncertain tiles are usually "
                            "mixtures (a town edge, a river through fields) or things EuroSAT has no class for, "
                            "like greenhouses, airports, quarries or beaches. Click any tile to inspect it.")
        with area_col:
            counts = pd.Series(top).value_counts()
            areas = pd.DataFrame({"class": [DISPLAY[k] for k in counts.index],
                                  "km2": [area_km2(n, stride, metres) for n in counts.values],
                                  "share": counts.values / len(top)})     # value_counts: largest first
            bars = alt.Chart(areas).mark_bar(cornerRadiusEnd=4, height={"band": 0.75}).encode(
                y=alt.Y("class:N", sort=areas["class"].tolist(), title=None,
                        axis=alt.Axis(labelLimit=200, labelOverlap=False)),
                x=alt.X("km2:Q", title="Area (km²)"),
                color=alt.Color("class:N", scale=class_scale(), legend=None),
                tooltip=[alt.Tooltip("class:N"), alt.Tooltip("km2:Q", format=".1f", title="km²"),
                         alt.Tooltip("share:Q", format=".0%", title="Share")])
            text = bars.mark_text(align="left", dx=4, color=theme.MUTED, fontSize=11).encode(
                text=alt.Text("share:Q", format=".0%"), color=alt.value(theme.MUTED))
            st.altair_chart(styled((bars + text).properties(height=32 * len(areas) + 40, title="Land use by area")),
                            width="stretch")
            st.download_button("Download the tile predictions (CSV)",
                               cells.drop(columns=["idx"]).to_csv(index=False).encode(),
                               file_name="land_use_tiles.csv", mime="text/csv")


# ------------------------------------------------------------------ 3 · Is ImageNet worth it?
with tab_worth:
    st.markdown("The assignment's recipe has two stages: **freeze** the ImageNet network and train only a new "
                "classification head, then **fine-tune** the top layers with a 10× smaller learning rate. Here both "
                "stages are compared with the obvious alternative: the very same MobileNetV2, **trained from scratch** "
                "on the satellite tiles.")
    rows = [{"model": theme.METHODS[m]["short"], "accuracy": info[m]["test_accuracy"],
             "weights": info[m]["trainable_weights"], "minutes": info[m]["seconds"] / 60} for m in METHOD_KEYS]
    acc = pd.DataFrame(rows)
    a1, a2 = st.columns([3, 2], gap="large")
    with a1:
        lo = max(0.0, float(acc["accuracy"].min()) - 0.1)
        bars = alt.Chart(acc).mark_bar(cornerRadiusEnd=4, height={"band": 0.7}).encode(
            y=alt.Y("model:N", sort=METHOD_SHORT, title=None),
            x=alt.X("accuracy:Q", scale=alt.Scale(domain=[lo, 1]), axis=alt.Axis(format="%"),
                    title=f"Accuracy on {cfg['test']:,} test tiles"),
            color=alt.Color("model:N", scale=method_scale(), legend=None),
            tooltip=[alt.Tooltip("model:N"), alt.Tooltip("accuracy:Q", format=".2%"),
                     alt.Tooltip("weights:Q", format=",", title="Trainable weights"),
                     alt.Tooltip("minutes:Q", format=".1f", title="Training minutes")])
        text = bars.mark_text(align="left", dx=5, fontSize=13, fontWeight="bold", color=theme.INK).encode(
            text=alt.Text("accuracy:Q", format=".1%"), color=alt.value(theme.INK))
        st.altair_chart(styled((bars + text).properties(height=170)), width="stretch")
        st.caption(f"The x-axis starts at {lo:.0%} so the differences are visible.")
    with a2:
        tbl = acc.assign(accuracy=acc["accuracy"].map(lambda v: f"{v:.1%}"),
                         weights=acc["weights"].map(lambda v: f"{v:,}"),
                         minutes=acc["minutes"].map(lambda v: f"{v:.1f}"))
        tbl.columns = ["Model", "Test accuracy", "Trainable weights", "Minutes"]
        st.dataframe(tbl, hide_index=True, width="stretch")
        gain = info["finetuned"]["test_accuracy"] - info["scratch"]["test_accuracy"]
        st.markdown(f"Starting from ImageNet instead of random weights is worth **{100 * gain:+.1f} points** of "
                    f"accuracy with this training budget, even though no ImageNet photo was taken from above.")

    st.subheader("Learning curves")
    st.markdown("The assignment's plot, for this data. The dashed line marks the start of fine-tuning.")
    metric = st.segmented_control("Show", ["Accuracy", "Loss"], default="Accuracy", key="curve_metric") or "Accuracy"
    key = "accuracy" if metric == "Accuracy" else "loss"
    h1, h2, hs = results["history"]["stage1"], results["history"]["stage2"], info["scratch"]["history"]
    curves = []
    for split, k in (("Training", key), ("Validation", "val_" + key)):
        transfer = h1[k] + h2[k]
        curves += [{"epoch": e + 1, "value": v, "model": "Frozen, then fine-tuned", "split": split}
                   for e, v in enumerate(transfer)]
        curves += [{"epoch": e + 1, "value": v, "model": "From scratch", "split": split} for e, v in enumerate(hs[k])]
    curves = pd.DataFrame(curves)
    nearest = alt.selection_point(name="hover_epoch", fields=["epoch"], on="pointerover", nearest=True, empty=False)
    base = alt.Chart(curves).encode(
        x=alt.X("epoch:Q", title="Epoch", axis=alt.Axis(tickMinStep=1, format="d")),
        y=alt.Y("value:Q", title=metric, scale=alt.Scale(zero=False),
                axis=alt.Axis(format="%" if key == "accuracy" else ".2f")),
        color=alt.Color("model:N", scale=alt.Scale(domain=["Frozen, then fine-tuned", "From scratch"],
                                                   range=[theme.GREEN, theme.RED]),
                        legend=alt.Legend(orient="top", title=None)),
        strokeDash=alt.StrokeDash("split:N", scale=alt.Scale(domain=["Validation", "Training"],
                                                            range=[[1, 0], [4, 3]]),
                                  legend=alt.Legend(orient="top", title=None)))
    lines = base.mark_line(strokeWidth=2.5)
    points = base.mark_point(filled=True, size=70).encode(
        opacity=alt.condition(nearest, alt.value(1), alt.value(0)),
        tooltip=[alt.Tooltip("model:N"), alt.Tooltip("split:N"), alt.Tooltip("epoch:Q"),
                 alt.Tooltip("value:Q", format=".3f", title=metric)]).add_params(nearest)
    rule = alt.Chart(pd.DataFrame({"x": [len(h1["accuracy"]) + 0.5], "label": ["Start fine-tuning"]})).encode(x="x:Q")
    marks = rule.mark_rule(strokeDash=[5, 4], color=theme.MUTED) + rule.mark_text(
        align="left", dx=5, dy=-6, color=theme.MUTED, fontSize=11).encode(text="label:N", y=alt.value(10))
    st.altair_chart(styled((lines + points + marks).properties(height=340)), width="stretch")
    st.caption(f"Stage 1: {cfg['epochs']} epochs at learning rate {cfg['base_learning_rate']}. Stage 2: fine-tuning "
               f"from layer {cfg['fine_tune_at']} at {cfg['base_learning_rate'] / 10:g} (as in the assignment, it "
               f"resumes from the last epoch of stage 1). From scratch: {cfg['scratch_epochs']} epochs at "
               f"{cfg['base_learning_rate']}. Training accuracy is measured on augmented tiles, so it can sit below "
               "validation accuracy.")

    st.subheader("How many labelled tiles do you need?")
    eff = pd.DataFrame(results["efficiency"])
    if len(eff):
        eff["model"] = eff["method"].map(lambda m: theme.METHODS[m]["short"])
        summary = eff.groupby(["model", "n_per_class"])["test_accuracy"].agg(["mean", "min", "max", "count"])
        summary = summary.reset_index()
        st.markdown("Labelling satellite images costs time and expertise. Each approach was trained on a small "
                    "number of tiles per class (the same tiles for every approach) and tested on all "
                    f"{cfg['test']:,} test tiles.")
        enc_x = alt.X("n_per_class:Q", scale=alt.Scale(type="log"), title="Labelled training tiles per class (log scale)",
                      axis=alt.Axis(values=sorted(summary["n_per_class"].unique().tolist()), format="d"))
        colour = alt.Color("model:N", scale=method_scale(), legend=alt.Legend(orient="top", title=None))
        band = alt.Chart(summary).mark_area(opacity=0.15).encode(
            x=enc_x, y="min:Q", y2="max:Q", color=alt.Color("model:N", scale=method_scale(), legend=None))
        line = alt.Chart(summary).mark_line(strokeWidth=2.5, point=alt.OverlayMarkDef(size=70, filled=True)).encode(
            x=enc_x, y=alt.Y("mean:Q", axis=alt.Axis(format="%"), title="Test accuracy", scale=alt.Scale(zero=False)),
            color=colour,
            tooltip=[alt.Tooltip("model:N"), alt.Tooltip("n_per_class:Q", title="Tiles per class"),
                     alt.Tooltip("mean:Q", format=".1%", title="Mean accuracy"),
                     alt.Tooltip("count:Q", title="Runs (seeds)")])
        st.altair_chart(styled((band + line).properties(height=340)), width="stretch")
        smallest, largest = summary["n_per_class"].min(), summary["n_per_class"].max()
        at_small = summary[summary["n_per_class"] == smallest].set_index("model")["mean"]
        at_large = summary[summary["n_per_class"] == largest].set_index("model")["mean"]
        best_small = max(("Frozen", "Fine-tuned"), key=lambda m: at_small.get(m, 0))
        gap_small = at_small.get(best_small, 0) - at_small.get("From scratch", 0)
        gap_large = max(at_large.get("Frozen", 0), at_large.get("Fine-tuned", 0)) - at_large.get("From scratch", 0)
        trend = ("so the head start from ImageNet matters most when labels are scarce" if gap_small > gap_large + 0.02
                 else "and the gap stays similar with the full training set" if abs(gap_small - gap_large) <= 0.02
                 else "and, in this run, the gap is even larger with the full training set")
        st.markdown(f"With only **{smallest} labelled tiles per class**, frozen ImageNet features reach "
                    f"**{at_small.get('Frozen', float('nan')):.0%}**, fine-tuning "
                    f"**{at_small.get('Fine-tuned', float('nan')):.0%}** and training from scratch "
                    f"**{at_small.get('From scratch', float('nan')):.0%}** (chance is 10%). The best pre-trained "
                    f"option leads by {100 * gap_small:.0f} points there and by {100 * gap_large:.0f} points with "
                    f"the whole training set (at least {largest:,} tiles per class), {trend}.")
        st.caption("Shaded band: range over random seeds (different subsets and initialisations). The rightmost "
                   "points use the whole training set (one seed). Small training sets get more epochs, so every run "
                   f"takes at least {cfg.get('min_steps', 150)} optimisation steps per stage.")

    st.subheader("How many layers should you unfreeze?")
    depth = results.get("depth")
    if depth:
        d = pd.DataFrame(depth["runs"]).sort_values("unfrozen_layers")
        d["assignment"] = d["fine_tune_at"] == cfg["fine_tune_at"]
        d["label"] = d.apply(lambda r: "assignment's choice" if r["assignment"] else "", axis=1)
        st.markdown(f"The assignment fine-tunes MobileNetV2 from layer {cfg['fine_tune_at']} of {depth['n_layers']}. "
                    "Satellite tiles look nothing like ImageNet photos, so maybe more of the network should adapt. "
                    "Every variant below starts from the same stage-1 weights and gets the same fine-tuning budget.")
        enc = dict(x=alt.X("unfrozen_layers:Q", title="Layers unfrozen (counted from the top of MobileNetV2)",
                           axis=alt.Axis(values=d["unfrozen_layers"].tolist(), format="d")),
                   y=alt.Y("test_accuracy:Q", axis=alt.Axis(format="%"), scale=alt.Scale(zero=False),
                           title="Test accuracy"))
        line = alt.Chart(d).mark_line(color=theme.GREEN, strokeWidth=2.5).encode(**enc)
        pts = alt.Chart(d).mark_point(filled=True, size=110).encode(
            **enc, color=alt.condition("datum.assignment", alt.value(theme.AMBER), alt.value(theme.GREEN)),
            tooltip=[alt.Tooltip("unfrozen_layers:Q", title="Layers unfrozen"),
                     alt.Tooltip("fine_tune_at:Q", title="fine_tune_at"),
                     alt.Tooltip("trainable_weights:Q", format=",", title="Trainable weights"),
                     alt.Tooltip("test_accuracy:Q", format=".2%", title="Test accuracy"),
                     alt.Tooltip("val_accuracy:Q", format=".2%", title="Validation accuracy")])
        lab = alt.Chart(d).mark_text(dy=-14, fontSize=11, color=theme.INK).encode(**enc, text="label:N")
        st.altair_chart(styled((line + pts + lab).properties(height=320)), width="stretch")
        best = d.loc[d["val_accuracy"].idxmax()]
        main = d[d["assignment"]].iloc[0]
        frozen_only = d.loc[d["unfrozen_layers"].idxmin()]
        st.markdown(
            f"- Judged on **validation** data (so the test set does not pick the winner), the best choice is to unfreeze "
            f"**{int(best['unfrozen_layers'])} layers** (`fine_tune_at = {int(best['fine_tune_at'])}`): "
            f"{best['test_accuracy']:.1%} test accuracy, against {main['test_accuracy']:.1%} for the assignment's "
            f"{int(main['unfrozen_layers'])} layers and {frozen_only['test_accuracy']:.1%} with nothing unfrozen.\n"
            "- Differences below about half a percentage point are within run-to-run noise (one seed per variant).")


# ------------------------------------------------------------------ 4 · Inside the network
with tab_inside:
    st.subheader("What does ImageNet see in a satellite tile?")
    st.markdown("Before any training on satellite data, the original MobileNetV2 can only answer with its 1,000 "
                "ImageNet categories. Its most common answers for 100 test tiles of each class:")
    per = results["imagenet_per_class"]
    for i, c in enumerate(CLASSES):
        if i % 5 == 0:
            cards = st.columns(5)
        with cards[i % 5]:
            sample = np.where((gallery["labels"] == i) & ~gallery["is_error_pick"])[0][0]
            st.image(enlarge(gallery["tiles"][sample], 160), width="stretch")
            st.markdown(f"{swatch(c)}**{NAME[c]}**  \n" + "  \n".join(
                f'<span class="small">{name} · {share:.0%}</span>' for name, share in per[c][:3]),
                unsafe_allow_html=True)
    labels_used = {name for c in CLASSES for name, _ in per[c][:1]}
    st.caption(f"ImageNet has no satellite categories, so the answers describe texture rather than land use: the ten "
               f"classes share only {len(labels_used)} different top answers ({', '.join(sorted(labels_used))}). "
               "Yet the features behind those answers are useful, as the next chart shows.")

    st.subheader("The feature space, before and after fine-tuning")
    fs = results["feature_space"]
    st.markdown(
        "MobileNetV2 turns each tile into 1,280 numbers (its *features*). Below, those features are flattened to two "
        f"dimensions (principal component analysis) for {n_base} test tiles. Tiles of the same class that sit together "
        "are easy to classify. A simple measure: for each tile, do most of its 5 nearest neighbours in feature space "
        f"share its class? **Before** fine-tuning (pure ImageNet features): **{fs['knn_before']:.0%}** of "
        f"{fs['knn_tiles']:,} tiles. **After**: **{fs['knn_after']:.0%}**.")
    highlight = st.selectbox("Highlight one class", ["All classes"] + DISPLAY, key="pca_class")
    pts = pd.DataFrame({"i": np.arange(n_base), "class": [DISPLAY[k] for k in gallery["labels"][:n_base]],
                        "family": [theme.FAMILY_OF[CLASSES[k]] for k in gallery["labels"][:n_base]]})
    pick = alt.selection_point(name="point", fields=["i"], on="click", clear="dblclick")

    def scatter(coords, title):
        frame = pts.assign(pc1=coords[:, 0], pc2=coords[:, 1])
        on = alt.datum["class"] == highlight if highlight != "All classes" else alt.datum["i"] >= 0
        return alt.Chart(frame, title=title).mark_circle(size=55, stroke="#FFFFFF", strokeWidth=0.8).encode(
            x=alt.X("pc1:Q", axis=alt.Axis(labels=False, ticks=False, title=None, grid=False)),
            y=alt.Y("pc2:Q", axis=alt.Axis(labels=False, ticks=False, title=None, grid=False)),
            color=alt.condition(on, alt.Color("class:N", scale=class_scale(),
                                              legend=alt.Legend(orient="bottom", columns=5, title=None)),
                                alt.value("#D8D6CF")),
            opacity=alt.condition(on, alt.value(0.9), alt.value(0.35)),
            tooltip=[alt.Tooltip("class:N", title="True class")]).add_params(pick).properties(height=360)

    f1, f2 = st.columns(2)
    with f1:
        ev1 = st.altair_chart(styled(scatter(gallery["pca_before"], "Before: ImageNet features")),
                              on_select="rerun", key="pca_before", width="stretch")
    with f2:
        ev2 = st.altair_chart(styled(scatter(gallery["pca_after"], "After fine-tuning")),
                              on_select="rerun", key="pca_after", width="stretch")
    sel = [(ev.selection.get("point") or []) for ev in (ev1, ev2) if ev and ev.selection]
    sel = [s for s in sel if s]
    if sel:
        i = int(sel[-1][0]["i"])
        p = gallery["probs_finetuned"][i]
        st.image(enlarge(gallery["tiles"][i], 160),
                 caption=f"True: {DISPLAY[gallery['labels'][i]]} · fine-tuned model: {DISPLAY[int(p.argmax())]} "
                         f"({pct(p.max(), 0)})")
    else:
        st.caption("Colours follow the four families (vegetation, farmland, built-up, water); hover for the class, "
                   "click a point to see its tile.")

    st.subheader("Where does it still go wrong?")
    which = st.segmented_control("Model", METHOD_SHORT, default=METHOD_SHORT[0], key="cm_model") or METHOD_SHORT[0]
    m_key = METHOD_KEYS[METHOD_SHORT.index(which)]
    cm = np.array(info[m_key]["confusion"])
    rows_cm = [{"true": DISPLAY[t], "pred": DISPLAY[p], "n": int(cm[t, p]), "t": t, "p": p,
                "share": cm[t, p] / max(cm[t].sum(), 1)} for t in range(10) for p in range(10)]
    cmf = pd.DataFrame(rows_cm)
    cell = alt.selection_point(name="cm", fields=["t", "p"], on="click", clear="dblclick")
    heat = alt.Chart(cmf).mark_rect(stroke="#FFFFFF", strokeWidth=2, cornerRadius=3).encode(
        x=alt.X("pred:N", sort=DISPLAY, title="Predicted class",
                axis=alt.Axis(labelAngle=-40, labelOverlap=False, labelLimit=200)),
        y=alt.Y("true:N", sort=DISPLAY, title="True class", axis=alt.Axis(labelLimit=200)),
        color=alt.Color("share:Q", scale=alt.Scale(type="sqrt", range=[theme.SURFACE_2, theme.GREEN, "#24401A"],
                                                   domain=[0, 1]), legend=None),
        tooltip=[alt.Tooltip("true:N", title="True"), alt.Tooltip("pred:N", title="Predicted"),
                 alt.Tooltip("n:Q", title="Tiles"), alt.Tooltip("share:Q", format=".1%", title="Share of true class")]
    ).add_params(cell)
    nums = alt.Chart(cmf[cmf["n"] > 0]).mark_text(fontSize=11).encode(
        x=alt.X("pred:N", sort=DISPLAY), y=alt.Y("true:N", sort=DISPLAY), text="n:Q",
        color=alt.condition("datum.share > 0.35", alt.value("#FFFFFF"), alt.value(theme.INK)))
    m1, m2 = st.columns([3, 2], gap="large")
    with m1:
        ev = st.altair_chart(styled((heat + nums).properties(height=430)), on_select="rerun",
                             key=f"cm_{m_key}", width="stretch")
    off = cm.copy()
    np.fill_diagonal(off, 0)
    t_worst, p_worst = np.unravel_index(off.argmax(), off.shape)
    picked = (ev.selection.get("cm") or []) if ev and ev.selection else []
    t_sel, p_sel = (int(picked[0]["t"]), int(picked[0]["p"])) if picked else (int(t_worst), int(p_worst))
    with m2:
        st.markdown(f"Rows are the true class, columns the prediction; the diagonal is correct. The most common "
                    f"mistake of the {which.lower()} model: **{DISPLAY[t_worst]} → {DISPLAY[p_worst]}** "
                    f"({off.max()} tiles). Click a cell to see examples.")
        probs_key = {"finetuned": "probs_finetuned", "frozen": "probs_frozen", "scratch": "probs_scratch"}[m_key]
        preds = gallery[probs_key].argmax(1)
        ex = np.where((gallery["labels"] == t_sel) & (preds == p_sel))[0][:8]
        st.markdown(f"**True {DISPLAY[t_sel]}, predicted {DISPLAY[p_sel]}**")
        if len(ex):
            cols = st.columns(4)
            for col, gi in zip(cols * 2, ex):
                col.image(enlarge(gallery["tiles"][gi], 96), caption=pct(gallery[probs_key][gi].max(), 0),
                          width="stretch")
            st.caption("Examples from the saved test tiles; the number is the model's confidence.")
        else:
            st.caption("No saved example tiles for this cell.")


# ------------------------------------------------------------------ About
with tab_about:
    env = results["environment"]
    st.markdown(f"""
#### The problem
Land-use maps tell us where forests are lost, cities grow and crops are planted. Satellites such as the European
Union's **Sentinel-2** photograph all of Europe every few days for free, but someone has to turn pixels into labels.
This project trains a network to label 640 m × 640 m tiles with one of 10 land-use classes. Sliding it over a large
image gives a land-use map.

#### The approach: transfer learning
**MobileNetV2** was trained on **ImageNet**: everyday photos of dogs, cars and coffee mugs, taken from the ground.
The question this app answers is whether that knowledge transfers to a completely different viewpoint. The recipe
is the one from the *Transfer Learning with MobileNetV2* assignment of the Deep Learning Specialization:

1. **Data augmentation:** random horizontal flips and rotations (`data_augmenter`).
2. **Stage 1, feature extraction:** remove ImageNet's 1,000-class head, freeze the network, add global average
   pooling, dropout (0.2) and a new 10-class layer. Train {cfg['epochs']} epochs with Adam (learning rate
   {cfg['base_learning_rate']}).
3. **Stage 2, fine-tuning:** unfreeze MobileNetV2 from layer {cfg['fine_tune_at']} onwards and train
   {cfg['fine_tune_epochs']} more epochs at a 10× smaller learning rate.

The only change for this data is 10 output units (softmax) instead of 1. For comparison, the same architecture
is also trained **from scratch** ({cfg['scratch_epochs']} epochs).

#### Data
**EuroSAT** (RGB version): 27,000 labelled Sentinel-2 tiles of 64 × 64 pixels from 34 European countries, in
10 classes. Split per class: {cfg['train']:,} training, {cfg['validation']:,} validation and {cfg['test']:,} test
tiles. Tiles are resized to 160 × 160 pixels, MobileNetV2's input size in the assignment. Trained with TensorFlow
{env['tensorflow']} ({'GPU' if env['gpu'] else 'CPU'}, {env['policy']}).

#### Limitations
- 10 classes only. Anything else (greenhouses, airports, beaches, glaciers) is forced into one of them.
- One tile = 640 m, so the map is coarse. A tile with a road through a field gets one label.
- The training tiles are all from Europe, and scenes from other continents may look different.
- The example scenes come from a different Sentinel-2 product (Level-2A true-colour) than EuroSAT (Level-1C),
  so their colours differ a little. The colour-matching switch corrects the simplest part of that difference.
- Accuracies come from one training run per setting (the data-efficiency experiment uses several seeds).
""")
    st.caption(
        "Data: EuroSAT, P. Helber, B. Bischke, A. Dengel, D. Borth (2019), IEEE JSTARS, MIT licence. Example scenes: "
        "contains modified Copernicus Sentinel data (2023-2024), via Microsoft Planetary Computer. MobileNetV2: "
        "M. Sandler et al. (2018). Class activation maps: B. Zhou et al. (2016). The transfer-learning code is adapted "
        "from the 'Transfer Learning with MobileNetV2' assignment of the Convolutional Neural Networks course, Deep "
        "Learning Specialization by DeepLearning.AI on Coursera; all rights to that assignment are reserved by "
        "DeepLearning.AI. This project is not affiliated with or endorsed by DeepLearning.AI or Coursera.")
