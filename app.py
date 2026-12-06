"""Streamlit UI for generating / editing images with Gemini.

Run:  streamlit run streamlit_app/app.py
"""

import os
from datetime import datetime
from io import BytesIO
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from PIL import Image

import core

APP_DIR = Path(__file__).resolve().parent
load_dotenv(APP_DIR / ".env")
load_dotenv(APP_DIR.parent / ".env")  # fall back to the CLI project's .env

AUTO = "Auto"
SIZE_MODES = {
    "same": "Same as reference image",
    "scale": "Scale reference image",
    "custom": "Custom width × height",
    "raw": "As generated (no resize)",
}
FIT_MODES = {
    "contain": "Contain – keep proportions, no borders",
    "pad": "Pad – keep proportions, exact size, borders",
    "stretch": "Stretch – exact size, may distort",
}

st.set_page_config(page_title="Gemini Image Generator", page_icon="🎨", layout="wide")

ss = st.session_state
ss.setdefault("history", [])        # list of {time, prompt, model, images: [bytes], texts}
ss.setdefault("extra_inputs", [])   # generated results reused as inputs: [(name, bytes)]
ss.setdefault("api_models", [])
# Current revision conversation, or None:
# {"model", "turns": [{prompt, n_inputs, user_content, chosen, variants: [{content, images, texts}]}]}
ss.setdefault("chat", None)


@st.cache_data(show_spinner=False)
def load_cached(name: str, data: bytes, svg_size: int, svg_bg: str) -> Image.Image:
    return core.load_image(name, data, svg_size, hex_to_rgb(svg_bg))


def hex_to_rgb(value: str) -> tuple[int, int, int]:
    value = value.lstrip("#")
    return tuple(int(value[i:i + 2], 16) for i in (0, 2, 4))


api_key = os.environ.get("GEMINI_API_KEY", "")

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Settings")

    # Model
    st.subheader("Model")
    if st.button("Load models from API", disabled=not api_key, use_container_width=True):
        try:
            ss.api_models = core.list_image_models(api_key)
            st.toast(f"Found {len(ss.api_models)} image models")
        except Exception as e:  # noqa: BLE001 - show any API error to the user
            st.error(f"Could not list models: {e}")
    model_options = list(dict.fromkeys(core.DEFAULT_MODELS + ss.api_models)) + ["Custom…"]
    model = st.selectbox("Model", model_options)
    if model == "Custom…":
        model = st.text_input("Custom model id", placeholder="e.g. gemini-3-pro-image")

    # Generation
    st.subheader("Generation")
    aspect_choice = st.selectbox("Aspect ratio", [AUTO] + core.SUPPORTED_RATIOS,
                                 help="Auto = closest ratio to the target output size")
    res_choice = st.selectbox("Resolution", [AUTO] + core.IMAGE_SIZES,
                              help="Auto = smallest tier at least as large as the target size")
    num_images = st.number_input("Number of images", 1, 8, 1,
                                 help="Each image is a separate API call")
    use_temp = st.checkbox("Set temperature")
    temperature = st.slider("Temperature", 0.0, 2.0, 1.0, 0.1) if use_temp else None

    # Output size
    st.subheader("Output size")
    size_mode = st.radio("Size", list(SIZE_MODES), format_func=SIZE_MODES.get,
                         label_visibility="collapsed")
    scale_pct = 100
    custom_w, custom_h = 1024, 1024
    if size_mode == "scale":
        scale_pct = st.slider("Scale (%)", 10, 400, 100, 5)
    if size_mode == "custom":
        c1, c2 = st.columns(2)
        custom_w = c1.number_input("Width", 16, 8192, 1024, 8)
        custom_h = c2.number_input("Height", 16, 8192, 1024, 8)
    if size_mode != "raw":
        fit_mode = st.selectbox("Fit mode", list(FIT_MODES), format_func=FIT_MODES.get)
        pad_color = st.color_picker("Pad color", "#000000") if fit_mode == "pad" else "#000000"
    else:
        fit_mode, pad_color = "contain", "#000000"
    if size_mode in ("same", "scale"):
        st.caption("Used when there are no input images:")
        c1, c2 = st.columns(2)
        custom_w = c1.number_input("Fallback width", 16, 8192, 1024, 8)
        custom_h = c2.number_input("Fallback height", 16, 8192, 1024, 8)

    with st.expander("SVG inputs"):
        svg_size = st.number_input("Render size (longest side, px)", 128, 8192, 1024, 64)
        svg_bg = st.color_picker("Background behind transparency", "#FFFFFF")


# ---------------------------------------------------------------- main
st.title("🎨 Gemini Image Generator")

prompt = st.text_area("Prompt", height=180,
                      placeholder="Describe the image to create, or what to change in the uploaded images…")

uploads = st.file_uploader("Input images (optional, multiple allowed — SVG supported)",
                           type=core.IMAGE_TYPES, accept_multiple_files=True)

# Collect inputs: uploaded files + generated images the user chose to reuse
inputs: list[tuple[str, Image.Image]] = []
for f in uploads or []:
    try:
        inputs.append((f.name, load_cached(f.name, f.getvalue(), int(svg_size), svg_bg)))
    except Exception as e:  # noqa: BLE001
        st.error(f"Could not open {f.name}: {e}")
for name, data in ss.extra_inputs:
    inputs.append((name, load_cached(name, data, int(svg_size), svg_bg)))

reference_idx = 0
if inputs:
    st.caption("Images are sent to Gemini in this order. Mention them in the prompt "
               "by order or file name (e.g. “the first image”).")
    cols = st.columns(min(len(inputs), 5))
    for i, (name, img) in enumerate(inputs):
        with cols[i % len(cols)]:
            st.image(img, caption=f"{i + 1}. {name} — {img.width}×{img.height}",
                     use_container_width=True)
    if ss.extra_inputs and st.button("Remove reused results from inputs"):
        ss.extra_inputs = []
        st.rerun()
    if size_mode in ("same", "scale") or aspect_choice == AUTO or res_choice == AUTO:
        reference_idx = st.selectbox(
            "Reference image (sets output size / auto ratio)", range(len(inputs)),
            format_func=lambda i: f"{i + 1}. {inputs[i][0]} ({inputs[i][1].width}×{inputs[i][1].height})")

# Work out the target size
if inputs and size_mode in ("same", "scale"):
    ref_w, ref_h = inputs[reference_idx][1].size
    factor = scale_pct / 100 if size_mode == "scale" else 1
    target = (max(1, round(ref_w * factor)), max(1, round(ref_h * factor)))
elif inputs and size_mode == "raw":
    target = inputs[reference_idx][1].size
else:
    target = (int(custom_w), int(custom_h))

aspect_ratio = core.closest_aspect_ratio(*target) if aspect_choice == AUTO else aspect_choice
image_size = core.choose_image_size(*target) if res_choice == AUTO else res_choice
final_desc = "as generated" if size_mode == "raw" else f"{target[0]}×{target[1]} ({fit_mode})"
st.info(f"**Request:** `{model}` · ratio **{aspect_ratio}** · resolution **{image_size}** "
        f"· output **{final_desc}** · {num_images} image(s)")

can_generate = bool(api_key and model and prompt.strip())
if not api_key:
    st.warning("Set GEMINI_API_KEY in streamlit_app/.env (or the project root .env) and restart the app.")



def run_turn(turn_prompt: str, pil_inputs: list[Image.Image], history: list, turn_model: str,
             label: str) -> dict | None:
    """Make num_images calls for one turn. Each successful call is one variant."""
    variants = []
    user_content = None
    progress = st.progress(0.0, text="Generating…")
    for n in range(int(num_images)):
        try:
            result = core.generate(api_key, turn_model, turn_prompt, pil_inputs,
                                   aspect_ratio, image_size, temperature, history)
        except Exception as e:  # noqa: BLE001
            st.error(f"Request {n + 1} failed: {e}")
            break
        user_content = result.user_content
        images = []
        for img in result.images:
            if size_mode != "raw":
                img = core.fit_image(img, target, fit_mode, hex_to_rgb(pad_color))
            images.append(core.to_png_bytes(img))
        if result.model_content is not None:
            variants.append({"content": result.model_content, "images": images,
                             "texts": result.texts})
        progress.progress((n + 1) / num_images, text=f"Generated {n + 1}/{num_images}")
    progress.empty()

    out_images = [data for v in variants for data in v["images"]]
    if not out_images:
        st.error("No image was returned by the API.")
        for v in variants:
            for t in v["texts"]:
                st.write(t)
        return None

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    ss.history.insert(0, {"time": stamp, "prompt": label, "model": turn_model,
                          "images": out_images,
                          "texts": [t for v in variants for t in v["texts"]]})
    return {"time": stamp, "prompt": turn_prompt, "n_inputs": len(pil_inputs),
            "user_content": user_content, "chosen": 0, "variants": variants}


if st.button("Generate", type="primary", disabled=not can_generate, use_container_width=True,
             help="Starts a new conversation. Use the chat box below to revise the result."):
    turn = run_turn(prompt, [img for _, img in inputs], [], model, prompt)
    if turn:
        ss.chat = {"model": model, "turns": [turn]}

# ---------------------------------------------------------------- conversation
if ss.chat:
    chat = ss.chat
    st.divider()
    head, new = st.columns([4, 1])
    head.subheader("Conversation")
    if new.button("New conversation", use_container_width=True):
        ss.chat = None
        st.rerun()
    st.caption(f"Revisions use `{chat['model']}` and the whole conversation so far, "
               "including the input images. Ratio, resolution, output size and number of "
               "images come from the sidebar.")

    followup = st.chat_input("Describe a revision…", disabled=not api_key)
    if followup:
        history = []
        for t in chat["turns"]:
            history += [t["user_content"], t["variants"][t["chosen"]]["content"]]
        with st.spinner("Revising…"):
            turn = run_turn(followup, [], history, chat["model"], f"↳ {followup}")
        if turn:
            chat["turns"].append(turn)

    last = len(chat["turns"]) - 1
    for t_idx, turn in enumerate(chat["turns"]):
        with st.chat_message("user"):
            st.markdown(turn["prompt"])
            if turn["n_inputs"]:
                st.caption(f"+ {turn['n_inputs']} input image(s)")
        chosen_key = f"chosen_{t_idx}_{turn['time']}"
        if t_idx == last and chosen_key in ss:
            turn["chosen"] = ss[chosen_key]
        with st.chat_message("assistant"):
            many = len(turn["variants"]) > 1
            for v_idx, variant in enumerate(turn["variants"]):
                if many:
                    mark = " ✓ continuing from this one" if v_idx == turn["chosen"] else ""
                    st.markdown(f"**Variant {v_idx + 1}**{mark}")
                for text in variant["texts"]:
                    st.markdown(text)
                if variant["images"]:
                    cols = st.columns(min(len(variant["images"]), 3))
                    for i, data in enumerate(variant["images"]):
                        with cols[i % len(cols)]:
                            st.image(data, use_container_width=True)
                            st.download_button(
                                "Download", data, mime="image/png",
                                file_name=f"{turn['time']}_v{v_idx + 1}_{i + 1}.png",
                                key=f"chat_dl_{t_idx}_{v_idx}_{i}", use_container_width=True)
            if many and t_idx == last:
                st.radio("Revise which variant?", range(len(turn["variants"])),
                         index=turn["chosen"], format_func=lambda i: f"Variant {i + 1}",
                         horizontal=True, key=chosen_key)

# ---------------------------------------------------------------- results
if ss.history:
    st.divider()
    head, clear = st.columns([4, 1])
    head.subheader("All results")
    if clear.button("Clear history", use_container_width=True):
        ss.history = []
        st.rerun()

    for h_idx, entry in enumerate(ss.history):
        with st.expander(f"{entry['time']} · {entry['model']} · {entry['prompt'][:80]}",
                         expanded=h_idx == 0):
            for t in entry["texts"]:
                st.markdown(t)
            cols = st.columns(min(len(entry["images"]), 3))
            for i, data in enumerate(entry["images"]):
                img = Image.open(BytesIO(data))
                with cols[i % len(cols)]:
                    st.image(data, caption=f"{img.width}×{img.height}", use_container_width=True)
                    name = f"{entry['time']}_{i + 1}.png"
                    st.download_button("Download", data, file_name=name, mime="image/png",
                                       key=f"dl_{entry['time']}_{h_idx}_{i}",
                                       use_container_width=True)
                    if st.button("Use as input", key=f"reuse_{entry['time']}_{h_idx}_{i}",
                                 use_container_width=True):
                        ss.extra_inputs.append((name, data))
                        st.rerun()
