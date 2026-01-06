import io
import os
import zipfile
import random
import torch
import streamlit as st
from PIL import Image, ImageOps
from diffusers import StableDiffusionImg2ImgPipeline

# ==========================================================
# Utils
# ==========================================================

def random_spatial_transform(img, crop_min=0.85, crop_max=1.0):
    w, h = img.size

    crop_ratio = random.uniform(crop_min, crop_max)
    cw, ch = int(w * crop_ratio), int(h * crop_ratio)

    left = random.randint(0, w - cw)
    top = random.randint(0, h - ch)

    img = img.crop((left, top, left + cw, top + ch))
    img = img.resize((w, h), Image.BICUBIC)

    if random.random() < 0.6:
        img = ImageOps.mirror(img)
    if random.random() < 0.3:
        img = ImageOps.flip(img)

    return img


def load_image(file, size):
    return Image.open(file).convert("RGB").resize((size, size))


# ==========================================================
# Streamlit UI
# ==========================================================

st.set_page_config(page_title="Image Augmentation Tool", layout="wide")
st.title("📸 Img2Img 데이터 증강 웹 도구")

st.markdown(
    """
    **사용 흐름**  
    1. 이미지 업로드  
    2. 웹에서 파라미터 조절  
    3. 증강 실행 → 미리보기 → ZIP 다운로드
    """
)

# ==========================================================
# Sidebar - Parameters
# ==========================================================

st.sidebar.header("⚙️ Diffusion Parameters")

strength = st.sidebar.slider("Strength", 0.05, 0.6, 0.28, 0.01)
guidance = st.sidebar.slider("Guidance Scale", 1.0, 15.0, 8.0, 0.5)
steps = st.sidebar.slider("Steps", 10, 100, 75, 5)
num_aug = st.sidebar.slider("Aug per Image", 1, 50, 3)
image_size = st.sidebar.selectbox("Image Size", [512, 640, 768], index=0)

crop_min, crop_max = st.sidebar.slider(
    "Crop Ratio Range",
    0.5, 1.0, (0.85, 1.0), 0.05
)

prompt = st.sidebar.text_area(
    "Prompt",
    "a realistic macro photo of an insect, insect anatomy with segmented body, legs and antennae, same insect category, natural variation in body shape and color, different pose, realistic, high quality"
)

negative_prompt = st.sidebar.text_area(
    "Negative Prompt",
    "non-insect, spider, scorpion, worm, missing legs, extra legs, distorted shape, cartoon, illustration, low quality"
)

# ==========================================================
# Model Loader
# ==========================================================

@st.cache_resource
def load_pipeline():
    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5",
        torch_dtype=torch.float16,
        safety_checker=None
    )
    pipe.to("cuda")
    pipe.enable_attention_slicing()
    return pipe


# ==========================================================
# Upload
# ==========================================================

uploaded_files = st.file_uploader(
    "📂 이미지 업로드",
    type=["png", "jpg", "jpeg"],
    accept_multiple_files=True
)

if uploaded_files:
    st.subheader("원본 이미지")
    cols = st.columns(min(5, len(uploaded_files)))
    for i, f in enumerate(uploaded_files):
        cols[i % len(cols)].image(f)


# ==========================================================
# Run Augmentation
# ==========================================================

if st.button("🚀 증강 실행"):
    if not uploaded_files:
        st.warning("이미지를 먼저 업로드하세요")
        st.stop()

    pipe = load_pipeline()

    generated = []  # (name, PIL Image)

    progress = st.progress(0.0)
    total = len(uploaded_files) * num_aug
    step = 0

    for file in uploaded_files:
        base = load_image(file, image_size)
        base_name = os.path.splitext(file.name)[0]

        for i in range(num_aug):
            init_img = random_spatial_transform(base, crop_min, crop_max)

            with torch.autocast("cuda"):
                out = pipe(
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    image=init_img,
                    strength=strength,
                    guidance_scale=guidance,
                    num_inference_steps=steps
                ).images[0]

            generated.append((f"{base_name}_aug_{i}.png", out))
            step += 1
            progress.progress(step / total)

    st.success("✅ 증강 완료")

    # ======================================================
    # Preview
    # ======================================================

    st.subheader("🔍 증강 결과")
    cols = st.columns(5)
    for i, (_, img) in enumerate(generated):
        cols[i % 5].image(img, use_container_width=True)

    # ======================================================
    # ZIP Download
    # ======================================================

    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zipf:
        for name, img in generated:
            img_bytes = io.BytesIO()
            img.save(img_bytes, format="PNG")
            zipf.writestr(name, img_bytes.getvalue())

    st.download_button(
        label="⬇️ ZIP 다운로드",
        data=zip_buffer.getvalue(),
        file_name="augmented_images.zip",
        mime="application/zip"
    )
