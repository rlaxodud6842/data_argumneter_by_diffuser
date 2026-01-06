PROMPT = (
    "a realistic macro photo of an insect, "
    "insect anatomy with segmented body, legs and antennae, "
    "same insect category, "
    "natural variation in body shape and color, "
    "different pose, different background, different lighting, "
    "realistic, high quality"
    "same background patton and color"
)

NEGATIVE_PROMPT = (
    "non-insect, spider, scorpion, worm, "
    "missing legs, extra legs, "
    "distorted shape, deformed body, broken anatomy, "
    "cartoon, illustration, fake, low quality"
)

import random
from PIL import ImageOps

def random_spatial_transform(img):
    w, h = img.size

    # 랜덤 크롭 (90~100%)
    crop_ratio = random.uniform(0.85, 1.0)
    cw, ch = int(w * crop_ratio), int(h * crop_ratio)

    left = random.randint(0, w - cw)
    top = random.randint(0, h - ch)

    img = img.crop((left, top, left + cw, top + ch))
    img = img.resize((w, h), Image.BICUBIC)

    # 랜덤 좌우 반전
    if random.random() < 0.6:
        img = ImageOps.mirror(img)
            # 상하 반전
    if random.random() < 0.3:   # 보통 좌우보다 확률 낮게
        img = ImageOps.flip(img)



    return img

def load_image(path, size=512):
    image = Image.open(path).convert("RGB")
    image = image.resize((size, size))
    return image

import os
import torch
from diffusers import StableDiffusionImg2ImgPipeline
from PIL import Image
from tqdm import tqdm

model_id = "runwayml/stable-diffusion-v1-5"

pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
    model_id,
    torch_dtype=torch.float16,
    safety_checker=None
)

pipe = pipe.to("cuda")
pipe.enable_attention_slicing()


# 원본 이미지 폴더 (5장)
INPUT_DIR = "./bug"

# 증강 이미지 저장 폴더
OUTPUT_DIR = "./augmented_images"
os.makedirs(OUTPUT_DIR, exist_ok=True)

"""## 지금까지의 최고의 파라미터 셋팅
```
STRENGTH = 0.28   
GUIDANCE_SCALE = 8
STEPS = 75
NUM_AUG_PER_IMAGE = 1
```

## 파라미터 설정
"""

STRENGTH = 0.28   # 형태 다양화 허용
GUIDANCE_SCALE = 8
STEPS = 75
NUM_AUG_PER_IMAGE = 3  # 1장당 생성 개수 (20~50 권장)

"""> 아래 코드를 실행 후 반드시 파라미터 설정 셀 부터 다시 시작할것."""

image_files = [
    f for f in os.listdir(INPUT_DIR)
    if f.lower().endswith((".png", ".jpg", ".jpeg"))
]

print(f"Found {len(image_files)} images")

idx = 0

for img_name in image_files:
    img_path = os.path.join(INPUT_DIR, img_name)
    base_image = load_image(img_path)   # 원본은 고정

    for i in tqdm(range(NUM_AUG_PER_IMAGE), desc=f"Augmenting {img_name}"):

        # 🔥 매번 새로운 랜덤 spatial transform
        init_image = random_spatial_transform(base_image)

        with torch.autocast("cuda"):
            result = pipe(
                prompt=PROMPT,
                negative_prompt=NEGATIVE_PROMPT,
                image=init_image,
                strength=STRENGTH,
                guidance_scale=GUIDANCE_SCALE,
                num_inference_steps=STEPS
            )

        out_image = result.images[0]
        save_path = os.path.join(
            OUTPUT_DIR,
            f"{os.path.splitext(img_name)[0]}_aug_{idx}.png"
        )
        out_image.save(save_path)
        idx += 1

print("✅ Augmentation finished")

import matplotlib.pyplot as plt
from PIL import Image

# OUTPUT_DIR에서 이미지 불러오기
aug_images = [
    os.path.join(OUTPUT_DIR, f)
    for f in sorted(os.listdir(OUTPUT_DIR))
    if f.lower().endswith(".png")
]

# 처음 10장만 시각화
num_show = min(10, len(aug_images))
show_images = aug_images[:num_show]

plt.figure(figsize=(15, 6))

for i, img_path in enumerate(show_images):
    img = Image.open(img_path)
    plt.subplot(2, 5, i + 1)
    plt.imshow(img)
    plt.axis("off")
    plt.title(f"{i+1}")

plt.suptitle("Augmented Images Preview (5 x 2)", fontsize=16)
plt.tight_layout()
plt.show()

