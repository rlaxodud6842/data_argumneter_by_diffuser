# 🧬 Img2Img Data Augmentation Web App

Stable Diffusion **Img2Img**를 활용한
**소량 이미지 데이터 증강용 웹 애플리케이션**

---

## ✨ 주요 기능

* 📂 **이미지 업로드 기반 증강** (여러 장 지원)
* 🎛 **웹 UI에서 실시간 파라미터 조절**

  * strength / guidance scale / steps
  * 증강 개수
  * spatial crop 범위
* 🧠 **프롬프트 자동 생성 기능**

  * 객체 카테고리 + 스타일 강도 선택
* **원본 / 증강 이미지 미리보기**
* 📦 **ZIP 파일로 결과 다운로드**
* 🚀 GPU 기반 Stable Diffusion Img2Img

---

## 🎯 프로젝트 목적

> "소량의 이미지 데이터만 가지고도
> 분류·인식 모델 학습에 충분한 데이터셋을 만들 수 없을까?"

이 프로젝트는 다음 문제를 해결하기 위해 만들어졌습니다.

* 데이터 수집 비용이 높은 산업 도메인
* 증강 파이프라인을 직접 코드로 다루기 어려운 사용자
* 실험을 빠르게 반복하고 싶은 연구 / 실무 환경

👉 데이터도 적고, 수집하기도 어려울때 일말의 희망.

---

## 🧠 동작 원리 (개요)

```
[사용자 이미지]
      ↓
[Spatial Transform]
(랜덤 크롭 / 플립)
      ↓
[Stable Diffusion Img2Img]
      ↓
[증강 이미지]
```

* 원본 이미지를 **latent space로 인코딩**
* noise를 추가한 뒤
* U-Net이 noise를 제거하며 새로운 이미지를 생성
* strength 값으로 원본 유지 vs 변화 정도 조절

---

## ⚙️ 파라미터 설명

### Strength

* 원본 이미지 보존 정도
* 낮을수록 형태 유지, 높을수록 변화 큼
* 권장: `0.25 ~ 0.35`

### Guidance Scale

* 프롬프트 반영 강도
* 너무 높으면 부자연스러움
* 권장: `6 ~ 8`

### Steps

* 디노이징 반복 횟수
* 품질과 속도의 트레이드오프

### Crop Ratio

* diffusion 이전 spatial 다양성 확보
* 위치 고정 문제 완화

---

## 🧠 프롬프트 자동 생성

사용자가 직접 프롬프트를 작성하지 않아도,
다음 입력만으로 자동 생성됩니다.

* 객체 카테고리 (예: insect, defect, part)
* 스타일 강도

  * 보수적 (형태 유지)
  * 균형
  * 공격적 (변화 큼)

👉 **도메인만 바꿔서 바로 사용 가능**

---

## 📁 프로젝트 구조

```
project/
 ├── main.py        # 로컬 스크립트 기반 증강
 ├── app.py         # Streamlit 웹 애플리케이션
 ├── dataset/       # (로컬 실행용) 압축 해제된 원본 데이터셋 폴더
 └── README.md
```

* `main.py` : 폴더 기반 데이터셋을 입력으로 받아 로컬에서 일괄 증강
* `app.py` : 사용자가 이미지를 업로드하여 웹 UI에서 증강

---

## 🖥 실행 방법

### 1️⃣ 환경 설치

```bash
pip install -r requiremnets.txt
```

### 2️⃣ 실행

#### ▶ 로컬 스크립트 실행 (main.py)

1. 데이터셋 압축 해제

```
dataset/
├──1.png
├──2.png
└──3.png


```

> ⚠️ **반드시 데이터셋 폴더를 압축 해제한 상태여야 합니다.**

2. 실행

```bash
python main.py
```

---

#### ▶ 웹 애플리케이션 실행 (app.py)

```bash
streamlit run app.py
```


※ CUDA GPU 환경 권장

---

## 📦 출력 결과

* 증강된 이미지는 메모리에서 처리
* 서버에 파일을 쌓지 않음
* ZIP 파일로 한 번에 다운로드

```
augmented_images.zip
 ├── image1_aug_0.png
 ├── image1_aug_1.png
 └── image2_aug_0.png
```

---

## 🔬 활용 예시

* 곤충 / 식물 / 결함 이미지 분류
* 산업용 비전 데이터 증강
* 소량 데이터 기반 PoC
* 학습 데이터 다양성 확보 실험

---

## 🚧 한계 및 주의사항

* 완전한 클래스 정합성 보장은 아님
* 너무 높은 strength는 semantic drift 발생 가능
* 분류 목적일 경우 증강 결과 검수 권장

---

## 🔮 향후 확장 아이디어

* CLIP 기반 유사도 필터링
* Preset 버튼 (Use-case 별)
* 클래스 폴더 구조 유지 다운로드
* Gradio / FastAPI 배포
* B2B 데이터 증강 SaaS 구조

---

## 📄 License

This project is for research and educational purposes.
Stable Diffusion model follows its original license.
