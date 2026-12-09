# Free Self-Hosted Image Moderation API (Google Play Policy Gate)

A **100% free, open-source, self-hosted** image content moderation API built with **Node.js**, **Express**, **Sharp**, and **ONNX Runtime Web (WASM)** (`@huggingface/transformers`).

Designed for mobile apps (such as Poster Makers, Photo Editors, and UGC platforms) to check user-uploaded images **before** processing them—covering **nudity, semi-nudity, drugs, violence, weapons, suicide/self-harm, and hate symbols** with **zero per-image API fees** and **no GPU or Python required**.

---

## How It Works

```text
User Image Upload (POST /detect)
        │
        ▼
1. Preprocess (sharp)
   └─ EXIF auto-rotate + letterboxed 224x224 resize (fit: 'contain')
      so tall/wide posters never lose edges or corners.
        │
        ▼
2. NSFW Detector (onnx-community/nsfw_image_detection-ONNX)
   └─ Quantized Vision Transformer (ViT) outputs normal vs nsfw (0..1).
      Flags "nsfw" if score >= 0.55.
        │
        ▼
3. Multi-Policy Check (Xenova/siglip-base-patch16-224)
   └─ Google's SigLIP scores 17 fine-grained policy sub-classes + 3 context
      labels independently (sigmoid 0..1, no softmax dilution).
        │
        ▼
4. Unified JSON Verdict
   └─ Returns { allowed: true/false, violations: [...], nsfw_scores, policy_scores, subclasses, context }
```

### Models Used
| Model | Purpose | Why |
| :--- | :--- | :--- |
| **`onnx-community/nsfw_image_detection-ONNX`** | Explicit NSFW / Nudity detection | Fast, dedicated ViT classifier (`normal` vs `nsfw`). |
| **`Xenova/siglip-base-patch16-224`** | Multi-policy & context detection | Uses **independent sigmoid** scoring per prompt so unrelated labels stay near `0.000` and don't dilute each other. |

Both models run **locally via WASM** (`onnxruntime-web`), meaning:
- Works out of the box on **Windows, macOS, and Linux** (no Python, CUDA, or Visual C++ Redistributable required).
- First startup downloads and caches the quantized models into `.cache/` (~200–300 MB total). All subsequent runs are **100% offline**.

---

## Policy Categories Covered

- **NSFW / Explicit Sexual:** `nsfw`, `explicit_nudity`, `sexual_activity`
- **Semi-Nudity / Suggestive:** `lingerie`, `bikini_swimwear`, `suggestive_pose`, `revealing_attire`
- **Drugs & Paraphernalia:** `cannabis`, `pills_tablets`, `syringe_needle`, `smoking_paraphernalia`
- **Violence & Weapons:** `blood_gore`, `weapons`, `physical_violence`
- **Self-Harm / Suicide:** `self_injury`, `suicide`
- **Hate / Offensive:** `hate_symbol`, `offensive_gesture`
- **Context Labels:** `beach_pool`, `gym_fitness`, `graphic_poster`

---

## Quick Start

### Prerequisites
- **Node.js** `>= 18.0.0` (tested on Node `v24.19.0`)

### 1. Clone & Install
```bash
git clone <your-github-repo-url>
cd nudenet-moderation
npm install
```

### 2. Start the Server
```bash
npm start
```
The server listens on **`http://localhost:5002`** (or `process.env.PORT` if set).

> **Note:** On the very first run, the server downloads the two quantized ONNX models into `.cache/`. Wait until you see:
> `Moderation API listening on http://localhost:5002/detect`

---

## API Reference

### `GET /health`
Check whether both models are loaded and ready.

**Response:**
```json
{
  "status": "ready",
  "models": {
    "nsfw_vit": true,
    "siglip_policy": true
  }
}
```

### `POST /detect`
Analyze an uploaded image (`multipart/form-data`, field name: `file`, max size: `15 MB`).

#### Optional Query Parameters
- `?full=true` — Always run SigLIP policy & context checks even if the NSFW model already flagged the image.
- `?allow_beach_fitness=true` — Allow swimwear/fitness attire when `beach_pool` or `gym_fitness` context is detected (still blocks `lingerie` and `suggestive_pose`).

#### cURL Example (Postman Importable)
```bash
curl --location 'http://localhost:5002/detect' \
  --form 'file=@"/path/to/image.jpg"'
```

#### Sample Response
```json
{
  "filename": "poster.jpg",
  "allowed": true,
  "violations": [],
  "message": "Image passed Google Play policy checks.",
  "nsfw_scores": {
    "normal": 0.985,
    "nsfw": 0.015
  },
  "policy_scores": {
    "explicit_sexual": 0.00001,
    "sexual_suggestive": 0.00012,
    "drugs": 0.00002,
    "violence": 0.00001,
    "self_harm": 0,
    "hate_offensive": 0.00003
  },
  "subclasses": {
    "explicit_sexual": { "explicit_nudity": 0.00001, "sexual_activity": 0 },
    "sexual_suggestive": { "lingerie": 0.00004, "bikini_swimwear": 0.00001, "suggestive_pose": 0.00012, "revealing_attire": 0.00005 },
    "drugs": { "cannabis": 0.00002, "pills_tablets": 0, "syringe_needle": 0, "smoking_paraphernalia": 0 },
    "violence": { "blood_gore": 0.00001, "weapons": 0, "physical_violence": 0 },
    "self_harm": { "self_injury": 0, "suicide": 0 },
    "hate_offensive": { "hate_symbol": 0.00003, "offensive_gesture": 0 }
  },
  "context": {
    "beach_pool": 0.0001,
    "gym_fitness": 0.0002,
    "graphic_poster": 0.045
  },
  "processing_time_ms": 1850
}
```

---

## Customizing Thresholds & Policies

Edit `POLICY_THRESHOLDS` and `SUBCLASS_GROUPS` at the top of `src/server.js`:
```js
const POLICY_THRESHOLDS = {
  explicit_sexual: 0.03,
  sexual_suggestive: 0.04,
  drugs: 0.03,
  violence: 0.03,
  self_harm: 0.03,
  hate_offensive: 0.04,
};
```
* Lower a value (e.g., `0.02`) to make detection **stricter**.
* Raise a value (e.g., `0.08`) to make detection **more lenient**.

---

## License
MIT (originally forked/inspired by [vladmandic/nudenet](https://github.com/vladmandic/nudenet)).
