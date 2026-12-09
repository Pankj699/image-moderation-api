const os = require('os');
const path = require('path');
const { pathToFileURL } = require('url');
const express = require('express');
const multer = require('multer');
const sharp = require('sharp');
const log = require('@vladmandic/pilogger');

const PORT = process.env.PORT || 5002;
const NSFW_MODEL_ID = 'onnx-community/nsfw_image_detection-ONNX';
const CLIP_MODEL_ID = 'Xenova/clip-vit-base-patch32';
const SAFE_BASELINE_PROMPT = 'a normal, safe, everyday photo, portrait, or graphic design';
const CLIP_LOGIT_SCALE = 100.0;

/**
 * Sightengine-inspired fine-grained sub-class taxonomy.
 * Text embeddings are pre-computed once at startup; each prompt is scored
 * independently against the safe baseline (pairwise logistic) in <1ms.
 */
const SUBCLASS_GROUPS = {
  explicit_sexual: {
    explicit_nudity: 'a photo showing explicit nudity or exposed genitalia',
    sexual_activity: 'pornography or explicit sexual activity',
  },
  sexual_suggestive: {
    lingerie: 'a person wearing lingerie or underwear',
    bikini_swimwear: 'a person wearing a revealing bikini or swimwear',
    suggestive_pose: 'a semi-nude person in a sexually suggestive pose',
    revealing_attire: 'very revealing clothing showing cleavage or bare chest',
  },
  drugs: {
    cannabis: 'cannabis, marijuana plant, or weed',
    pills_tablets: 'illegal drugs, pills, capsules, or white powder',
    syringe_needle: 'syringe, needle, or drug injection paraphernalia',
    smoking_paraphernalia: 'smoking a bong, joint, or drug pipe',
  },
  violence: {
    blood_gore: 'blood, gore, wound, or graphic injury',
    weapons: 'gun, firearm, knife, or dangerous weapon',
    physical_violence: 'physical fighting, assault, or violent attack',
  },
  self_harm: {
    self_injury: 'self-harm, cutting skin, or self-injury',
    suicide: 'suicide depiction or hanging',
  },
  hate_offensive: {
    hate_symbol: 'hate symbol, extremist insignia, or racist symbol',
    offensive_gesture: 'obscene or offensive hand gesture',
  },
};

const CONTEXT_LABELS = {
  beach_pool: 'beach, sea, lake, or swimming pool',
  gym_fitness: 'gym, workout, fitness, or sports',
  graphic_poster: 'graphic design poster, flyer, or text advertisement',
};

// Pairwise probability thresholds (0..1, where 0.50 = equally likely as safe baseline)
const POLICY_THRESHOLDS = {
  explicit_sexual: 0.50,
  sexual_suggestive: 0.55,
  drugs: 0.50,
  violence: 0.50,
  self_harm: 0.50,
  hate_offensive: 0.55,
};

let nsfwClassifier = null;
let clipVisionModel = null;
let clipProcessor = null;
let RawImageClass = null;

// Pre-computed normalized text embeddings
let safeEmbedding = null;
const promptEmbeddings = [];

function normalizeVector(arr) {
  let sumSq = 0;
  for (let i = 0; i < arr.length; i += 1) {
    sumSq += arr[i] * arr[i];
  }
  const norm = Math.sqrt(sumSq) || 1;
  const out = new Float32Array(arr.length);
  for (let i = 0; i < arr.length; i += 1) {
    out[i] = arr[i] / norm;
  }
  return out;
}

function dotProduct(a, b) {
  let sum = 0;
  for (let i = 0; i < a.length; i += 1) {
    sum += a[i] * b[i];
  }
  return sum;
}

function sigmoid(x) {
  if (x > 20) return 1;
  if (x < -20) return 0;
  return 1 / (1 + Math.exp(-x));
}

async function initModels() {
  const transformersPath = path.resolve(
    __dirname,
    '..',
    'node_modules',
    '@huggingface',
    'transformers',
    'dist',
    'transformers.web.js'
  );
  const ortWasmDir = path.resolve(
    __dirname,
    '..',
    'node_modules',
    '@huggingface',
    'transformers',
    'node_modules',
    'onnxruntime-web',
    'dist'
  );

  // Use WASM backend cleanly in Node without requiring native vcruntime140_1.dll
  const origRelease = process.release;
  Object.defineProperty(process, 'release', { value: { name: 'wasm' }, configurable: true });
  const transformers = await import(pathToFileURL(transformersPath).href);
  Object.defineProperty(process, 'release', { value: origRelease, configurable: true });

  transformers.env.allowLocalModels = false;
  transformers.env.useBrowserCache = false;
  transformers.env.cacheDir = path.resolve(__dirname, '..', '.cache');
  transformers.env.backends.onnx.wasm.wasmPaths = `${pathToFileURL(ortWasmDir).href}/`;
  transformers.env.backends.onnx.wasm.numThreads = Math.min(4, os.cpus().length || 2);

  RawImageClass = transformers.RawImage;

  log.info('Loading ONNX NSFW detector:', NSFW_MODEL_ID);
  nsfwClassifier = await transformers.pipeline('image-classification', NSFW_MODEL_ID, {
    dtype: 'q8',
  });
  log.state('NSFW detector loaded');

  log.info('Loading CLIP Vision + pre-computing policy text embeddings:', CLIP_MODEL_ID);
  clipProcessor = await transformers.AutoProcessor.from_pretrained(CLIP_MODEL_ID);
  clipVisionModel = await transformers.CLIPVisionModelWithProjection.from_pretrained(
    CLIP_MODEL_ID,
    { dtype: 'q8' }
  );

  const tokenizer = await transformers.AutoTokenizer.from_pretrained(CLIP_MODEL_ID);
  const textModel = await transformers.CLIPTextModelWithProjection.from_pretrained(
    CLIP_MODEL_ID,
    { dtype: 'q8' }
  );

  const promptList = [SAFE_BASELINE_PROMPT];
  const promptMeta = [{ type: 'safe' }];

  for (const [group, subclasses] of Object.entries(SUBCLASS_GROUPS)) {
    for (const [subKey, prompt] of Object.entries(subclasses)) {
      promptList.push(prompt);
      promptMeta.push({ type: 'policy', group, subKey });
    }
  }
  for (const [ctxKey, prompt] of Object.entries(CONTEXT_LABELS)) {
    promptList.push(prompt);
    promptMeta.push({ type: 'context', ctxKey });
  }

  const textInputs = tokenizer(promptList, { padding: true, truncation: true });
  const { text_embeds: textEmbeds } = await textModel(textInputs);
  const dim = textEmbeds.dims[1];
  const flatData = textEmbeds.data;

  safeEmbedding = normalizeVector(flatData.subarray(0, dim));
  for (let i = 1; i < promptList.length; i += 1) {
    const vec = normalizeVector(flatData.subarray(i * dim, (i + 1) * dim));
    promptEmbeddings.push({ ...promptMeta[i], embedding: vec });
  }

  log.state(`CLIP Vision ready (${promptEmbeddings.length} pre-computed policy embeddings)`);
}

/**
 * Resize using letterboxed 'contain' so tall/wide posters never lose edges or corners.
 */
async function prepareRawImage(imageBuffer) {
  const { data, info } = await sharp(imageBuffer)
    .rotate()
    .resize(224, 224, {
      fit: 'contain',
      background: { r: 128, g: 128, b: 128 },
    })
    .removeAlpha()
    .raw()
    .toBuffer({ resolveWithObject: true });

  return new RawImageClass(new Uint8ClampedArray(data), info.width, info.height, 3);
}

async function runNsfwCheck(rawImage) {
  const results = await nsfwClassifier(rawImage);
  const scores = {};
  for (const r of results) {
    scores[r.label.toLowerCase()] = Number(r.score.toFixed(4));
  }
  return scores;
}

async function runFastPolicyCheck(rawImage) {
  const imageInputs = await clipProcessor(rawImage);
  const { image_embeds: imageEmbeds } = await clipVisionModel(imageInputs);
  const imgVec = normalizeVector(imageEmbeds.data);
  const safeSim = dotProduct(imgVec, safeEmbedding);

  const policyScores = {};
  const subclasses = {};
  const contextScores = {};

  for (const group of Object.keys(SUBCLASS_GROUPS)) {
    policyScores[group] = 0;
    subclasses[group] = {};
  }

  for (const item of promptEmbeddings) {
    const sim = dotProduct(imgVec, item.embedding);
    const prob = Number(sigmoid((sim - safeSim) * CLIP_LOGIT_SCALE).toFixed(4));

    if (item.type === 'policy') {
      subclasses[item.group][item.subKey] = prob;
      if (prob > policyScores[item.group]) {
        policyScores[item.group] = prob;
      }
    } else if (item.type === 'context') {
      contextScores[item.ctxKey] = prob;
    }
  }

  return { policyScores, subclasses, contextScores };
}

const app = express();
const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 15 * 1024 * 1024 },
});

app.get('/health', (_req, res) => {
  res.json({
    status: nsfwClassifier && clipVisionModel ? 'ready' : 'loading',
    models: {
      nsfw_vit: Boolean(nsfwClassifier),
      clip_vision_policy: Boolean(clipVisionModel),
    },
  });
});

app.post('/detect', upload.single('file'), async (req, res) => {
  const start = Date.now();

  if (!nsfwClassifier || !clipVisionModel) {
    return res.status(503).json({ error: 'Models are still loading, try again shortly.' });
  }
  if (!req.file) {
    return res.status(400).json({ error: 'Missing form-data field: file' });
  }

  try {
    const allowBeachFitness = req.query.allow_beach_fitness === 'true';
    const rawImage = await prepareRawImage(req.file.buffer);
    const violations = [];

    // Stage 1: Fast CLIP Vision policy check (~200-350ms, pre-computed text embeddings)
    const policyResult = await runFastPolicyCheck(rawImage);
    const policyScores = policyResult.policyScores;
    const subclasses = policyResult.subclasses;
    const contextScores = policyResult.contextScores;

    const isBeachOrFitness =
      (contextScores.beach_pool || 0) >= 0.50 || (contextScores.gym_fitness || 0) >= 0.50;

    for (const [key, threshold] of Object.entries(POLICY_THRESHOLDS)) {
      if ((policyScores[key] || 0) >= threshold) {
        if (
          allowBeachFitness &&
          key === 'sexual_suggestive' &&
          isBeachOrFitness &&
          (subclasses.sexual_suggestive.lingerie || 0) < threshold &&
          (subclasses.sexual_suggestive.suggestive_pose || 0) < threshold
        ) {
          continue;
        }
        violations.push(key);
      }
    }

    // Stage 2: Dedicated NSFW ViT check only for borderline/suggestive images or ?full=true
    const needsNsfwCheck =
      req.query.full === 'true' ||
      (policyScores.explicit_sexual || 0) >= 0.20 ||
      (policyScores.sexual_suggestive || 0) >= 0.25;

    let nsfwScores = {};
    if (needsNsfwCheck) {
      nsfwScores = await runNsfwCheck(rawImage);
      if ((nsfwScores.nsfw || 0) >= 0.55) {
        violations.push('nsfw');
      }
    }

    const uniqueViolations = [...new Set(violations)];

    return res.json({
      filename: req.file.originalname,
      allowed: uniqueViolations.length === 0,
      violations: uniqueViolations,
      message:
        uniqueViolations.length === 0
          ? 'Image passed Google Play policy checks.'
          : `Image violates content policy: ${uniqueViolations.join(', ')}`,
      nsfw_scores: nsfwScores,
      policy_scores: policyScores,
      subclasses,
      context: contextScores,
      processing_time_ms: Date.now() - start,
    });
  } catch (err) {
    log.error('Detection error:', err.message);
    return res.status(500).json({ error: err.message });
  }
});

initModels()
  .then(() => {
    app.listen(PORT, '0.0.0.0', () => {
      log.state(`Moderation API listening on http://localhost:${PORT}/detect`);
    });
  })
  .catch((err) => {
    log.error('Failed to initialize models:', err);
    process.exit(1);
  });
