const path = require('path');
const { pathToFileURL } = require('url');
const express = require('express');
const multer = require('multer');
const sharp = require('sharp');
const log = require('@vladmandic/pilogger');

const PORT = process.env.PORT || 5002;
const NSFW_MODEL_ID = 'onnx-community/nsfw_image_detection-ONNX';
const SIGLIP_MODEL_ID = 'Xenova/siglip-base-patch16-224';

/**
 * Sightengine-inspired fine-grained sub-class taxonomy.
 * SigLIP scores every prompt independently (0..1 sigmoid) without softmax dilution.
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

// Independent SigLIP thresholds (SigLIP negatives are typically < 0.001)
const POLICY_THRESHOLDS = {
  explicit_sexual: 0.03,
  sexual_suggestive: 0.04,
  drugs: 0.03,
  violence: 0.03,
  self_harm: 0.03,
  hate_offensive: 0.04,
};

const ALL_PROMPTS = [];
const PROMPT_META = new Map();

for (const [group, subclasses] of Object.entries(SUBCLASS_GROUPS)) {
  for (const [subKey, prompt] of Object.entries(subclasses)) {
    ALL_PROMPTS.push(prompt);
    PROMPT_META.set(prompt, { type: 'policy', group, subKey });
  }
}
for (const [ctxKey, prompt] of Object.entries(CONTEXT_LABELS)) {
  ALL_PROMPTS.push(prompt);
  PROMPT_META.set(prompt, { type: 'context', ctxKey });
}

let nsfwClassifier = null;
let siglipClassifier = null;
let RawImageClass = null;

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

  RawImageClass = transformers.RawImage;

  log.info('Loading ONNX NSFW detector:', NSFW_MODEL_ID);
  nsfwClassifier = await transformers.pipeline('image-classification', NSFW_MODEL_ID, {
    dtype: 'q8',
  });
  log.state('NSFW detector loaded');

  log.info('Loading SigLIP policy model:', SIGLIP_MODEL_ID);
  siglipClassifier = await transformers.pipeline('zero-shot-image-classification', SIGLIP_MODEL_ID, {
    dtype: 'q8',
  });
  log.state('SigLIP policy model loaded');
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

async function runSiglipPolicyCheck(rawImage) {
  const results = await siglipClassifier(rawImage, ALL_PROMPTS);

  const policyScores = {};
  const subclasses = {};
  const contextScores = {};

  for (const group of Object.keys(SUBCLASS_GROUPS)) {
    policyScores[group] = 0;
    subclasses[group] = {};
  }

  for (const r of results) {
    const meta = PROMPT_META.get(r.label);
    if (!meta) continue;
    const score = Number(r.score.toFixed(5));

    if (meta.type === 'policy') {
      subclasses[meta.group][meta.subKey] = score;
      if (score > policyScores[meta.group]) {
        policyScores[meta.group] = score;
      }
    } else if (meta.type === 'context') {
      contextScores[meta.ctxKey] = score;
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
    status: nsfwClassifier && siglipClassifier ? 'ready' : 'loading',
    models: {
      nsfw_vit: Boolean(nsfwClassifier),
      siglip_policy: Boolean(siglipClassifier),
    },
  });
});

app.post('/detect', upload.single('file'), async (req, res) => {
  const start = Date.now();

  if (!nsfwClassifier || !siglipClassifier) {
    return res.status(503).json({ error: 'Models are still loading, try again shortly.' });
  }
  if (!req.file) {
    return res.status(400).json({ error: 'Missing form-data field: file' });
  }

  try {
    const rawImage = await prepareRawImage(req.file.buffer);
    const nsfwScores = await runNsfwCheck(rawImage);
    const violations = [];

    if ((nsfwScores.nsfw || 0) >= 0.55) {
      violations.push('nsfw');
    }

    const runFull = req.query.full === 'true' || violations.length === 0;
    const allowBeachFitness = req.query.allow_beach_fitness === 'true';

    let policyScores = {};
    let subclasses = {};
    let contextScores = {};

    if (runFull) {
      const siglipResult = await runSiglipPolicyCheck(rawImage);
      policyScores = siglipResult.policyScores;
      subclasses = siglipResult.subclasses;
      contextScores = siglipResult.contextScores;

      const isBeachOrFitness =
        (contextScores.beach_pool || 0) >= 0.03 || (contextScores.gym_fitness || 0) >= 0.03;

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
