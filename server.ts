import 'dotenv/config';
import express, { type Request, type Response } from 'express';
import path from 'path';
import fs from 'fs';
import { GoogleGenAI } from '@google/genai';

const PORT = Number(process.env.PORT || 3000);
const isProduction = process.env.NODE_ENV === 'production';

const ai = new GoogleGenAI({
  apiKey: process.env.GEMINI_API_KEY,
  httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
});

const MODEL_NAME = 'gemini-helium';

function ensureApiKey(res: Response): boolean {
  if (!process.env.GEMINI_API_KEY) {
    res.status(503).json({
      error: 'Gemini API key is not configured on the server. Please add GEMINI_API_KEY in Settings > Secrets.',
    });
    return false;
  }
  return true;
}

function parseDataUrl(dataUrl: string): { mimeType: string; base64: string } | null {
  const match = dataUrl.match(/^data:(image\/(?:jpeg|jpg|png|webp));base64,(.+)$/);
  if (!match) return null;
  const mimeType = match[1] === 'image/jpg' ? 'image/jpeg' : match[1];
  return { mimeType, base64: match[2] };
}

function formatErrorMessage(err: unknown): { status: number; message: string } {
  const raw = err instanceof Error ? err.message : String(err);
  if (raw.includes('PERMISSION_DENIED') || raw.includes('API_KEY_INVALID') || raw.includes('403')) {
    return {
      status: 403,
      message: 'API key was rejected. Please verify your key in Settings > Secrets.',
    };
  }
  if (raw.includes('RESOURCE_EXHAUSTED') || raw.includes('429')) {
    return {
      status: 429,
      message: 'AI rate limit or quota exceeded. Please wait a moment and try again.',
    };
  }
  return {
    status: 500,
    message: raw || 'AI request failed.',
  };
}

async function createServer() {
  const app = express();
  app.use(express.json({ limit: '10mb' }));

  app.get('/api/health', (_req: Request, res: Response) => {
    res.json({ ok: true, model: MODEL_NAME, configured: Boolean(process.env.GEMINI_API_KEY) });
  });

  app.post('/api/ai/recognize', async (req: Request, res: Response) => {
    if (!ensureApiKey(res)) return;

    try {
      const { imageDataUrl, languageMode, landmarkSummary, localPrediction } = req.body ?? {};
      if (typeof imageDataUrl !== 'string') {
        res.status(400).json({ error: 'imageDataUrl is required.' });
        return;
      }

      const parsed = parseDataUrl(imageDataUrl);
      if (!parsed) {
        res.status(400).json({ error: 'Invalid image format. Expected base64 JPEG, PNG, or WebP.' });
        return;
      }

      const mode = typeof languageMode === 'string' ? languageMode : 'Indian Sign Language (ISL)';
      const summaryText =
        typeof landmarkSummary === 'string' && landmarkSummary.trim()
          ? `\nExtracted MediaPipe 21-point hand landmark summary:\n${landmarkSummary.slice(0, 1200)}`
          : '\nNo MediaPipe hand landmarks were extracted for this frame.';
      const localText =
        typeof localPrediction === 'string' && localPrediction.trim()
          ? `\nLocal classifier candidate: ${localPrediction.slice(0, 120)}`
          : '';

      const interaction = await ai.interactions.create({
        model: MODEL_NAME,
        system_instruction:
          'You are an assistive computer-vision analyst for a university Sign Language Detection System prototype. ' +
          'Analyze the supplied image and optional hand landmark summary honestly. ' +
          'Identify the most likely sign language gesture, letter, number, or common word in the requested sign system. ' +
          'Be conservative: if hands are missing, blurred, cut off, heavily backlit, or the gesture is ambiguous (or relies on motion that a single frame cannot prove), set uncertain=true and lower confidence accordingly. ' +
          'Never pretend a single static image can translate full continuous sign language sentences.',
        input: [
          {
            type: 'image',
            mime_type: parsed.mimeType,
            data: parsed.base64,
          },
          {
            type: 'text',
            text:
              `Target mode: ${mode}.` +
              summaryText +
              localText +
              '\nReturn a structured JSON assessment of the visible hand sign or gesture.',
          },
        ],
        generation_config: { thinking_level: 'low' },
        store: false,
        response_format: {
          type: 'text',
          mime_type: 'application/json',
          schema: {
            type: 'object',
            properties: {
              label: {
                type: 'string',
                description: 'Short recognized sign label (e.g., HELLO, THANK YOU, A, 5, NAMASTE, THUMBS UP, or UNRECOGNIZED).',
              },
              confidence: {
                type: 'number',
                description: 'Estimated confidence between 0 and 1.',
              },
              uncertain: {
                type: 'boolean',
                description: 'True if lighting, framing, occlusion, or missing motion context makes the prediction uncertain.',
              },
              handCountVisible: {
                type: 'integer',
                description: 'Number of hands clearly visible in the image.',
              },
              signSystem: {
                type: 'string',
                description: 'Matched sign system (e.g., ISL, ASL, or Common Gesture).',
              },
              explanation: {
                type: 'string',
                description: 'Concise 1-2 sentence explanation of the hand shape, finger positions, and orientation observed.',
              },
              alternatives: {
                type: 'array',
                items: { type: 'string' },
                description: 'Up to 3 alternative plausible sign labels.',
              },
              accuracyTip: {
                type: 'string',
                description: 'One short practical tip to improve recognition accuracy (lighting, hand placement, angle).',
              },
            },
            required: [
              'label',
              'confidence',
              'uncertain',
              'handCountVisible',
              'signSystem',
              'explanation',
              'alternatives',
              'accuracyTip',
            ],
          },
        },
      });

      const rawJson = interaction.output_text?.trim();
      if (!rawJson) {
        res.status(502).json({ error: 'No analysis returned by AI model.' });
        return;
      }

      const result = JSON.parse(rawJson);
      res.json(result);
    } catch (err) {
      const { status, message } = formatErrorMessage(err);
      res.status(status).json({ error: message });
    }
  });

  app.post('/api/ai/compose', async (req: Request, res: Response) => {
    if (!ensureApiKey(res)) return;

    try {
      const { tokens, languageMode } = req.body ?? {};
      if (!Array.isArray(tokens) || tokens.length === 0) {
        res.status(400).json({ error: 'At least one sign token is required.' });
        return;
      }

      const cleanTokens = tokens
        .map((t) => String(t).trim())
        .filter(Boolean)
        .slice(0, 40);

      if (cleanTokens.length === 0) {
        res.status(400).json({ error: 'No valid sign tokens supplied.' });
        return;
      }

      const interaction = await ai.interactions.create({
        model: MODEL_NAME,
        system_instruction:
          'You convert sequences of isolated recognized sign language tokens (glosses) into a natural, polite spoken sentence in English and Hindi (Devanagari). Keep meaning faithful to the supplied tokens without inventing unrelated facts.',
        input:
          `Sign system: ${typeof languageMode === 'string' ? languageMode : 'ISL'}\n` +
          `Recognized sign tokens in order: ${cleanTokens.join(' -> ')}\n` +
          'Return JSON with englishSentence, hindiSentence, and briefNote.',
        generation_config: { thinking_level: 'low' },
        store: false,
        response_format: {
          type: 'text',
          mime_type: 'application/json',
          schema: {
            type: 'object',
            properties: {
              englishSentence: { type: 'string' },
              hindiSentence: { type: 'string' },
              briefNote: { type: 'string' },
            },
            required: ['englishSentence', 'hindiSentence', 'briefNote'],
          },
        },
      });

      const rawJson = interaction.output_text?.trim();
      if (!rawJson) {
        res.status(502).json({ error: 'Empty response while composing sentence.' });
        return;
      }

      res.json(JSON.parse(rawJson));
    } catch (err) {
      const { status, message } = formatErrorMessage(err);
      res.status(status).json({ error: message });
    }
  });

  app.post('/api/ai/guide', async (req: Request, res: Response) => {
    if (!ensureApiKey(res)) return;

    try {
      const { signLabel, languageMode } = req.body ?? {};
      if (typeof signLabel !== 'string' || !signLabel.trim()) {
        res.status(400).json({ error: 'signLabel is required.' });
        return;
      }

      const interaction = await ai.interactions.create({
        model: MODEL_NAME,
        system_instruction:
          'You are an educational assistant teaching beginner students how to perform individual signs clearly and respectfully. Provide accurate, concise instructions for static and dynamic cues, noting that regional sign dialects vary and qualified interpreters are essential for full communication.',
        input:
          `Explain how to sign "${signLabel.trim().slice(0, 60)}" in ${
            typeof languageMode === 'string' ? languageMode : 'Indian Sign Language (ISL)'
          }. Include hand count, hand shape, palm orientation, movement, and common recognition mistakes.`,
        generation_config: { thinking_level: 'low' },
        store: false,
        response_format: {
          type: 'text',
          mime_type: 'application/json',
          schema: {
            type: 'object',
            properties: {
              signLabel: { type: 'string' },
              handsRequired: { type: 'string' },
              handShape: { type: 'string' },
              orientation: { type: 'string' },
              movement: { type: 'string' },
              cameraTips: {
                type: 'array',
                items: { type: 'string' },
              },
              oftenConfusedWith: { type: 'string' },
            },
            required: [
              'signLabel',
              'handsRequired',
              'handShape',
              'orientation',
              'movement',
              'cameraTips',
              'oftenConfusedWith',
            ],
          },
        },
      });

      const rawJson = interaction.output_text?.trim();
      if (!rawJson) {
        res.status(502).json({ error: 'Empty response while loading sign guide.' });
        return;
      }

      res.json(JSON.parse(rawJson));
    } catch (err) {
      const { status, message } = formatErrorMessage(err);
      res.status(status).json({ error: message });
    }
  });

  if (!isProduction) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(process.cwd(), 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req: Request, res: Response) => {
      const indexHtml = path.join(distDir, 'index.html');
      if (fs.existsSync(indexHtml)) {
        res.sendFile(indexHtml);
      } else {
        res.status(404).send('Build output not found. Run npm run build first.');
      }
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`SignSense ISL server running on http://localhost:${PORT}`);
  });
}

createServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
