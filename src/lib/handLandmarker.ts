import { FilesetResolver, HandLandmarker } from '@mediapipe/tasks-vision';
import type { DetectedHand, Landmark } from '../types/sign';

export const HAND_CONNECTIONS: ReadonlyArray<[number, number]> = [
  [0, 1], [1, 2], [2, 3], [3, 4],       // Thumb
  [0, 5], [5, 6], [6, 7], [7, 8],       // Index
  [5, 9], [9, 10], [10, 11], [11, 12],  // Middle
  [9, 13], [13, 14], [14, 15], [15, 16],// Ring
  [13, 17], [17, 18], [18, 19], [19, 20], // Pinky
  [0, 17],                              // Palm base
];

let landmarkerPromise: Promise<HandLandmarker> | null = null;
let imageLandmarkerPromise: Promise<HandLandmarker> | null = null;

const WASM_CDN = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.22-rc.20250304/wasm';
const MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';

async function createLandmarker(runningMode: 'VIDEO' | 'IMAGE'): Promise<HandLandmarker> {
  const vision = await FilesetResolver.forVisionTasks(WASM_CDN);

  try {
    return await HandLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath: MODEL_URL,
        delegate: 'GPU',
      },
      runningMode,
      numHands: 2,
      minHandDetectionConfidence: 0.5,
      minHandPresenceConfidence: 0.5,
      minTrackingConfidence: 0.5,
    });
  } catch {
    return await HandLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath: MODEL_URL,
        delegate: 'CPU',
      },
      runningMode,
      numHands: 2,
      minHandDetectionConfidence: 0.5,
      minHandPresenceConfidence: 0.5,
      minTrackingConfidence: 0.5,
    });
  }
}

export function getVideoHandLandmarker(): Promise<HandLandmarker> {
  if (!landmarkerPromise) {
    landmarkerPromise = createLandmarker('VIDEO').catch((err) => {
      landmarkerPromise = null;
      throw err;
    });
  }
  return landmarkerPromise;
}

export function getImageHandLandmarker(): Promise<HandLandmarker> {
  if (!imageLandmarkerPromise) {
    imageLandmarkerPromise = createLandmarker('IMAGE').catch((err) => {
      imageLandmarkerPromise = null;
      throw err;
    });
  }
  return imageLandmarkerPromise;
}

export function mapResultsToHands(result: {
  landmarks?: Landmark[][];
  worldLandmarks?: Landmark[][];
  handednesses?: Array<Array<{ categoryName: string; score: number }>>;
}): DetectedHand[] {
  const allLandmarks = result.landmarks ?? [];
  return allLandmarks.map((landmarks, idx) => {
    const handednessEntry = result.handednesses?.[idx]?.[0];
    const rawSide = handednessEntry?.categoryName === 'Left' ? 'Left' : 'Right';
    return {
      landmarks,
      worldLandmarks: result.worldLandmarks?.[idx],
      handedness: rawSide,
      score: handednessEntry?.score ?? 0,
    };
  });
}

export function drawHandsOverlay(
  ctx: CanvasRenderingContext2D,
  hands: DetectedHand[],
  width: number,
  height: number,
  mirrored: boolean,
  showLabels = true
) {
  ctx.clearRect(0, 0, width, height);
  if (hands.length === 0) return;

  const mapX = (x: number) => (mirrored ? (1 - x) * width : x * width);
  const mapY = (y: number) => y * height;

  for (const hand of hands) {
    const pts = hand.landmarks;
    const strokeColor = hand.handedness === 'Right' ? '#7AA7F0' : '#5BB8A5';

    // Soft outer halo for legibility on live webcam frames
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.strokeStyle = 'rgba(36, 31, 49, 0.4)';
    ctx.lineWidth = Math.max(4, Math.round(width / 200));
    ctx.beginPath();
    for (const [start, end] of HAND_CONNECTIONS) {
      const a = pts[start];
      const b = pts[end];
      if (!a || !b) continue;
      ctx.moveTo(mapX(a.x), mapY(a.y));
      ctx.lineTo(mapX(b.x), mapY(b.y));
    }
    ctx.stroke();

    ctx.strokeStyle = strokeColor;
    ctx.lineWidth = Math.max(2, Math.round(width / 320));
    ctx.beginPath();
    for (const [start, end] of HAND_CONNECTIONS) {
      const a = pts[start];
      const b = pts[end];
      if (!a || !b) continue;
      ctx.moveTo(mapX(a.x), mapY(a.y));
      ctx.lineTo(mapX(b.x), mapY(b.y));
    }
    ctx.stroke();

    const jointRadius = Math.max(3, Math.round(width / 210));
    const tipIndices = new Set([4, 8, 12, 16, 20]);
    for (let i = 0; i < pts.length; i++) {
      const p = pts[i];
      const x = mapX(p.x);
      const y = mapY(p.y);
      ctx.beginPath();
      ctx.arc(x, y, tipIndices.has(i) ? jointRadius + 1.75 : jointRadius, 0, Math.PI * 2);
      ctx.fillStyle = tipIndices.has(i) ? '#FFFFFF' : strokeColor;
      ctx.fill();
      ctx.lineWidth = 1.5;
      ctx.strokeStyle = tipIndices.has(i) ? strokeColor : '#241F31';
      ctx.stroke();
    }

    if (showLabels && pts[0]) {
      const wx = mapX(pts[0].x);
      const wy = Math.min(height - 14, mapY(pts[0].y) + 22);
      ctx.font = '500 11px "IBM Plex Mono", monospace';
      const label = `${hand.handedness} ${Math.round(hand.score * 100)}%`;
      const metrics = ctx.measureText(label);
      ctx.fillStyle = 'rgba(255, 255, 255, 0.9)';
      ctx.beginPath();
      ctx.roundRect(wx - metrics.width / 2 - 7, wy - 11, metrics.width + 14, 19, 6);
      ctx.fill();
      ctx.fillStyle = '#241F31';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(label, wx, wy - 1.5);
    }
  }
}
