import type { DetectedHand, Landmark } from '../types/sign';

export function dist2D(a: Landmark, b: Landmark): number {
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  return Math.hypot(dx, dy);
}

export function dist3D(a: Landmark, b: Landmark): number {
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  const dz = a.z - b.z;
  return Math.hypot(dx, dy, dz);
}

function normalizeSingleHand(landmarks: Landmark[]): number[] {
  const wrist = landmarks[0];
  const middleMcp = landmarks[9];
  const scale = Math.max(dist2D(wrist, middleMcp), 0.001);

  const vec: number[] = [];

  // Wrist-centered, palm-scaled 21 landmarks (63 features)
  for (let i = 0; i < 21; i++) {
    const p = landmarks[i];
    vec.push((p.x - wrist.x) / scale);
    vec.push((p.y - wrist.y) / scale);
    vec.push((p.z - wrist.z) / scale);
  }

  // Geometric fingertip-to-wrist distances (5 features)
  const tips = [4, 8, 12, 16, 20];
  for (const tipIdx of tips) {
    vec.push(dist2D(wrist, landmarks[tipIdx]) / scale);
  }

  // Thumb-to-finger pinch distances (4 features)
  for (const tipIdx of [8, 12, 16, 20]) {
    vec.push(dist2D(landmarks[4], landmarks[tipIdx]) / scale);
  }

  return vec; // 72 features per hand
}

const SINGLE_HAND_FEATURE_SIZE = 72;

/**
 * Produces a fixed-length feature vector (147 dims) supporting 1 or 2 hands:
 * [primaryHand (72), secondaryHand or zeros (72), hasTwoHands (1), wristDistNorm (1), fingertipDistNorm (1)]
 */
export function extractFeatureVector(hands: DetectedHand[]): number[] {
  if (hands.length === 0) return [];

  // Sort consistently so primary hand is deterministic regardless of detection order
  const sorted = [...hands].sort((a, b) => a.landmarks[0].x - b.landmarks[0].x);
  const first = normalizeSingleHand(sorted[0].landmarks);

  if (sorted.length >= 2) {
    const second = normalizeSingleHand(sorted[1].landmarks);
    const scale = Math.max(
      dist2D(sorted[0].landmarks[0], sorted[0].landmarks[9]),
      dist2D(sorted[1].landmarks[0], sorted[1].landmarks[9]),
      0.001
    );
    const wristGap = dist2D(sorted[0].landmarks[0], sorted[1].landmarks[0]) / scale;
    const middleGap = dist2D(sorted[0].landmarks[12], sorted[1].landmarks[12]) / scale;
    return [...first, ...second, 1, wristGap, middleGap];
  }

  const zeroPad = new Array(SINGLE_HAND_FEATURE_SIZE).fill(0);
  return [...first, ...zeroPad, 0, 0, 0];
}

export function getFingerStates(hand: DetectedHand) {
  const lm = hand.landmarks;
  const wrist = lm[0];
  const palmScale = Math.max(dist2D(wrist, lm[9]), 0.001);

  const isExtended = (tip: number, pip: number) =>
    dist2D(wrist, lm[tip]) > dist2D(wrist, lm[pip]) * 1.12;

  const isCurled = (tip: number, mcp: number) =>
    dist2D(wrist, lm[tip]) < dist2D(wrist, lm[mcp]) * 1.15;

  // Thumb check compares distance to pinky MCP (17) vs thumb IP (3)
  const thumbOut = dist2D(lm[4], lm[17]) > dist2D(lm[3], lm[17]) * 1.16;
  const thumbUp = lm[4].y < lm[3].y - palmScale * 0.14 && lm[4].y < lm[5].y - palmScale * 0.08;
  const thumbDown = lm[4].y > lm[3].y + palmScale * 0.14 && lm[4].y > lm[17].y + palmScale * 0.05;

  const indexExt = isExtended(8, 6);
  const middleExt = isExtended(12, 10);
  const ringExt = isExtended(16, 14);
  const pinkyExt = isExtended(20, 18);

  const indexCurl = isCurled(8, 5);
  const middleCurl = isCurled(12, 9);
  const ringCurl = isCurled(16, 13);
  const pinkyCurl = isCurled(20, 17);

  const thumbIndexPinch = dist2D(lm[4], lm[8]) / palmScale;
  const indexMiddleGap = dist2D(lm[8], lm[12]) / palmScale;

  return {
    palmScale,
    thumbOut,
    thumbUp,
    thumbDown,
    indexExt,
    middleExt,
    ringExt,
    pinkyExt,
    indexCurl,
    middleCurl,
    ringCurl,
    pinkyCurl,
    thumbIndexPinch,
    indexMiddleGap,
    extendedCount:
      (indexExt ? 1 : 0) +
      (middleExt ? 1 : 0) +
      (ringExt ? 1 : 0) +
      (pinkyExt ? 1 : 0) +
      (thumbOut ? 1 : 0),
  };
}

export function buildLandmarkSummary(hands: DetectedHand[]): string {
  if (hands.length === 0) return 'No hands detected by MediaPipe.';

  const lines: string[] = [];
  hands.forEach((h, i) => {
    const f = getFingerStates(h);
    const extended = [
      f.thumbOut ? 'thumb' : null,
      f.indexExt ? 'index' : null,
      f.middleExt ? 'middle' : null,
      f.ringExt ? 'ring' : null,
      f.pinkyExt ? 'pinky' : null,
    ].filter(Boolean);

    lines.push(
      `Hand ${i + 1} (${h.handedness}, score ${Math.round(h.score * 100)}%): ` +
        `extended fingers=[${extended.join(', ') || 'none'}], ` +
        `thumb-index pinch=${f.thumbIndexPinch.toFixed(2)}, ` +
        `wrist=(${h.landmarks[0].x.toFixed(2)}, ${h.landmarks[0].y.toFixed(2)})`
    );
  });

  if (hands.length >= 2) {
    const scale = Math.max(dist2D(hands[0].landmarks[0], hands[0].landmarks[9]), 0.001);
    const wristGap = dist2D(hands[0].landmarks[0], hands[1].landmarks[0]) / scale;
    const palmGap = dist2D(hands[0].landmarks[9], hands[1].landmarks[9]) / scale;
    lines.push(`Two-hand spacing: wristGap=${wristGap.toFixed(2)}, palmGap=${palmGap.toFixed(2)}`);
  }

  return lines.join('\n');
}
