import type { BuiltInSignInfo, DetectedHand, PredictionCandidate } from '../types/sign';
import { dist2D, getFingerStates } from './features';

export const BUILT_IN_SIGNS: BuiltInSignInfo[] = [
  { label: 'NAMASTE', displayMeaning: 'Hello / Respectful greeting', category: 'Greeting', hands: '2 hands', shortCue: 'Both palms joined upright at chest' },
  { label: 'HELLO / STOP', displayMeaning: 'Open palm greeting or stop', category: 'Greeting', hands: '1 hand', shortCue: 'All 5 fingers extended upright' },
  { label: 'THUMBS UP', displayMeaning: 'Good / Agree / Yes', category: 'Response', hands: '1 hand', shortCue: 'Fist closed with thumb pointing up' },
  { label: 'THUMBS DOWN', displayMeaning: 'Bad / Disagree', category: 'Response', hands: '1 hand', shortCue: 'Fist closed with thumb pointing down' },
  { label: 'PEACE / V', displayMeaning: 'Peace / Number 2 / Victory', category: 'Expression', hands: '1 hand', shortCue: 'Index and middle extended in V' },
  { label: 'OK / FINE', displayMeaning: 'Okay / Understand / Perfect', category: 'Response', hands: '1 hand', shortCue: 'Thumb and index touch in a circle' },
  { label: 'I LOVE YOU', displayMeaning: 'Affection / ILY sign', category: 'Expression', hands: '1 hand', shortCue: 'Thumb, index, and pinky extended' },
  { label: 'CALL ME', displayMeaning: 'Phone / Call gesture', category: 'Expression', hands: '1 hand', shortCue: 'Thumb and pinky extended outward' },
  { label: 'POINT / YOU', displayMeaning: 'Attention / You / One', category: 'Number', hands: '1 hand', shortCue: 'Index finger extended alone' },
  { label: 'FIST / YES', displayMeaning: 'Closed fist / Letter A or S', category: 'Response', hands: '1 hand', shortCue: 'All fingers curled into palm' },
  { label: 'THREE', displayMeaning: 'Number 3', category: 'Number', hands: '1 hand', shortCue: 'Index, middle, ring extended' },
  { label: 'FOUR', displayMeaning: 'Number 4', category: 'Number', hands: '1 hand', shortCue: 'Four fingers up, thumb folded' },
  { label: 'FIVE', displayMeaning: 'Number 5 (spread palm)', category: 'Number', hands: '1 hand', shortCue: 'All five fingers spread wide' },
];

export function classifyGeometricSigns(hands: DetectedHand[]): PredictionCandidate[] {
  if (hands.length === 0) return [];

  const scores = new Map<string, number>();
  const bump = (label: string, val: number) => {
    scores.set(label, Math.max(scores.get(label) ?? 0, val));
  };

  // Two-hand check: NAMASTE (both palms joined upright with wrists and middle tips close)
  if (hands.length >= 2) {
    const h1 = hands[0];
    const h2 = hands[1];
    const f1 = getFingerStates(h1);
    const f2 = getFingerStates(h2);
    const avgScale = Math.max((f1.palmScale + f2.palmScale) / 2, 0.001);
    const wristDist = dist2D(h1.landmarks[0], h2.landmarks[0]) / avgScale;
    const midTipDist = dist2D(h1.landmarks[12], h2.landmarks[12]) / avgScale;
    const bothOpen =
      f1.indexExt && f1.middleExt && f1.ringExt && f2.indexExt && f2.middleExt && f2.ringExt;

    if (bothOpen && wristDist < 1.35 && midTipDist < 1.25) {
      bump('NAMASTE', Math.min(0.95, 0.96 - (wristDist + midTipDist) * 0.1));
    }
  }

  // Primary hand geometric checks
  const hand = hands[0];
  const f = getFingerStates(hand);
  const spreadCheck = f.indexMiddleGap;

  // Open palm (HELLO / STOP / FIVE)
  if (f.indexExt && f.middleExt && f.ringExt && f.pinkyExt && f.thumbOut) {
    if (spreadCheck > 0.45) {
      bump('FIVE', 0.87);
      bump('HELLO / STOP', 0.78);
    } else {
      bump('HELLO / STOP', 0.89);
      bump('FIVE', 0.72);
    }
  }

  // FOUR
  if (f.indexExt && f.middleExt && f.ringExt && f.pinkyExt && !f.thumbOut) {
    bump('FOUR', 0.9);
  }

  // THREE
  if (f.indexExt && f.middleExt && f.ringExt && !f.pinkyExt && !f.thumbOut) {
    bump('THREE', 0.88);
  }

  // PEACE / V
  if (f.indexExt && f.middleExt && !f.ringExt && !f.pinkyExt && !f.thumbOut) {
    bump('PEACE / V', spreadCheck > 0.34 ? 0.92 : 0.81);
  }

  // OK / FINE (thumb + index pinched, other fingers extended)
  if (f.thumbIndexPinch < 0.42 && f.middleExt && f.ringExt && f.pinkyExt) {
    bump('OK / FINE', Math.min(0.94, 0.95 - f.thumbIndexPinch * 0.5));
  }

  // I LOVE YOU (thumb, index, pinky extended; middle & ring curled)
  if (f.thumbOut && f.indexExt && !f.middleExt && !f.ringExt && f.pinkyExt) {
    bump('I LOVE YOU', 0.92);
  }

  // CALL ME (thumb & pinky extended; middle 3 curled)
  if (f.thumbOut && !f.indexExt && !f.middleExt && !f.ringExt && f.pinkyExt) {
    bump('CALL ME', 0.9);
  }

  // POINT / YOU / ONE
  if (f.indexExt && !f.middleExt && !f.ringExt && !f.pinkyExt && !f.thumbOut) {
    bump('POINT / YOU', 0.86);
  }

  // THUMBS UP / DOWN
  if (f.indexCurl && f.middleCurl && f.ringCurl && f.pinkyCurl) {
    if (f.thumbUp) {
      bump('THUMBS UP', 0.91);
    } else if (f.thumbDown) {
      bump('THUMBS DOWN', 0.89);
    } else if (!f.thumbOut) {
      bump('FIST / YES', 0.84);
    } else {
      bump('FIST / YES', 0.62);
    }
  }

  const sorted = Array.from(scores.entries())
    .sort((a, b) => b[1] - a[1])
    .slice(0, 4)
    .map(([label, confidence]) => ({
      label,
      confidence,
      engine: 'Geometric' as const,
    }));

  if (sorted.length === 0) {
    return [{ label: 'UNCLEAR GESTURE', confidence: 0.25, engine: 'Geometric' }];
  }

  return sorted;
}
