export interface Landmark {
  x: number;
  y: number;
  z: number;
}

export interface DetectedHand {
  landmarks: Landmark[];
  worldLandmarks?: Landmark[];
  handedness: 'Left' | 'Right';
  score: number;
}

export type DetectionSource = 'webcam' | 'upload';
export type DetectionEngine = 'hybrid' | 'ml' | 'geometric';
export type SignMode = 'ISL' | 'ASL' | 'Common Gestures';
export type ClassifierAlgorithm = 'knn' | 'centroid';
export type AppTab = 'detect' | 'train' | 'about';

export interface PredictionCandidate {
  label: string;
  confidence: number;
  engine: 'Custom ML' | 'Geometric';
}

export interface PredictionResult {
  label: string;
  confidence: number;
  uncertain: boolean;
  engine: 'Custom ML' | 'Geometric' | 'Gemini AI';
  candidates: PredictionCandidate[];
  handCount: number;
  timestamp: number;
  note?: string;
}

export interface DatasetSample {
  id: string;
  label: string;
  features: number[];
  handCount: number;
  createdAt: number;
  source: 'webcam' | 'upload';
}

export interface PerClassMetric {
  label: string;
  support: number;
  precision: number;
  recall: number;
  f1: number;
  truePositives: number;
  mostConfusedWith: string | null;
}

export interface EvaluationReport {
  algorithm: ClassifierAlgorithm;
  kValue: number;
  trainRatio: number;
  trainedAt: number;
  classes: string[];
  totalSamples: number;
  trainCount: number;
  testCount: number;
  accuracy: number;
  macroPrecision: number;
  macroRecall: number;
  macroF1: number;
  confusionMatrix: number[][];
  perClass: PerClassMetric[];
}

export interface TrainedModelState {
  algorithm: ClassifierAlgorithm;
  kValue: number;
  classes: string[];
  trainSamples: DatasetSample[];
  centroids: Record<string, number[]>;
  evaluation: EvaluationReport;
}

export interface PredictionLogEntry {
  id: string;
  timestamp: number;
  label: string;
  confidence: number;
  uncertain: boolean;
  engine: 'Custom ML' | 'Geometric' | 'Gemini AI';
  handCount: number;
}

export interface GeminiRecognitionResponse {
  label: string;
  confidence: number;
  uncertain: boolean;
  handCountVisible: number;
  signSystem: string;
  explanation: string;
  alternatives: string[];
  accuracyTip: string;
}

export interface GeminiComposeResponse {
  englishSentence: string;
  hindiSentence: string;
  briefNote: string;
}

export interface GeminiGuideResponse {
  signLabel: string;
  handsRequired: string;
  handShape: string;
  orientation: string;
  movement: string;
  cameraTips: string[];
  oftenConfusedWith: string;
}

export interface BuiltInSignInfo {
  label: string;
  displayMeaning: string;
  category: 'Greeting' | 'Response' | 'Number' | 'Expression';
  hands: '1 hand' | '2 hands';
  shortCue: string;
}
