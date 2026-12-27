import type {
  ClassifierAlgorithm,
  DatasetSample,
  EvaluationReport,
  PerClassMetric,
  PredictionCandidate,
  TrainedModelState,
} from '../types/sign';

export const DATASET_STORAGE_KEY = 'signsense_isl_dataset_v1';
export const MODEL_STORAGE_KEY = 'signsense_isl_model_v1';
export const LOG_STORAGE_KEY = 'signsense_isl_logs_v1';

function euclideanDistance(a: number[], b: number[]): number {
  let sum = 0;
  const len = Math.min(a.length, b.length);
  for (let i = 0; i < len; i++) {
    const d = a[i] - b[i];
    sum += d * d;
  }
  return Math.sqrt(sum);
}

// Deterministic seeded shuffle (Mulberry32) so train/test split is reproducible
function seededShuffle<T>(items: T[], seed: number): T[] {
  const arr = [...items];
  let s = seed >>> 0;
  const rand = () => {
    s += 0x6d2b79f5;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t ^= t + Math.imul(t ^ (t >>> 7), 61 | t);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
  return arr;
}

function computeCentroids(samples: DatasetSample[], classes: string[]): Record<string, number[]> {
  const centroids: Record<string, number[]> = {};
  for (const label of classes) {
    const group = samples.filter((s) => s.label === label);
    if (group.length === 0) continue;
    const dim = group[0].features.length;
    const mean = new Array(dim).fill(0);
    for (const s of group) {
      for (let i = 0; i < dim; i++) {
        mean[i] += s.features[i] ?? 0;
      }
    }
    for (let i = 0; i < dim; i++) {
      mean[i] /= group.length;
    }
    centroids[label] = mean;
  }
  return centroids;
}

export function predictFromModel(
  features: number[],
  model: TrainedModelState | null
): PredictionCandidate[] {
  if (!model || features.length === 0 || model.classes.length === 0) return [];

  if (model.algorithm === 'centroid') {
    const raw = model.classes
      .map((label) => {
        const c = model.centroids[label];
        if (!c) return null;
        const dist = euclideanDistance(features, c);
        // Smooth inverse exponential affinity score
        return { label, score: Math.exp(-dist * 0.28) };
      })
      .filter((x): x is { label: string; score: number } => x !== null);

    const total = raw.reduce((acc, x) => acc + x.score, 0) || 1;
    return raw
      .sort((a, b) => b.score - a.score)
      .slice(0, 4)
      .map((item) => ({
        label: item.label,
        confidence: Math.min(0.99, item.score / total),
        engine: 'Custom ML' as const,
      }));
  }

  // Distance-weighted k-Nearest Neighbors
  const k = Math.max(1, Math.min(model.kValue, model.trainSamples.length));
  const neighbors = model.trainSamples
    .map((sample) => ({
      label: sample.label,
      dist: euclideanDistance(features, sample.features),
    }))
    .sort((a, b) => a.dist - b.dist)
    .slice(0, k);

  const weights = new Map<string, number>();
  let totalWeight = 0;
  for (const n of neighbors) {
    const w = 1 / (n.dist + 0.08);
    weights.set(n.label, (weights.get(n.label) ?? 0) + w);
    totalWeight += w;
  }

  // Penalize very far out-of-distribution hands
  const nearestDist = neighbors[0]?.dist ?? 99;
  const distancePenalty = nearestDist > 4.2 ? Math.max(0.25, 1 - (nearestDist - 4.2) * 0.14) : 1;

  return Array.from(weights.entries())
    .sort((a, b) => b[1] - a[1])
    .slice(0, 4)
    .map(([label, weight]) => ({
      label,
      confidence: Math.min(0.99, (weight / (totalWeight || 1)) * distancePenalty),
      engine: 'Custom ML' as const,
    }));
}

export function trainAndEvaluateDataset(
  samples: DatasetSample[],
  algorithm: ClassifierAlgorithm,
  kValue: number,
  trainRatio: number
): TrainedModelState {
  const classes = Array.from(new Set(samples.map((s) => s.label))).sort();
  if (classes.length < 2) {
    throw new Error('Collect samples for at least 2 different sign classes before training.');
  }

  // Stratified train/test split using contiguous blocks per class first to reduce near-identical frame leakage
  const trainSet: DatasetSample[] = [];
  const testSet: DatasetSample[] = [];

  for (const label of classes) {
    const classSamples = samples
      .filter((s) => s.label === label)
      .sort((a, b) => a.createdAt - b.createdAt);

    if (classSamples.length < 2) {
      throw new Error(`Class "${label}" needs at least 2 samples (recommended: 10+ per class).`);
    }

    const splitIdx = Math.max(1, Math.min(classSamples.length - 1, Math.round(classSamples.length * trainRatio)));
    // Use temporal chunking when >= 6 samples so consecutive webcam bursts aren't mixed across train/test
    if (classSamples.length >= 6) {
      trainSet.push(...classSamples.slice(0, splitIdx));
      testSet.push(...classSamples.slice(splitIdx));
    } else {
      const shuffled = seededShuffle(classSamples, 2026);
      trainSet.push(...shuffled.slice(0, splitIdx));
      testSet.push(...shuffled.slice(splitIdx));
    }
  }

  const evalModel: TrainedModelState = {
    algorithm,
    kValue,
    classes,
    trainSamples: trainSet,
    centroids: computeCentroids(trainSet, classes),
    evaluation: {
      algorithm,
      kValue,
      trainRatio,
      trainedAt: Date.now(),
      classes,
      totalSamples: samples.length,
      trainCount: trainSet.length,
      testCount: testSet.length,
      accuracy: 0,
      macroPrecision: 0,
      macroRecall: 0,
      macroF1: 0,
      confusionMatrix: [],
      perClass: [],
    },
  };

  const n = classes.length;
  const labelToIdx = new Map(classes.map((c, idx) => [c, idx]));
  const confusionMatrix: number[][] = Array.from({ length: n }, () => new Array(n).fill(0));
  let correct = 0;

  for (const testSample of testSet) {
    const preds = predictFromModel(testSample.features, evalModel);
    const predictedLabel = preds[0]?.label ?? classes[0];
    const actualIdx = labelToIdx.get(testSample.label) ?? 0;
    const predIdx = labelToIdx.get(predictedLabel) ?? 0;
    confusionMatrix[actualIdx][predIdx] += 1;
    if (actualIdx === predIdx) correct += 1;
  }

  const perClass: PerClassMetric[] = classes.map((label, i) => {
    const tp = confusionMatrix[i][i];
    const rowSum = confusionMatrix[i].reduce((a, b) => a + b, 0);
    let colSum = 0;
    let maxWrong = 0;
    let confusedWith: string | null = null;
    for (let j = 0; j < n; j++) {
      colSum += confusionMatrix[j][i];
      if (j !== i && confusionMatrix[i][j] > maxWrong) {
        maxWrong = confusionMatrix[i][j];
        confusedWith = classes[j];
      }
    }

    const precision = colSum > 0 ? tp / colSum : 0;
    const recall = rowSum > 0 ? tp / rowSum : 0;
    const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;

    return {
      label,
      support: rowSum,
      precision,
      recall,
      f1,
      truePositives: tp,
      mostConfusedWith: confusedWith,
    };
  });

  const accuracy = testSet.length > 0 ? correct / testSet.length : 0;
  const macroPrecision = perClass.reduce((s, c) => s + c.precision, 0) / n;
  const macroRecall = perClass.reduce((s, c) => s + c.recall, 0) / n;
  const macroF1 = perClass.reduce((s, c) => s + c.f1, 0) / n;

  const evaluation: EvaluationReport = {
    algorithm,
    kValue,
    trainRatio,
    trainedAt: Date.now(),
    classes,
    totalSamples: samples.length,
    trainCount: trainSet.length,
    testCount: testSet.length,
    accuracy,
    macroPrecision,
    macroRecall,
    macroF1,
    confusionMatrix,
    perClass,
  };

  // Final runtime model fits on full dataset after reporting honest held-out metrics
  return {
    algorithm,
    kValue,
    classes,
    trainSamples: samples,
    centroids: computeCentroids(samples, classes),
    evaluation,
  };
}

export function loadFromStorage<T>(key: string, fallback: T): T {
  try {
    const raw = localStorage.getItem(key);
    if (!raw) return fallback;
    return JSON.parse(raw) as T;
  } catch {
    return fallback;
  }
}

export function saveToStorage<T>(key: string, value: T): void {
  try {
    localStorage.setItem(key, JSON.stringify(value));
  } catch {
    // Ignore storage quota errors silently
  }
}
