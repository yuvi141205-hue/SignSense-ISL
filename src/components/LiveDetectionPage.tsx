import { useCallback, useEffect, useRef, useState } from 'react';
import { Camera, CameraOff, Hand, Loader2, AlertCircle, AlertTriangle } from 'lucide-react';
import type { DetectedHand, PredictionResult, TrainedModelState } from '../types/sign';
import {
  drawHandsOverlay,
  getVideoHandLandmarker,
  mapResultsToHands,
} from '../lib/handLandmarker';
import { extractFeatureVector } from '../lib/features';
import { classifyGeometricSigns } from '../lib/builtInSigns';
import { predictFromModel } from '../lib/mlClassifier';

interface LiveDetectionPageProps {
  cameraActive: boolean;
  onCameraActiveChange: (active: boolean) => void;
  startSignal: number;
  trainedModel: TrainedModelState | null;
}

const UNCERTAIN_THRESHOLD = 0.58;

export function LiveDetectionPage({
  cameraActive,
  onCameraActiveChange,
  startSignal,
  trainedModel,
}: LiveDetectionPageProps) {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [handCount, setHandCount] = useState(0);
  const [prediction, setPrediction] = useState<PredictionResult | null>(null);

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const rafRef = useRef<number | null>(null);
  const modelRef = useRef(trainedModel);
  const historyRef = useRef<string[]>([]);
  const mountedRef = useRef(true);

  useEffect(() => {
    modelRef.current = trainedModel;
  }, [trainedModel]);

  const classify = useCallback((hands: DetectedHand[]): PredictionResult | null => {
    if (hands.length === 0) return null;

    const features = extractFeatureVector(hands);
    const model = modelRef.current;

    const customCandidates = model ? predictFromModel(features, model) : [];
    const builtInCandidates = classifyGeometricSigns(hands);

    let candidates = builtInCandidates;
    if (customCandidates.length > 0 && customCandidates[0].confidence >= 0.6) {
      candidates = customCandidates;
    } else if (customCandidates.length > 0) {
      candidates = [...customCandidates, ...builtInCandidates]
        .sort((a, b) => b.confidence - a.confidence)
        .slice(0, 3);
    }

    const top = candidates[0];
    if (!top) return null;

    historyRef.current.push(top.label);
    if (historyRef.current.length > 6) historyRef.current.shift();

    const votes = new Map<string, number>();
    for (const lbl of historyRef.current) {
      votes.set(lbl, (votes.get(lbl) ?? 0) + 1);
    }

    let chosenLabel = top.label;
    let bestCount = 0;
    for (const [lbl, c] of votes.entries()) {
      if (c > bestCount) {
        bestCount = c;
        chosenLabel = lbl;
      }
    }

    const chosen = candidates.find((c) => c.label === chosenLabel) ?? top;
    const uncertain =
      chosen.label === 'UNCLEAR GESTURE' || chosen.confidence < UNCERTAIN_THRESHOLD;

    return {
      label: chosen.label,
      confidence: chosen.confidence,
      uncertain,
      engine: chosen.engine,
      candidates,
      handCount: hands.length,
      timestamp: Date.now(),
    };
  }, []);

  const stopCamera = useCallback(() => {
    if (rafRef.current) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    onCameraActiveChange(false);
    setHandCount(0);
    setPrediction(null);
    historyRef.current = [];
    const ctx = canvasRef.current?.getContext('2d');
    if (ctx && canvasRef.current) {
      ctx.clearRect(0, 0, canvasRef.current.width, canvasRef.current.height);
    }
  }, [onCameraActiveChange]);

  const startCamera = useCallback(async () => {
    setError(null);
    setLoading(true);
    historyRef.current = [];

    try {
      const landmarker = await getVideoHandLandmarker();
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'user' },
        audio: false,
      });

      if (!mountedRef.current) {
        stream.getTracks().forEach((t) => t.stop());
        return;
      }

      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      setLoading(false);
      onCameraActiveChange(true);

      let lastVideoTime = -1;
      const loop = () => {
        const video = videoRef.current;
        const canvas = canvasRef.current;
        if (!video || !canvas || !streamRef.current) return;

        if (video.readyState >= 2 && video.currentTime !== lastVideoTime) {
          lastVideoTime = video.currentTime;
          if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
            canvas.width = video.videoWidth;
            canvas.height = video.videoHeight;
          }

          const result = landmarker.detectForVideo(video, performance.now());
          const hands = mapResultsToHands(result);
          setHandCount(hands.length);

          const ctx = canvas.getContext('2d');
          if (ctx) {
            drawHandsOverlay(ctx, hands, canvas.width, canvas.height, true);
          }

          setPrediction(classify(hands));
        }

        rafRef.current = requestAnimationFrame(loop);
      };

      rafRef.current = requestAnimationFrame(loop);
    } catch (err) {
      setLoading(false);
      onCameraActiveChange(false);
      setError(
        err instanceof Error
          ? err.message
          : 'Unable to access your camera or load the hand tracker.'
      );
    }
  }, [classify, onCameraActiveChange]);

  const lastSignalRef = useRef(0);
  useEffect(() => {
    if (startSignal === 0 || startSignal === lastSignalRef.current) return;
    lastSignalRef.current = startSignal;
    if (cameraActive) {
      stopCamera();
    } else {
      startCamera();
    }
  }, [startSignal, cameraActive, startCamera, stopCamera]);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      stopCamera();
    };
  }, [stopCamera]);

  return (
    <div className="mx-auto flex w-full max-w-[1160px] flex-col gap-6">
      <div className="text-center">
        <h1 className="font-display text-3xl font-semibold tracking-tight text-[#241F31] sm:text-4xl">
          Live Detection
        </h1>
        <p className="mt-1.5 text-sm text-[#6B6380]">
          Show a sign in front of your camera to see the detected gesture in real time.
        </p>
      </div>

      <div className="grid grid-cols-1 items-start gap-6 lg:grid-cols-12">
        {/* Camera Stage */}
        <div className="overflow-hidden rounded-3xl border border-[#E5DDF4] bg-white shadow-[0_12px_40px_-20px_rgba(109,92,174,0.28)] lg:col-span-8">
          <div className="relative aspect-video w-full bg-[#EFEBF7]">
            <video
              ref={videoRef}
              playsInline
              muted
              className={`h-full w-full scale-x-[-1] object-cover transition-opacity duration-200 ${
                cameraActive ? 'opacity-100' : 'opacity-0'
              }`}
            />
            <canvas
              ref={canvasRef}
              className="pointer-events-none absolute inset-0 h-full w-full object-cover"
            />

            {!cameraActive && (
              <div className="absolute inset-0 flex flex-col items-center justify-center bg-gradient-to-br from-[#F1ECFA] via-[#EEF7F3] to-[#FAEEF3] px-6 text-center">
                <div className="flex h-16 w-16 items-center justify-center rounded-2xl bg-white/90 text-[#6D5CAE] shadow-sm">
                  <Hand className="h-7 w-7" />
                </div>
                <p className="mt-4 font-display text-xl font-medium text-[#241F31]">
                  Camera is ready
                </p>
                <p className="mt-1 max-w-xs text-xs text-[#6B6380]">
                  Click below to start detecting hand gestures and any custom signs you have trained.
                </p>
                <button
                  type="button"
                  onClick={startCamera}
                  disabled={loading}
                  className="mt-5 inline-flex h-11 items-center gap-2 rounded-xl bg-[#6D5CAE] px-6 text-sm font-medium text-white shadow-sm transition-colors hover:bg-[#5B4B9A] disabled:opacity-60"
                >
                  {loading ? (
                    <>
                      <Loader2 className="h-4 w-4 animate-spin" />
                      <span>Starting...</span>
                    </>
                  ) : (
                    <>
                      <Camera className="h-4 w-4" />
                      <span>Start Camera</span>
                    </>
                  )}
                </button>
              </div>
            )}
          </div>

          <div className="flex items-center justify-between border-t border-[#EFEAF7] px-5 py-3 text-xs text-[#6B6380]">
            <span className="font-mono tabular-nums">
              {cameraActive ? `${handCount} hand(s) visible` : 'Waiting to start'}
            </span>
            {cameraActive && (
              <button
                type="button"
                onClick={stopCamera}
                className="inline-flex items-center gap-1.5 font-medium text-[#B8516D] hover:underline"
              >
                <CameraOff className="h-3.5 w-3.5" />
                <span>Stop Camera</span>
              </button>
            )}
          </div>
        </div>

        {/* Detected Output Card */}
        <div className="space-y-4 lg:col-span-4">
          <div className="rounded-3xl border border-[#E5DDF4] bg-white p-6 shadow-[0_12px_40px_-20px_rgba(109,92,174,0.22)]">
            <div className="text-xs font-medium text-[#807699]">Detected Sign</div>
            <div className="mt-2 font-display text-3xl font-semibold tracking-tight text-[#241F31]">
              {prediction ? prediction.label : cameraActive ? 'Show a hand' : '—'}
            </div>

            {prediction && (
              <div className="mt-5 space-y-2">
                <div className="flex items-center justify-between text-xs">
                  <span className="text-[#6B6380]">Confidence</span>
                  <span className="font-mono font-medium text-[#241F31] tabular-nums">
                    {Math.round(prediction.confidence * 100)}%
                  </span>
                </div>
                <div className="h-2.5 w-full overflow-hidden rounded-full bg-[#F1ECFA]">
                  <div
                    className={`h-full rounded-full transition-all duration-150 ${
                      prediction.uncertain ? 'bg-[#E8B173]' : 'bg-[#5BB8A5]'
                    }`}
                    style={{ width: `${Math.max(3, Math.round(prediction.confidence * 100))}%` }}
                  />
                </div>
                <div className="pt-1 text-xs text-[#807699]">
                  {prediction.engine === 'Custom ML'
                    ? 'Matched from your trained signs'
                    : 'Matched from built-in hand gesture'}
                </div>
              </div>
            )}

            {prediction?.uncertain && (
              <div className="mt-4 flex items-start gap-2 rounded-2xl bg-[#FDF4E7] p-3.5 text-xs text-[#855A24]">
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
                <span>Uncertain sign. Try holding your hand steadier in bright light.</span>
              </div>
            )}
          </div>

          {error && (
            <div className="flex items-start gap-2 rounded-2xl bg-[#FCEEF2] p-4 text-xs text-[#9C3B57]">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
              <span>{error}</span>
            </div>
          )}

          {trainedModel && trainedModel.classes.length > 0 && (
            <div className="rounded-3xl border border-[#DCEFE8] bg-[#F2FBF7] p-5">
              <div className="text-xs font-medium text-[#3E7E70]">Added Custom Signs</div>
              <div className="mt-2 flex flex-wrap gap-x-2.5 gap-y-1 text-sm font-medium text-[#241F31]">
                {trainedModel.classes.map((cls, i) => (
                  <span key={cls}>
                    {cls}
                    {i < trainedModel.classes.length - 1 && (
                      <span className="ml-2.5 text-[#9CC9BC]" aria-hidden="true">·</span>
                    )}
                  </span>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
