import { useEffect, useMemo, useRef, useState } from 'react';
import { Camera, CameraOff, Loader2, CheckCircle2, AlertCircle, Trash2 } from 'lucide-react';
import type { DatasetSample, DetectedHand, TrainedModelState } from '../types/sign';
import { extractFeatureVector } from '../lib/features';
import {
  drawHandsOverlay,
  getVideoHandLandmarker,
  mapResultsToHands,
} from '../lib/handLandmarker';
import { trainAndEvaluateDataset } from '../lib/mlClassifier';

interface TrainSignPageProps {
  dataset: DatasetSample[];
  onAddSamples: (samples: DatasetSample[]) => void;
  onDeleteClass: (label: string) => void;
  onModelTrained: (model: TrainedModelState | null) => void;
  onGoToLive: () => void;
}

export function TrainSignPage({
  dataset,
  onAddSamples,
  onDeleteClass,
  onModelTrained,
  onGoToLive,
}: TrainSignPageProps) {
  const [signName, setSignName] = useState('');
  const [cameraActive, setCameraActive] = useState(false);
  const [loading, setLoading] = useState(false);
  const [handCount, setHandCount] = useState(0);
  const [capturing, setCapturing] = useState(false);
  const [capturedCount, setCapturedCount] = useState(0);
  const [message, setMessage] = useState<{ type: 'ok' | 'err'; text: string } | null>(null);

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const rafRef = useRef<number | null>(null);
  const burstRef = useRef<number | null>(null);
  const latestHandsRef = useRef<DetectedHand[]>([]);

  const classCounts = useMemo(() => {
    const map = new Map<string, number>();
    for (const s of dataset) {
      map.set(s.label, (map.get(s.label) ?? 0) + 1);
    }
    return Array.from(map.entries()).sort((a, b) => a[0].localeCompare(b[0]));
  }, [dataset]);

  useEffect(() => {
    return () => {
      stopCamera();
    };
  }, []);

  const stopCamera = () => {
    if (rafRef.current) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    if (burstRef.current) {
      window.clearInterval(burstRef.current);
      burstRef.current = null;
      setCapturing(false);
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setCameraActive(false);
    setHandCount(0);
    latestHandsRef.current = [];
  };

  const startCamera = async () => {
    setMessage(null);
    setLoading(true);
    try {
      const landmarker = await getVideoHandLandmarker();
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 960 }, height: { ideal: 540 }, facingMode: 'user' },
        audio: false,
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      setLoading(false);
      setCameraActive(true);

      let lastTime = -1;
      const loop = () => {
        const video = videoRef.current;
        const canvas = canvasRef.current;
        if (!video || !canvas || !streamRef.current) return;

        if (video.readyState >= 2 && video.currentTime !== lastTime) {
          lastTime = video.currentTime;
          if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
            canvas.width = video.videoWidth;
            canvas.height = video.videoHeight;
          }
          const result = landmarker.detectForVideo(video, performance.now());
          const hands = mapResultsToHands(result);
          latestHandsRef.current = hands;
          setHandCount(hands.length);

          const ctx = canvas.getContext('2d');
          if (ctx) {
            drawHandsOverlay(ctx, hands, canvas.width, canvas.height, true, false);
          }
        }
        rafRef.current = requestAnimationFrame(loop);
      };
      rafRef.current = requestAnimationFrame(loop);
    } catch (err) {
      setLoading(false);
      setMessage({
        type: 'err',
        text: err instanceof Error ? err.message : 'Unable to start the camera.',
      });
    }
  };

  const recordSamples = (target: number) => {
    const clean = signName.trim().toUpperCase();
    if (!clean) {
      setMessage({ type: 'err', text: 'Please enter a name for the new sign first.' });
      return;
    }
    if (!cameraActive || capturing) return;
    if (latestHandsRef.current.length === 0) {
      setMessage({ type: 'err', text: 'Hold your hand in front of the camera before recording.' });
      return;
    }

    setMessage(null);

    if (target === 1) {
      const sample: DatasetSample = {
        id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
        label: clean,
        features: extractFeatureVector(latestHandsRef.current),
        handCount: latestHandsRef.current.length,
        createdAt: Date.now(),
        source: 'webcam',
      };
      onAddSamples([sample]);
      setMessage({ type: 'ok', text: `Saved 1 sample for "${clean}".` });
      return;
    }

    setCapturing(true);
    setCapturedCount(0);
    let count = 0;
    const collected: DatasetSample[] = [];

    burstRef.current = window.setInterval(() => {
      const hands = latestHandsRef.current;
      if (hands.length > 0) {
        collected.push({
          id: `${Date.now()}-${count}-${Math.random().toString(36).slice(2, 7)}`,
          label: clean,
          features: extractFeatureVector(hands),
          handCount: hands.length,
          createdAt: Date.now() + count,
          source: 'webcam',
        });
        count += 1;
        setCapturedCount(count);
      }

      if (count >= target) {
        if (burstRef.current) {
          window.clearInterval(burstRef.current);
          burstRef.current = null;
        }
        setCapturing(false);
        onAddSamples(collected);
        setMessage({ type: 'ok', text: `Saved ${target} samples for "${clean}".` });
      }
    }, 240);
  };

  const handleTrainAndSave = () => {
    setMessage(null);
    if (classCounts.length < 2) {
      setMessage({
        type: 'err',
        text: 'Add samples for at least 2 signs so the system can learn to tell them apart.',
      });
      return;
    }
    try {
      const model = trainAndEvaluateDataset(dataset, 'knn', 3, 0.75);
      onModelTrained(model);
      setMessage({
        type: 'ok',
        text: `Added ${model.classes.length} trained sign(s) to Live Detection.`,
      });
    } catch (err) {
      setMessage({
        type: 'err',
        text: err instanceof Error ? err.message : 'Could not train signs yet.',
      });
    }
  };

  const handleRemoveSign = (label: string) => {
    onDeleteClass(label);
    const remaining = dataset.filter((s) => s.label !== label);
    const remainingClasses = new Set(remaining.map((s) => s.label));
    if (remainingClasses.size < 2) {
      onModelTrained(null);
      return;
    }
    try {
      const model = trainAndEvaluateDataset(remaining, 'knn', 3, 0.75);
      onModelTrained(model);
    } catch {
      onModelTrained(null);
    }
  };

  return (
    <div className="mx-auto flex w-full max-w-[1160px] flex-col gap-6">
      <div className="text-center">
        <h1 className="font-display text-3xl font-semibold tracking-tight text-[#241F31] sm:text-4xl">
          Train New Sign
        </h1>
        <p className="mt-1.5 text-sm text-[#6B6380]">
          Enter a sign name, capture a few camera frames, and add it to the system.
        </p>
      </div>

      <div className="grid grid-cols-1 items-start gap-6 lg:grid-cols-12">
        {/* Left: Capture Camera */}
        <div className="space-y-4 lg:col-span-7">
          <div className="overflow-hidden rounded-3xl border border-[#E5DDF4] bg-white shadow-[0_12px_40px_-20px_rgba(109,92,174,0.28)]">
            <div className="relative aspect-video bg-[#EFEBF7]">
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
                  <Camera className="h-8 w-8 text-[#6D5CAE]" />
                  <p className="mt-3 font-display text-lg font-medium text-[#241F31]">
                    Enable camera to record signs
                  </p>
                  <button
                    type="button"
                    onClick={startCamera}
                    disabled={loading}
                    className="mt-4 inline-flex h-11 items-center gap-2 rounded-xl bg-[#6D5CAE] px-5 text-sm font-medium text-white transition-colors hover:bg-[#5B4B9A] disabled:opacity-60"
                  >
                    {loading ? (
                      <>
                        <Loader2 className="h-4 w-4 animate-spin" />
                        <span>Starting...</span>
                      </>
                    ) : (
                      <>
                        <Camera className="h-4 w-4" />
                        <span>Open Camera</span>
                      </>
                    )}
                  </button>
                </div>
              )}

              {cameraActive && capturing && (
                <div className="pointer-events-none absolute inset-x-0 bottom-0 bg-gradient-to-t from-[#241F31]/75 to-transparent px-5 py-3 text-center text-xs font-medium text-white">
                  Recording {capturedCount} of 10...
                </div>
              )}
            </div>

            <div className="flex flex-wrap items-center justify-between gap-3 border-t border-[#EFEAF7] px-5 py-3 text-xs text-[#6B6380]">
              <span className="font-mono tabular-nums">
                {cameraActive ? `${handCount} hand(s) visible` : 'Camera off'}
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
        </div>

        {/* Right: Enter Sign & Add to System */}
        <div className="space-y-4 lg:col-span-5">
          <div className="space-y-4 rounded-3xl border border-[#E5DDF4] bg-white p-6 shadow-[0_12px_40px_-20px_rgba(109,92,174,0.22)]">
            <div>
              <label htmlFor="new-sign-name" className="text-xs font-medium text-[#6B6380]">
                Sign Name
              </label>
              <input
                id="new-sign-name"
                type="text"
                value={signName}
                onChange={(e) => setSignName(e.target.value)}
                placeholder="e.g. Hello, Water, Help"
                maxLength={24}
                className="mt-1.5 h-11 w-full rounded-xl border border-[#DDD4EE] bg-[#FAF8FE] px-3.5 text-sm text-[#241F31] placeholder:text-[#A39AB8] focus:border-[#6D5CAE] focus:outline-none"
              />
            </div>

            <div className="grid grid-cols-2 gap-2.5">
              <button
                type="button"
                onClick={() => recordSamples(1)}
                disabled={!cameraActive || capturing}
                className="h-10 rounded-xl border border-[#DDD4EE] bg-white text-xs font-medium text-[#241F31] transition-colors hover:bg-[#F5F1FC] disabled:opacity-45"
              >
                Capture 1 Frame
              </button>
              <button
                type="button"
                onClick={() => recordSamples(10)}
                disabled={!cameraActive || capturing}
                className="inline-flex h-10 items-center justify-center gap-1.5 rounded-xl bg-[#5BB8A5] text-xs font-medium text-white transition-colors hover:bg-[#4AA693] disabled:opacity-45"
              >
                {capturing ? (
                  <>
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    <span>{capturedCount}/10</span>
                  </>
                ) : (
                  <span>Record 10 Frames</span>
                )}
              </button>
            </div>

            <button
              type="button"
              onClick={handleTrainAndSave}
              disabled={classCounts.length < 2}
              className="h-11 w-full rounded-xl bg-[#6D5CAE] text-sm font-medium text-white transition-colors hover:bg-[#5B4B9A] disabled:cursor-not-allowed disabled:opacity-45"
            >
              Train & Add to System
            </button>

            {message && (
              <div
                className={`flex items-start gap-2 rounded-2xl p-3.5 text-xs ${
                  message.type === 'ok'
                    ? 'bg-[#EEF8F4] text-[#2F6F61]'
                    : 'bg-[#FCEEF2] text-[#9C3B57]'
                }`}
              >
                {message.type === 'ok' ? (
                  <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0" />
                ) : (
                  <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
                )}
                <div className="space-y-1">
                  <p>{message.text}</p>
                  {message.type === 'ok' && message.text.includes('Live Detection') && (
                    <button
                      type="button"
                      onClick={onGoToLive}
                      className="font-semibold underline"
                    >
                      Try it in Live Detection
                    </button>
                  )}
                </div>
              </div>
            )}
          </div>

          {/* Saved Signs List */}
          <div className="rounded-3xl border border-[#E5DDF4] bg-white p-6">
            <div className="flex items-center justify-between">
              <h2 className="font-display text-base font-semibold text-[#241F31]">
                Saved Signs
              </h2>
              <span className="font-mono text-xs text-[#807699] tabular-nums">
                {classCounts.length} total
              </span>
            </div>

            {classCounts.length === 0 ? (
              <p className="mt-3 text-xs text-[#807699]">
                No custom signs saved yet. Record samples for at least two signs to add them to Live Detection.
              </p>
            ) : (
              <ul className="mt-3 divide-y divide-[#F1ECFA]">
                {classCounts.map(([label, count]) => (
                  <li key={label} className="flex items-center justify-between py-2.5 text-sm">
                    <span className="font-medium text-[#241F31]">{label}</span>
                    <div className="flex items-center gap-3">
                      <span className="font-mono text-xs text-[#807699] tabular-nums">
                        {count} samples
                      </span>
                      <button
                        type="button"
                        onClick={() => handleRemoveSign(label)}
                        aria-label={`Remove ${label}`}
                        className="rounded-lg p-1 text-[#A39AB8] transition-colors hover:bg-[#FCEEF2] hover:text-[#B8516D]"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </li>
                ))}
              </ul>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
