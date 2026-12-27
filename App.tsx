import { useEffect, useState } from 'react';
import { Camera, CameraOff } from 'lucide-react';
import type { AppTab, DatasetSample, TrainedModelState } from './types/sign';
import {
  DATASET_STORAGE_KEY,
  MODEL_STORAGE_KEY,
  loadFromStorage,
  saveToStorage,
} from './lib/mlClassifier';
import { LiveDetectionPage } from './components/LiveDetectionPage';
import { TrainSignPage } from './components/TrainSignPage';
import { AboutPage } from './components/AboutPage';

const MENU_ITEMS: ReadonlyArray<{ id: AppTab; label: string }> = [
  { id: 'detect', label: 'Live Detection' },
  { id: 'train', label: 'Train New Sign' },
  { id: 'about', label: 'About' },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<AppTab>('detect');
  const [cameraActive, setCameraActive] = useState(false);
  const [cameraSignal, setCameraSignal] = useState(0);

  const [dataset, setDataset] = useState<DatasetSample[]>(() =>
    loadFromStorage<DatasetSample[]>(DATASET_STORAGE_KEY, [])
  );
  const [trainedModel, setTrainedModel] = useState<TrainedModelState | null>(() =>
    loadFromStorage<TrainedModelState | null>(MODEL_STORAGE_KEY, null)
  );

  useEffect(() => {
    saveToStorage(DATASET_STORAGE_KEY, dataset);
  }, [dataset]);

  useEffect(() => {
    saveToStorage(MODEL_STORAGE_KEY, trainedModel);
  }, [trainedModel]);

  const handleHeaderCameraClick = () => {
    if (activeTab !== 'detect') {
      setActiveTab('detect');
      setTimeout(() => setCameraSignal((s) => s + 1), 60);
    } else {
      setCameraSignal((s) => s + 1);
    }
  };

  return (
    <div className="pastel-canvas flex min-h-screen flex-col text-[#241F31]">
      {/* Strict 3-Zone Top Bar */}
      <header className="sticky top-0 z-40 border-b border-[#E5DDF4]/80 bg-white/75 backdrop-blur-md">
        <div className="mx-auto flex h-16 max-w-[1280px] items-center justify-between gap-8 px-4 sm:px-6 lg:px-8">
          {/* Zone 1: Wordmark */}
          <button
            type="button"
            onClick={() => setActiveTab('detect')}
            className="font-display text-xl font-semibold tracking-tight text-[#241F31] whitespace-nowrap shrink-0"
          >
            SignSense
          </button>

          {/* Zone 2: 3 Page Links */}
          <nav aria-label="Main menu" className="hidden items-center gap-8 md:flex">
            {MENU_ITEMS.map((item) => {
              const active = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setActiveTab(item.id)}
                  className={`relative py-2 text-sm font-medium transition-colors whitespace-nowrap shrink-0 ${
                    active ? 'text-[#6D5CAE]' : 'text-[#6B6380] hover:text-[#241F31]'
                  }`}
                >
                  {item.label}
                  {active && (
                    <span className="absolute inset-x-0 bottom-[-14px] h-[2px] rounded-full bg-[#6D5CAE]" />
                  )}
                </button>
              );
            })}
          </nav>

          {/* Zone 3: 1 Primary Action */}
          <button
            type="button"
            onClick={handleHeaderCameraClick}
            className={`inline-flex h-10 items-center gap-2 rounded-xl px-4 text-sm font-medium transition-colors whitespace-nowrap shrink-0 ${
              cameraActive
                ? 'bg-[#FCEEF2] text-[#9C3B57] hover:bg-[#F7DFE7]'
                : 'bg-[#6D5CAE] text-white hover:bg-[#5B4B9A]'
            }`}
          >
            {cameraActive ? (
              <>
                <CameraOff className="h-4 w-4" />
                <span>Stop Camera</span>
              </>
            ) : (
              <>
                <Camera className="h-4 w-4" />
                <span>Start Camera</span>
              </>
            )}
          </button>
        </div>

        {/* Mobile menu strip */}
        <nav
          aria-label="Mobile menu"
          className="flex items-center justify-center gap-2 border-t border-[#EFEAF7] px-4 py-2 md:hidden"
        >
          {MENU_ITEMS.map((item) => {
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setActiveTab(item.id)}
                className={`rounded-lg px-3 py-1.5 text-xs font-medium whitespace-nowrap shrink-0 ${
                  active ? 'bg-[#F1ECFA] text-[#6D5CAE]' : 'text-[#6B6380]'
                }`}
              >
                {item.label}
              </button>
            );
          })}
        </nav>
      </header>

      {/* Renders strictly one dedicated page at a time — no scrolling between sections */}
      <main className="flex flex-1 items-start justify-center px-4 py-10 sm:px-6 lg:px-8">
        {activeTab === 'detect' && (
          <LiveDetectionPage
            cameraActive={cameraActive}
            onCameraActiveChange={setCameraActive}
            startSignal={cameraSignal}
            trainedModel={trainedModel}
          />
        )}

        {activeTab === 'train' && (
          <TrainSignPage
            dataset={dataset}
            onAddSamples={(samples) => setDataset((prev) => [...prev, ...samples])}
            onDeleteClass={(label) => setDataset((prev) => prev.filter((s) => s.label !== label))}
            onModelTrained={(model) => setTrainedModel(model)}
            onGoToLive={() => setActiveTab('detect')}
          />
        )}

        {activeTab === 'about' && <AboutPage />}
      </main>
    </div>
  );
}
