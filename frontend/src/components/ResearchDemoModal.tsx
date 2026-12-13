import React, { useState } from 'react';
import { ChevronLeft, ChevronRight, Presentation, X } from 'lucide-react';
import { useNavigate } from 'react-router-dom';
import { Badge } from './ui';

const DEMO_STEPS = [
  {
    title: 'Step 1: Research Problem',
    route: '/',
    scope: 'Historical Research Results',
    body: 'RAG verifiers report strong accuracy on clean benchmarks, but rarely measure whether their confidence stays reliable when retrieved evidence is incomplete, contradictory, or irrelevant.',
  },
  {
    title: 'Step 2: Original Evidence',
    route: '/verify',
    scope: 'Example Input',
    body: 'Start with a clean CNN/DailyMail-style source article from RAGTruth. This premise is tokenized first in [CLS] Evidence [SEP] Summary [SEP] format (max 512 tokens).',
  },
  {
    title: 'Step 3: Generated Summary',
    route: '/verify',
    scope: 'Example Input',
    body: 'Pair the article with an LLM-generated summary. Ground-truth label is 1 (Supported) when zero hallucination spans exist, and 0 (Hallucinated) otherwise.',
  },
  {
    title: 'Step 4: Real Verification',
    route: '/verify',
    scope: 'Live Checkpoint Status',
    body: 'When verifier_final (seed 42) is imported, real PyTorch inference computes logits, probabilities, latency, and token count. When missing, VeriRAG honestly reports Historical Mode.',
  },
  {
    title: 'Step 5: Evidence Modification',
    route: '/playground',
    scope: 'Exact Repo Engine',
    body: 'Apply Deletion, Contradiction, or Irrelevance perturbations from src/perturbations.py while holding the summary fixed to stress-test premise reliance.',
  },
  {
    title: 'Step 6: Prediction Comparison',
    route: '/playground',
    scope: '10 Conditions',
    body: 'Compare original vs modified evidence side-by-side and run all 10 conditions to measure sentence modification ratios, token shifts, and (when loaded) prediction flips.',
  },
  {
    title: 'Step 7: Confidence Calibration',
    route: '/calibration',
    scope: 'Seed-42 Fitted T=1.6773',
    body: 'Explore softmax(logits / T). Positive temperature scaling lowers ECE across conditions while strictly preserving predicted classes and binary confidence rankings.',
  },
  {
    title: 'Step 8: Reliability Diagram',
    route: '/reliability',
    scope: 'Archived PNGs + Interactive',
    body: 'Inspect observed accuracy vs confidence across 5/10/15 bins (empty bins explicitly flagged) alongside the three unmodified original research PNG figures.',
  },
  {
    title: 'Step 9: Baseline Comparison',
    route: '/comparison',
    scope: 'Class Imbalance Evidence',
    body: 'Because 75.09% of test items are Supported, Majority Baseline achieves 0.7509 accuracy with 0.4289 Macro-F1 (detects zero hallucinations). Macro-F1 is essential.',
  },
  {
    title: 'Step 10: Research Conclusion',
    route: '/selective',
    scope: 'Core Finding',
    body: 'Irrelevance perturbation causes accuracy to collapse (0.6638 → 0.4227) while confidence stays high (~0.6927), inflating ECE 5× (0.0506 → 0.2700) and breaking selective abstention.',
  },
];

export default function ResearchDemoModal({
  open,
  onClose,
}: {
  open: boolean;
  onClose: () => void;
}) {
  const [stepIdx, setStepIdx] = useState(0);
  const navigate = useNavigate();

  if (!open) return null;

  const step = DEMO_STEPS[stepIdx];

  const goTo = (next: number) => {
    const clamped = Math.max(0, Math.min(DEMO_STEPS.length - 1, next));
    setStepIdx(clamped);
    navigate(DEMO_STEPS[clamped].route);
  };

  return (
    <div className="fixed inset-0 z-50 flex items-end sm:items-center justify-center bg-slate-950/50 p-4">
      <div className="w-full max-w-xl rounded-2xl border border-slate-200 bg-white shadow-2xl dark:border-slate-700 dark:bg-slate-900 overflow-hidden">
        <div className="flex items-center justify-between border-b border-slate-100 px-5 py-3.5 dark:border-slate-800">
          <div className="flex items-center gap-2 text-sm font-semibold text-slate-900 dark:text-white">
            <Presentation className="h-4 w-4 text-indigo-600" />
            Faculty Research Demo ({stepIdx + 1}/{DEMO_STEPS.length})
          </div>
          <button onClick={onClose} className="rounded-md p-1 text-slate-400 hover:bg-slate-100 dark:hover:bg-slate-800" aria-label="Close demo">
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="p-5 space-y-3">
          <div className="flex items-center justify-between gap-2">
            <h3 className="text-base font-bold text-slate-900 dark:text-white">{step.title}</h3>
            <Badge variant="indigo">{step.scope}</Badge>
          </div>
          <p className="text-sm leading-relaxed text-slate-600 dark:text-slate-300">{step.body}</p>
          <div className="text-[11px] text-slate-400">
            Navigating to <span className="font-mono">{step.route}</span> · Historical examples are always labeled separately from live model inference.
          </div>
        </div>

        <div className="flex items-center justify-between border-t border-slate-100 bg-slate-50 px-5 py-3 dark:border-slate-800 dark:bg-slate-800/40">
          <button
            onClick={() => goTo(stepIdx - 1)}
            disabled={stepIdx === 0}
            className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium disabled:opacity-40 dark:border-slate-700 dark:bg-slate-800"
          >
            <ChevronLeft className="h-3.5 w-3.5" /> Previous
          </button>
          <div className="flex gap-1">
            {DEMO_STEPS.map((_, i) => (
              <button
                key={i}
                onClick={() => goTo(i)}
                className={`h-1.5 rounded-full transition-all ${i === stepIdx ? 'w-5 bg-indigo-600' : 'w-1.5 bg-slate-300 dark:bg-slate-600'}`}
                aria-label={`Go to step ${i + 1}`}
              />
            ))}
          </div>
          {stepIdx < DEMO_STEPS.length - 1 ? (
            <button
              onClick={() => goTo(stepIdx + 1)}
              className="inline-flex items-center gap-1 rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700"
            >
              Next <ChevronRight className="h-3.5 w-3.5" />
            </button>
          ) : (
            <button
              onClick={onClose}
              className="inline-flex items-center gap-1 rounded-lg bg-emerald-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-emerald-700"
            >
              Finish Demo
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
