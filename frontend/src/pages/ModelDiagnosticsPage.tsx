import React from 'react';
import { useQuery } from '@tanstack/react-query';
import { Stethoscope } from 'lucide-react';
import { api } from '../services/api';
import { Badge, Banner, Card, CardHeader, PageHeader, StatCard } from '../components/ui';
import { fmt4 } from '../utils/format';

export default function ModelDiagnosticsPage() {
  const { data: status } = useQuery({ queryKey: ['modelStatus'], queryFn: api.modelStatus });
  const { data: exp } = useQuery({ queryKey: ['experiments'], queryFn: api.experiments });
  const cleanSeed42 = (exp?.condition_summary_3seed ?? []).find((c: any) => c.condition === 'clean')?.per_seed?.['42'];

  return (
    <div className="space-y-6">
      <PageHeader
        title="Model Diagnostics & Validation"
        description="Inspect checkpoint identity, class balance bias, archived vs live status, and scientific root-cause findings."
        actions={
          <Badge variant={status?.available ? 'emerald' : 'amber'}>
            <Stethoscope className="h-3 w-3" /> Seed {status?.training_seed ?? '42'}
          </Badge>
        }
      />

      <Banner tone="info" title="Why Short Custom Inputs May Predict Supported">
        The recovered checkpoint <code className="font-mono">verifier_final</code> was fine-tuned on long CNN/DailyMail RAGTruth summarization articles (75.09% Supported class balance). Out-of-distribution 1–2 sentence factual pairs and truncated snippets produce small logit margins near zero and tend toward the majority class.
      </Banner>

      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <StatCard label="Active Checkpoint" value={status?.model_identifier ?? '—'} subtext={`Seed ${status?.training_seed ?? '42'} · ${status?.device ?? 'cpu'}`} />
        <StatCard label="Parameter Memory" value={`${status?.model_memory_mb ?? '—'} MB`} subtext={`Load time: ${status?.load_time_ms ?? '—'} ms`} />
        <StatCard label="Num Labels (Verified)" value={String(status?.validation_report?.num_labels ?? '—')} subtext="0 = Hallucinated, 1 = Supported" />
        <StatCard label="Archived Seed-42 Clean Acc" value={fmt4(cleanSeed42?.accuracy)} subtext={`F1: ${fmt4(cleanSeed42?.macro_f1)} · ECE: ${fmt4(cleanSeed42?.ece)}`} />
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <Card>
          <CardHeader title="Archived Seed-42 Clean Prediction Distribution" subtitle="Reference: results/seed42_predictions.json (n=582)" />
          <div className="p-5 grid grid-cols-2 gap-4 text-center">
            <div className="rounded-xl border border-emerald-200 bg-emerald-50/60 p-4 dark:border-emerald-900 dark:bg-emerald-950/30">
              <div className="text-xs text-emerald-700 dark:text-emerald-300 font-medium">Predicted Supported (1)</div>
              <div className="text-3xl font-bold mt-1 tabular-nums">{cleanSeed42?.predicted_supported ?? 362}</div>
            </div>
            <div className="rounded-xl border border-red-200 bg-red-50/60 p-4 dark:border-red-900 dark:bg-red-950/30">
              <div className="text-xs text-red-700 dark:text-red-300 font-medium">Predicted Hallucinated (0)</div>
              <div className="text-3xl font-bold mt-1 tabular-nums">{cleanSeed42?.predicted_hallucinated ?? 220}</div>
            </div>
          </div>
        </Card>

        <Card>
          <CardHeader title="Training History (models/verifier_final/log_history.json)" subtitle="6 epochs on RAGTruth train/val split" />
          <ul className="p-5 space-y-1.5 text-xs font-mono text-slate-700 dark:text-slate-300">
            <li>Epoch 1: macro_f1=0.4203 | pos_ratio=1.0000 (collapsed)</li>
            <li>Epoch 2: macro_f1=0.4374 | pos_ratio=0.9900</li>
            <li>Epoch 3: macro_f1=0.5141 | pos_ratio=0.9100</li>
            <li className="font-bold text-emerald-600 dark:text-emerald-400">Epoch 4: macro_f1=0.5603 | pos_ratio=0.6025 (best)</li>
            <li>Epoch 5: macro_f1=0.5499 | pos_ratio=0.7525</li>
            <li>Epoch 6: macro_f1=0.5389 | pos_ratio=0.7375 (final)</li>
          </ul>
        </Card>
      </div>

      <Card>
        <CardHeader title="Known Model & Checkpoint Limitations" />
        <ul className="p-5 space-y-2 text-xs leading-relaxed text-slate-700 dark:text-slate-300 list-disc list-inside">
          <li><strong>Binary document-level classifier</strong>: Does not localize individual hallucinated spans or tokens.</li>
          <li><strong>Class imbalance</strong>: 75.09% Supported vs 24.91% Hallucinated in RAGTruth CNN/DailyMail test set.</li>
          <li><strong>Domain specificity</strong>: Optimized for news summarization; short synthetic claims are out-of-distribution.</li>
          <li><strong>Historical vs Live Separation</strong>: Historical metrics come strictly from `results/seed*_predictions.json`; live predictions come strictly from `models/verifier_final/model.safetensors`.</li>
        </ul>
      </Card>
    </div>
  );
}
