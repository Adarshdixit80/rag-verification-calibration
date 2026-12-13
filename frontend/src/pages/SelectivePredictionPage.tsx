import React, { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { api } from '../services/api';
import { Badge, Banner, Card, CardHeader, PageHeader, StatCard } from '../components/ui';
import { CONDITION_OPTIONS, fmt4, fmtPct } from '../utils/format';

export default function SelectivePredictionPage() {
  const [condition, setCondition] = useState('irrelevance_medium');
  const [seed, setSeed] = useState('all');
  const [mode, setMode] = useState<'threshold' | 'coverage'>('threshold');
  const [threshold, setThreshold] = useState(0.7);
  const [targetCoverage, setTargetCoverage] = useState(0.5);

  const { data } = useQuery({
    queryKey: ['selective', condition, seed, mode, threshold, targetCoverage],
    queryFn: () =>
      api.selectivePrediction({
        condition,
        seed,
        mode,
        threshold,
        target_coverage: mode === 'coverage' ? targetCoverage : undefined,
      }),
  });

  const stats = data?.stats;
  const curve = data?.curve ?? [];
  const cleanCurve = data?.clean_comparison_curve ?? [];

  const mergedCurve = curve.map((row: any, i: number) => ({
    threshold: row.threshold,
    coverage: row.coverage,
    selected_acc: row.selective_accuracy,
    selected_risk: row.selective_risk,
    clean_acc: cleanCurve[i]?.selective_accuracy ?? null,
    retained: row.retained,
  }));

  const presets = [
    { label: 'Top 10%', cov: 0.1 },
    { label: 'Top 25%', cov: 0.25 },
    { label: 'Top 50%', cov: 0.5 },
    { label: 'Top 75%', cov: 0.75 },
    { label: 'All (100%)', cov: 1.0 },
  ];

  return (
    <div className="space-y-6">
      <PageHeader
        title="Selective Prediction & Abstention Simulator"
        description="Evaluate confidence-based deferral across real saved model predictions. Retaining high-confidence predictions fails under evidence irrelevance."
      />

      <Banner tone="info" title="Key Safety Finding">
        {data?.note}
      </Banner>

      {/* Controls */}
      <Card className="p-5 space-y-4">
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          <div>
            <label className="block text-xs font-medium text-slate-500 mb-1">Condition</label>
            <select
              value={condition}
              onChange={(e) => setCondition(e.target.value)}
              className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs dark:border-slate-700 dark:bg-slate-800"
            >
              {CONDITION_OPTIONS.map((o) => (
                <option key={o.value} value={o.value}>
                  {o.label}
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="block text-xs font-medium text-slate-500 mb-1">Seed Scope</label>
            <select
              value={seed}
              onChange={(e) => setSeed(e.target.value)}
              className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs dark:border-slate-700 dark:bg-slate-800"
            >
              <option value="all">3-Seed Pooled (n=1,746)</option>
              <option value="42">Seed 42 (n=582)</option>
              <option value="123">Seed 123 (n=582)</option>
              <option value="7">Seed 7 (n=582)</option>
            </select>
          </div>
          <div>
            <label className="block text-xs font-medium text-slate-500 mb-1">Selection Mode</label>
            <div className="flex gap-2">
              <button
                onClick={() => setMode('threshold')}
                className={`flex-1 rounded-lg border py-2 text-xs font-medium ${mode === 'threshold' ? 'bg-indigo-600 text-white border-indigo-600' : 'border-slate-200 dark:border-slate-700'}`}
              >
                Fixed Threshold
              </button>
              <button
                onClick={() => setMode('coverage')}
                className={`flex-1 rounded-lg border py-2 text-xs font-medium ${mode === 'coverage' ? 'bg-indigo-600 text-white border-indigo-600' : 'border-slate-200 dark:border-slate-700'}`}
              >
                Fixed Coverage
              </button>
            </div>
          </div>
        </div>

        {mode === 'threshold' ? (
          <div>
            <div className="flex justify-between text-xs font-medium mb-1">
              <span>Confidence Threshold τ</span>
              <span className="font-mono text-indigo-600 dark:text-indigo-400">{threshold.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={0.5}
              max={1.0}
              step={0.01}
              value={threshold}
              onChange={(e) => setThreshold(Number(e.target.value))}
              className="w-full accent-indigo-600"
            />
          </div>
        ) : (
          <div className="flex flex-wrap gap-2">
            {presets.map((p) => (
              <button
                key={p.label}
                onClick={() => setTargetCoverage(p.cov)}
                className={`rounded-lg border px-3 py-1.5 text-xs font-medium ${
                  targetCoverage === p.cov
                    ? 'bg-indigo-600 text-white border-indigo-600'
                    : 'border-slate-200 hover:bg-slate-50 dark:border-slate-700 dark:hover:bg-slate-800'
                }`}
              >
                {p.label}
              </button>
            ))}
          </div>
        )}
      </Card>

      {/* Stats */}
      <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-3.5">
        <StatCard label="Total Predictions" value={String(stats?.total ?? 0)} />
        <StatCard label="Retained" value={String(stats?.retained ?? 0)} badge={<Badge variant="emerald">Auto</Badge>} />
        <StatCard label="Deferred" value={String(stats?.deferred ?? 0)} badge={<Badge variant="amber">Review</Badge>} />
        <StatCard label="Coverage" value={fmtPct(stats?.coverage)} />
        <StatCard
          label="Selective Accuracy"
          value={stats?.selective_accuracy === null ? 'Undefined' : fmt4(stats?.selective_accuracy)}
          subtext={stats?.selective_accuracy === null ? '0 retained samples' : `Eff. τ = ${fmt4(stats?.effective_threshold)}`}
        />
        <StatCard
          label="Selective Risk"
          value={stats?.selective_risk === null ? 'Undefined' : fmt4(stats?.selective_risk)}
          subtext={`Workload: ${fmtPct(stats?.review_workload)}`}
        />
      </div>

      {/* Charts */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Card>
          <CardHeader title="Selective Accuracy vs. Threshold (Clean vs. Selected)" subtitle="Shows monotonic gain on Clean vs. non-monotonic drop under Irrelevance" />
          <div className="h-72 p-4">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={mergedCurve}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" className="dark:opacity-20" />
                <XAxis dataKey="threshold" tick={{ fontSize: 11 }} />
                <YAxis domain={[0.25, 1.0]} tick={{ fontSize: 11 }} />
                <Tooltip formatter={(v: any) => (v === null ? 'Undefined' : fmt4(v))} />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Line type="monotone" dataKey="clean_acc" name="Clean Evidence" stroke="#10b981" strokeWidth={2.5} dot={false} connectNulls={false} />
                <Line type="monotone" dataKey="selected_acc" name={data?.condition_label ?? condition} stroke="#ef4444" strokeWidth={2.5} dot={false} connectNulls={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card>
          <CardHeader title="Retained Predictions & Selective Risk vs. Threshold" subtitle="Operational human review workload trade-off" />
          <div className="h-72 p-4">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={mergedCurve}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" className="dark:opacity-20" />
                <XAxis dataKey="threshold" tick={{ fontSize: 11 }} />
                <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} />
                <Tooltip formatter={(v: any) => (v === null ? 'Undefined' : fmt4(v))} />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Line type="monotone" dataKey="coverage" name="Coverage" stroke="#4f46e5" strokeWidth={2.5} dot={false} />
                <Line type="monotone" dataKey="selected_risk" name="Selective Risk" stroke="#f59e0b" strokeWidth={2.5} dot={false} connectNulls={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </Card>
      </div>
    </div>
  );
}
