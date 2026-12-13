import React, { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { RotateCcw, Sliders } from 'lucide-react';
import { api } from '../services/api';
import { Badge, Banner, Card, CardHeader, PageHeader, StatCard } from '../components/ui';
import { CONDITION_OPTIONS, fmt4, fmtPct } from '../utils/format';

export default function CalibrationLabPage() {
  const [temperature, setTemperature] = useState(1.6773);
  const [condition, setCondition] = useState('clean');
  const [seed, setSeed] = useState('42');
  const [logit0, setLogit0] = useState(-0.4);
  const [logit1, setLogit1] = useState(1.6);

  const { data: calSummary } = useQuery({ queryKey: ['calibration'], queryFn: api.calibration });
  const { data: liveCal } = useQuery({
    queryKey: ['calibrate', temperature, condition, seed, logit0, logit1],
    queryFn: () =>
      api.calibrate({
        logits: [logit0, logit1],
        temperature,
        condition,
        seed,
      }),
  });

  const fittedT = calSummary?.fitted_temperature ?? 1.6772661099928385;
  const isExploratory = Math.abs(temperature - fittedT) > 0.005 && Math.abs(temperature - 1.0) > 0.005;

  const evalRaw = liveCal?.condition_evaluation?.raw_metrics;
  const evalScaled = liveCal?.condition_evaluation?.scaled_metrics;

  const tempChartData = (calSummary?.conditions ?? []).map((c: any) => ({
    name: c.condition.replace('irrelevance_', 'Irr ').replace('deletion_', 'Del ').replace('contradiction_', 'Con '),
    before: c.temp_scaling_ece_before_seed42,
    after: c.temp_scaling_ece_after_seed42,
  }));

  return (
    <div className="space-y-6">
      <PageHeader
        title="Calibration Lab & Temperature Scaling"
        description="Explore how post-hoc temperature scaling softmax(logits / T) softens overconfident probabilities without changing predicted classes."
        actions={
          <Badge variant={isExploratory ? 'amber' : 'emerald'}>
            <Sliders className="h-3 w-3" />
            {isExploratory ? 'Exploratory T' : Math.abs(temperature - 1) < 0.005 ? 'Raw (T=1.0)' : `Fitted T=${fittedT.toFixed(4)}`}
          </Badge>
        }
      />

      <Banner tone="info" title="Critical Calibration Principle">
        Positive temperature scaling (<code className="font-mono">T &gt; 0</code>) strictly preserves the argmax class and binary confidence ranking. Therefore, lowering ECE with temperature scaling does <strong>not</strong> improve classification accuracy or Macro-F1. The original temperature{' '}
        <code className="font-mono">T = {fmt4(fittedT)}</code> was fitted on the seed-42 validation set — never on test labels.
      </Banner>

      {/* Controls */}
      <Card className="p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex-1 min-w-[240px]">
            <div className="flex items-center justify-between text-xs font-medium mb-2">
              <span>Temperature Slider (T):</span>
              <span className="font-mono text-sm font-bold text-indigo-600 dark:text-indigo-400">{temperature.toFixed(4)}</span>
            </div>
            <input
              type="range"
              min={0.05}
              max={5.0}
              step={0.01}
              value={temperature}
              onChange={(e) => setTemperature(Number(e.target.value))}
              className="w-full accent-indigo-600"
            />
            <div className="flex justify-between text-[10px] text-slate-400 mt-1">
              <span>0.05 (Sharpen)</span>
              <span>1.0 (Raw)</span>
              <span>1.6773 (Fitted s42)</span>
              <span>5.0 (Smooth)</span>
            </div>
          </div>

          <div className="flex flex-wrap gap-2">
            <button
              onClick={() => setTemperature(Number(fittedT.toFixed(4)))}
              className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3 py-2 text-xs font-semibold text-white hover:bg-indigo-700"
            >
              Reset to T = {fittedT.toFixed(4)}
            </button>
            <button
              onClick={() => setTemperature(1.0)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 px-3 py-2 text-xs font-medium hover:bg-slate-50 dark:border-slate-700 dark:hover:bg-slate-800"
            >
              <RotateCcw className="h-3.5 w-3.5" /> Reset to T = 1.0
            </button>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-4 gap-4 pt-3 border-t border-slate-100 dark:border-slate-800">
          <div>
            <label className="block text-xs text-slate-500 mb-1">Condition</label>
            <select
              value={condition}
              onChange={(e) => setCondition(e.target.value)}
              className="w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs dark:border-slate-700 dark:bg-slate-800"
            >
              {CONDITION_OPTIONS.map((o) => (
                <option key={o.value} value={o.value}>
                  {o.label}
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="block text-xs text-slate-500 mb-1">Seed Scope</label>
            <select
              value={seed}
              onChange={(e) => setSeed(e.target.value)}
              className="w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs dark:border-slate-700 dark:bg-slate-800"
            >
              <option value="42">Seed 42 (n=582)</option>
              <option value="123">Seed 123 (n=582)</option>
              <option value="7">Seed 7 (n=582)</option>
              <option value="all">3-Seed Pooled (n=1,746)</option>
            </select>
          </div>
          <div>
            <label className="block text-xs text-slate-500 mb-1">Demo Logit [Hallucinated]</label>
            <input
              type="number"
              step="0.1"
              value={logit0}
              onChange={(e) => setLogit0(Number(e.target.value))}
              className="w-full rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs font-mono dark:border-slate-700 dark:bg-slate-800"
            />
          </div>
          <div>
            <label className="block text-xs text-slate-500 mb-1">Demo Logit [Supported]</label>
            <input
              type="number"
              step="0.1"
              value={logit1}
              onChange={(e) => setLogit1(Number(e.target.value))}
              className="w-full rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs font-mono dark:border-slate-700 dark:bg-slate-800"
            />
          </div>
        </div>
      </Card>

      {/* Live metrics comparison */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <StatCard
          label="ECE (Raw T=1.0)"
          value={fmt4(evalRaw?.ece)}
          subtext={`Brier: ${fmt4(evalRaw?.brier_score)} · NLL: ${fmt4(evalRaw?.nll)}`}
        />
        <StatCard
          label={`ECE (T=${temperature.toFixed(2)})`}
          value={fmt4(evalScaled?.ece)}
          subtext={`Brier: ${fmt4(evalScaled?.brier_score)} · NLL: ${fmt4(evalScaled?.nll)}`}
          badge={isExploratory ? <Badge variant="amber">Exploratory</Badge> : <Badge variant="emerald">Active</Badge>}
        />
        <StatCard
          label="Mean Confidence (Scaled)"
          value={fmt4(evalScaled?.mean_confidence)}
          subtext={`Raw: ${fmt4(evalRaw?.mean_confidence)}`}
        />
        <StatCard
          label="Accuracy (Preserved)"
          value={fmt4(evalScaled?.accuracy)}
          subtext={`Calibration Gap: ${fmt4(evalScaled?.calibration_gap)}`}
        />
      </div>

      {/* Single logit transformation box */}
      {liveCal?.raw_probabilities && (
        <Card>
          <CardHeader title="Interactive Formula Demonstration: softmax(logits / T)" subtitle={`logits = [${logit0}, ${logit1}] → Predicted Class: ${liveCal.raw_probabilities.predicted_label} (unchanged)`} />
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4 p-5 text-xs">
            <div className="rounded-xl border border-slate-200 p-4 dark:border-slate-800 space-y-1.5">
              <div className="font-semibold">Raw Probabilities (T = 1.0000)</div>
              <div>Supported: <span className="font-mono font-semibold text-emerald-600">{fmtPct(liveCal.raw_probabilities.supported)}</span></div>
              <div>Hallucinated: <span className="font-mono font-semibold text-red-600">{fmtPct(liveCal.raw_probabilities.hallucinated)}</span></div>
              <div>Confidence: <span className="font-mono">{fmt4(liveCal.raw_probabilities.confidence)}</span></div>
            </div>
            <div className="rounded-xl border border-indigo-200 bg-indigo-50/40 p-4 dark:border-indigo-900 dark:bg-indigo-950/30 space-y-1.5">
              <div className="font-semibold">Scaled Probabilities (T = {temperature.toFixed(4)})</div>
              <div>Supported: <span className="font-mono font-semibold text-emerald-600">{fmtPct(liveCal.calibrated_probabilities.supported)}</span></div>
              <div>Hallucinated: <span className="font-mono font-semibold text-red-600">{fmtPct(liveCal.calibrated_probabilities.hallucinated)}</span></div>
              <div>Confidence: <span className="font-mono">{fmt4(liveCal.calibrated_probabilities.confidence)}</span></div>
            </div>
          </div>
        </Card>
      )}

      {/* Archived 10-condition temperature scaling chart */}
      <Card>
        <CardHeader
          title="Archived Seed-42 Temperature Scaling Impact Across All 10 Conditions"
          subtitle="Source: results/temperature_scaling_comparison.json (ECE before vs. after T = 1.6773)"
        />
        <div className="h-80 p-4">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={tempChartData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" className="dark:opacity-20" />
              <XAxis dataKey="name" tick={{ fontSize: 11 }} />
              <YAxis domain={[0, 0.28]} tick={{ fontSize: 11 }} />
              <Tooltip formatter={(v: number) => fmt4(v)} />
              <Legend wrapperStyle={{ fontSize: 12 }} />
              <Bar dataKey="before" name="ECE Before (T=1.0)" fill="#94a3b8" radius={[4, 4, 0, 0]} />
              <Bar dataKey="after" name="ECE After (T=1.6773)" fill="#10b981" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </Card>
    </div>
  );
}
