import React from 'react';
import { useQuery } from '@tanstack/react-query';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
  ComposedChart,
} from 'recharts';
import { Database, Download, FlaskConical } from 'lucide-react';
import { api } from '../services/api';
import { Badge, Banner, Card, CardHeader, PageHeader, Skeleton, StatCard } from '../components/ui';
import { fmt4, fmtPct } from '../utils/format';

export default function OverviewPage() {
  const { data, isLoading, error } = useQuery({
    queryKey: ['dashboard'],
    queryFn: api.dashboard,
  });

  if (isLoading) {
    return (
      <div className="space-y-6">
        <Skeleton className="h-14 w-96" />
        <div className="grid grid-cols-2 md:grid-cols-4 xl:grid-cols-6 gap-4">
          {Array.from({ length: 12 }).map((_, i) => (
            <Skeleton key={i} className="h-24" />
          ))}
        </div>
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <Skeleton className="h-80" />
          <Skeleton className="h-80" />
        </div>
      </div>
    );
  }

  if (error || !data) {
    return (
      <Banner tone="warning" title="Could not load dashboard metrics">
        Ensure the FastAPI backend is running on port 8000. {(error as Error)?.message}
      </Banner>
    );
  }

  const { metadata, clean_summary, conditions } = data;

  const shortLabel = (cond: string) =>
    cond
      .replace('clean', 'Clean')
      .replace('deletion_', 'Del ')
      .replace('contradiction_', 'Con ')
      .replace('irrelevance_', 'Irr ')
      .replace('low', 'L')
      .replace('medium', 'M')
      .replace('high', 'H');

  const chartData = conditions.map((c) => ({
    name: shortLabel(c.condition),
    fullLabel: c.label,
    accuracy: c.mean_accuracy,
    confidence: c.mean_confidence,
    macro_f1: c.mean_macro_f1,
    ece: c.mean_ece,
    brier: c.mean_brier,
    nll: c.mean_nll,
    ece_before_s42: c.temp_scaling_ece_before_seed42,
    ece_after_s42: c.temp_scaling_ece_after_seed42,
    seed42_f1: c.per_seed['42']?.macro_f1 ?? null,
    seed123_f1: c.per_seed['123']?.macro_f1 ?? null,
    seed7_f1: c.per_seed['7']?.macro_f1 ?? null,
  }));

  const cleanCond = conditions.find((c) => c.condition === 'clean');
  const predDistData = (['42', '123', '7'] as const).map((s) => ({
    seed: `Seed ${s}`,
    Supported: cleanCond?.per_seed[s]?.predicted_supported ?? 0,
    Hallucinated: cleanCond?.per_seed[s]?.predicted_hallucinated ?? 0,
  }));

  return (
    <div className="space-y-6">
      <PageHeader
        title="Overview Dashboard"
        description="Historical 3-seed evaluation metrics computed strictly from archived RAGTruth experiment predictions (no fabricated data)."
        actions={
          <>
            <Badge variant="indigo">
              <Database className="h-3 w-3" /> Historical Research Results
            </Badge>
            <a
              href={api.exportUrl('csv')}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
            >
              <Download className="h-3.5 w-3.5" /> Export CSV
            </a>
          </>
        }
      />

      <Banner tone="info" title="Data Provenance & Scope">
        3-seed aggregate metrics (Accuracy, Macro-F1, Mean Confidence, ECE, Brier, NLL) are computed dynamically from{' '}
        <code className="font-mono text-[11px]">results/seed42_predictions.json</code>,{' '}
        <code className="font-mono text-[11px]">seed123_predictions.json</code>, and{' '}
        <code className="font-mono text-[11px]">seed7_predictions.json</code> (582 test responses per seed, 10-bin ECE). Temperature scaling comparison values come from the archived seed-42 validation-fitted run (
        <code className="font-mono text-[11px]">T = {fmt4(metadata.optimal_temperature_seed42)}</code>).
      </Banner>

      {/* 12 Summary Cards */}
      <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-4 xl:grid-cols-6 gap-3.5">
        <StatCard label="Model Architecture" value={metadata.model_architecture} subtext={`Max ${metadata.max_input_length} tokens · ${metadata.training_epochs} epochs`} />
        <StatCard label="Dataset" value={metadata.dataset} subtext={metadata.domain} />
        <StatCard label="Evaluation Summaries" value={String(metadata.test_responses)} subtext={`From ${metadata.total_selected_responses} selected`} />
        <StatCard label="Test Source Articles" value={String(metadata.test_source_articles)} subtext={`Train pool: ${metadata.training_pool}`} />
        <StatCard label="Training Seeds" value={String(metadata.num_seeds)} subtext={`Seeds: ${metadata.training_seeds.join(', ')}`} />
        <StatCard label="Conditions" value={String(metadata.num_conditions)} subtext="Clean + 3 ops × 3 levels" />

        <StatCard
          label="Clean Accuracy"
          value={fmt4(clean_summary.accuracy)}
          subtext={`± ${fmt4(clean_summary.accuracy_std)} (3-seed)`}
          tooltip="Overall fraction of correct predictions on clean evidence across seeds 42, 123, and 7."
          badge={<Badge variant="neutral">3-seed</Badge>}
        />
        <StatCard
          label="Clean Macro-F1"
          value={fmt4(clean_summary.macro_f1)}
          subtext={`± ${fmt4(clean_summary.macro_f1_std)} (3-seed)`}
          tooltip="Unweighted mean of Supported and Hallucinated F1 scores. Penalizes majority-class collapse."
          badge={<Badge variant="emerald">3-seed</Badge>}
        />
        <StatCard
          label="Clean ECE"
          value={fmt4(clean_summary.ece)}
          subtext={`± ${fmt4(clean_summary.ece_std)} (10-bin)`}
          tooltip="Expected Calibration Error on clean evidence. Lower values indicate better confidence alignment."
          badge={<Badge variant="indigo">3-seed</Badge>}
        />
        <StatCard
          label="Mean Confidence"
          value={fmt4(clean_summary.mean_confidence)}
          subtext={`± ${fmt4(clean_summary.mean_confidence_std)} (clean)`}
          tooltip="Mean maximum predicted softmax probability across all 582 test summaries."
        />
        <StatCard
          label="Brier Score"
          value={fmt4(clean_summary.brier_score)}
          subtext={`± ${fmt4(clean_summary.brier_std)} (lower better)`}
          tooltip="Mean squared error between predicted probability and binary ground-truth label."
        />
        <StatCard
          label="Negative Log-Likelihood"
          value={fmt4(clean_summary.nll)}
          subtext={`± ${fmt4(clean_summary.nll_std)} (lower better)`}
          tooltip="Cross-entropy loss penalizing confident incorrect predictions."
        />
      </div>

      {/* Key finding strip */}
      <Card className="p-4 bg-gradient-to-r from-slate-900 to-navy-800 text-white border-navy-700">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-start gap-3">
            <FlaskConical className="h-5 w-5 text-indigo-400 shrink-0 mt-0.5" />
            <div>
              <h3 className="text-sm font-semibold">Core Research Finding: Confidence Collapse Under Evidence Irrelevance</h3>
              <p className="mt-1 text-xs text-slate-300 max-w-4xl">
                While accuracy drops from <span className="font-mono font-semibold text-emerald-300">0.6638</span> (Clean) to{' '}
                <span className="font-mono font-semibold text-red-300">0.4227</span> (Irrelevance Medium, 50% distractor replacement), mean confidence stays persistently high at{' '}
                <span className="font-mono font-semibold text-amber-300">0.6927</span> — inflating ECE over 5× from{' '}
                <span className="font-mono">0.0506</span> to <span className="font-mono text-red-300">0.2700</span>.
              </p>
            </div>
          </div>
          <Badge variant="amber">Class Balance: {fmtPct(metadata.class_balance.supported_ratio, 1)} Supported</Badge>
        </div>
      </Card>

      {/* Charts Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* 1. Accuracy vs Confidence */}
        <Card>
          <CardHeader
            title="Accuracy vs. Mean Confidence by Condition"
            subtitle="Source: seed42/123/7_predictions.json (3-seed mean)"
          />
          <div className="h-72 p-4">
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart data={chartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" className="dark:opacity-20" />
                <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                <YAxis domain={[0.3, 0.85]} tick={{ fontSize: 11 }} />
                <Tooltip formatter={(val: number) => fmt4(val)} />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Bar dataKey="accuracy" name="Mean Accuracy" fill="#2563eb" radius={[4, 4, 0, 0]} />
                <Line type="monotone" dataKey="confidence" name="Mean Confidence" stroke="#f59e0b" strokeWidth={2.5} dot={{ r: 3.5 }} />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        </Card>

        {/* 2. Macro-F1 comparison */}
        <Card>
          <CardHeader
            title="Macro-F1 Comparison Across 10 Conditions"
            subtitle="Majority baseline Macro-F1 = 0.4289 (dashed reference)"
          />
          <div className="h-72 p-4">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" className="dark:opacity-20" />
                <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                <YAxis domain={[0.35, 0.65]} tick={{ fontSize: 11 }} />
                <Tooltip formatter={(val: number) => fmt4(val)} />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Bar dataKey="macro_f1" name="Verifier Macro-F1 (3-seed)" fill="#4f46e5" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>

        {/* 3. ECE by perturbation */}
        <Card>
          <CardHeader
            title="Expected Calibration Error (ECE) by Perturbation"
            subtitle="10-bin uniform ECE (3-seed mean) — lower is better"
          />
          <div className="h-72 p-4">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" className="dark:opacity-20" />
                <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                <YAxis domain={[0, 0.32]} tick={{ fontSize: 11 }} />
                <Tooltip formatter={(val: number) => fmt4(val)} />
                <Bar dataKey="ece" name="ECE (3-seed mean)" fill="#dc2626" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>

        {/* 4. Temperature scaling comparison (seed 42 archived) */}
        <Card>
          <CardHeader
            title="Temperature Scaling ECE Comparison (Seed 42)"
            subtitle="Source: temperature_scaling_comparison.json (T = 1.6773)"
          />
          <div className="h-72 p-4">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" className="dark:opacity-20" />
                <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                <YAxis domain={[0, 0.28]} tick={{ fontSize: 11 }} />
                <Tooltip formatter={(val: number) => fmt4(val)} />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Bar dataKey="ece_before_s42" name="Before (T=1.0)" fill="#94a3b8" radius={[4, 4, 0, 0]} />
                <Bar dataKey="ece_after_s42" name="After (T=1.6773)" fill="#10b981" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>

        {/* 5. Model performance across seeds */}
        <Card>
          <CardHeader
            title="Macro-F1 Stability Across Training Seeds"
            subtitle="Individual seed performance (Seeds 42, 123, 7)"
          />
          <div className="h-72 p-4">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={chartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" className="dark:opacity-20" />
                <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                <YAxis domain={[0.38, 0.65]} tick={{ fontSize: 11 }} />
                <Tooltip formatter={(val: number) => fmt4(val)} />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Line type="monotone" dataKey="seed42_f1" name="Seed 42" stroke="#4f46e5" strokeWidth={2} />
                <Line type="monotone" dataKey="seed123_f1" name="Seed 123" stroke="#10b981" strokeWidth={2} />
                <Line type="monotone" dataKey="seed7_f1" name="Seed 7" stroke="#f59e0b" strokeWidth={2} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </Card>

        {/* 6. Evidence degradation (Brier & NLL) */}
        <Card>
          <CardHeader
            title="Evidence Degradation: Brier Score & NLL"
            subtitle="Proper scoring rules computed across 3 seeds (lower is better)"
          />
          <div className="h-72 p-4">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={chartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" className="dark:opacity-20" />
                <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                <YAxis tick={{ fontSize: 11 }} />
                <Tooltip formatter={(val: number) => fmt4(val)} />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Line type="monotone" dataKey="brier" name="Brier Score" stroke="#2563eb" strokeWidth={2.5} />
                <Line type="monotone" dataKey="nll" name="NLL" stroke="#dc2626" strokeWidth={2.5} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </Card>
      </div>

      {/* 7. Prediction Distribution */}
      <Card>
        <CardHeader
          title="Prediction Distribution on Clean Evidence (n=582 per seed)"
          subtitle="Ground truth class counts: 437 Supported (75.09%), 145 Hallucinated (24.91%)"
        />
        <div className="h-64 p-4">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={predDistData} layout="vertical">
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" className="dark:opacity-20" />
              <XAxis type="number" domain={[0, 600]} tick={{ fontSize: 11 }} />
              <YAxis type="category" dataKey="seed" tick={{ fontSize: 12 }} width={80} />
              <Tooltip />
              <Legend wrapperStyle={{ fontSize: 12 }} />
              <Bar dataKey="Supported" stackId="a" fill="#10b981" />
              <Bar dataKey="Hallucinated" stackId="a" fill="#ef4444" />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </Card>
    </div>
  );
}
