import React from 'react';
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
import { api } from '../services/api';
import { Badge, Banner, Card, CardHeader, PageHeader, Skeleton } from '../components/ui';
import { fmt4 } from '../utils/format';

export default function ModelComparisonPage() {
  const { data, isLoading } = useQuery({ queryKey: ['baselines'], queryFn: api.baselines });

  if (isLoading) return <Skeleton className="h-96" />;

  const models = data?.models ?? [];
  const literature = data?.literature_comparison ?? [];

  const chartData = models.map((m: any) => ({
    name: m.name
      .replace('DeBERTa-v3-base ', 'DeBERTa ')
      .replace(' (T=1.6773)', ' +TS')
      .replace(' Baseline', '')
      .replace('Cosine Similarity', 'Sim'),
    Accuracy: m.accuracy,
    'Macro-F1': m.macro_f1,
  }));

  return (
    <div className="space-y-6">
      <PageHeader
        title="Model & Baseline Comparison"
        description="Compare fine-tuned DeBERTa-v3-base against naive baselines and the no-evidence ablation study using actual repository artifacts."
      />

      <Banner tone="warning" title="Why Accuracy Is Misleading Under Class Imbalance">
        {data?.class_imbalance_note}
      </Banner>

      <Card>
        <CardHeader title="Accuracy vs. Macro-F1 Across Baselines & Verifier Variants" subtitle="Notice how Majority & TF-IDF score high accuracy (~0.75) but collapse on Macro-F1 (~0.43)" />
        <div className="h-80 p-4">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chartData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" className="dark:opacity-20" />
              <XAxis dataKey="name" tick={{ fontSize: 10 }} interval={0} angle={-12} textAnchor="end" height={60} />
              <YAxis domain={[0, 0.9]} tick={{ fontSize: 11 }} />
              <Tooltip formatter={(v: number) => fmt4(v)} />
              <Legend wrapperStyle={{ fontSize: 12 }} />
              <Bar dataKey="Accuracy" fill="#94a3b8" radius={[4, 4, 0, 0]} />
              <Bar dataKey="Macro-F1" fill="#4f46e5" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </Card>

      <Card>
        <CardHeader title="Quantitative Comparison Table" subtitle="Unavailable metrics are honestly marked as N/A. Single-seed and 3-seed runs are explicitly labeled." />
        <div className="overflow-x-auto">
          <table className="w-full text-xs text-left">
            <thead className="bg-slate-50 dark:bg-slate-800/70 border-b border-slate-200 dark:border-slate-700">
              <tr>
                <th className="px-4 py-2.5 font-semibold">Model / Baseline</th>
                <th className="px-4 py-2.5 font-semibold">Scope</th>
                <th className="px-4 py-2.5 font-semibold">Accuracy</th>
                <th className="px-4 py-2.5 font-semibold">Macro-F1</th>
                <th className="px-4 py-2.5 font-semibold">Precision</th>
                <th className="px-4 py-2.5 font-semibold">Recall</th>
                <th className="px-4 py-2.5 font-semibold">ECE</th>
                <th className="px-4 py-2.5 font-semibold">Brier</th>
                <th className="px-4 py-2.5 font-semibold">NLL</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
              {models.map((m: any) => (
                <tr key={m.id} className={m.id === 'deberta_v3_3seed' ? 'bg-indigo-50/40 dark:bg-indigo-950/20' : ''}>
                  <td className="px-4 py-2.5">
                    <div className="font-semibold">{m.name}</div>
                    <div className="text-[11px] text-slate-500">{m.description}</div>
                  </td>
                  <td className="px-4 py-2.5">
                    <Badge variant={m.scope.includes('3-seed') ? 'emerald' : 'neutral'}>{m.scope}</Badge>
                  </td>
                  <td className="px-4 py-2.5 tabular-nums">{fmt4(m.accuracy)}</td>
                  <td className="px-4 py-2.5 tabular-nums font-semibold">{fmt4(m.macro_f1)}</td>
                  <td className="px-4 py-2.5 tabular-nums">{fmt4(m.precision)}</td>
                  <td className="px-4 py-2.5 tabular-nums">{fmt4(m.recall)}</td>
                  <td className="px-4 py-2.5 tabular-nums">{fmt4(m.ece)}</td>
                  <td className="px-4 py-2.5 tabular-nums">{fmt4(m.brier_score)}</td>
                  <td className="px-4 py-2.5 tabular-nums">{fmt4(m.nll)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>

      <Card>
        <CardHeader
          title="Qualitative Literature Comparison (No Head-to-Head Claim)"
          subtitle="External systems (RAGAS, ARES, FactCC, AlignScore) were NOT re-evaluated under this protocol."
        />
        <div className="overflow-x-auto">
          <table className="w-full text-xs text-left">
            <thead className="bg-slate-50 dark:bg-slate-800/70 border-b border-slate-200 dark:border-slate-700">
              <tr>
                <th className="px-4 py-2.5 font-semibold">System</th>
                <th className="px-4 py-2.5 font-semibold">Paradigm</th>
                <th className="px-4 py-2.5 font-semibold">Calibration Evaluated?</th>
                <th className="px-4 py-2.5 font-semibold">Perturbation Stress Test?</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
              {literature.map((l: any) => (
                <tr key={l.system} className={l.system.includes('VeriRAG') ? 'bg-indigo-50/40 dark:bg-indigo-950/20 font-medium' : ''}>
                  <td className="px-4 py-2.5 font-semibold">{l.system}</td>
                  <td className="px-4 py-2.5">{l.paradigm}</td>
                  <td className="px-4 py-2.5">{l.calibration_evaluated}</td>
                  <td className="px-4 py-2.5">{l.perturbation_stress_test}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  );
}
