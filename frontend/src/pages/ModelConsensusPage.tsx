import React, { useState } from 'react';
import { useMutation, useQuery } from '@tanstack/react-query';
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
import { Loader2, Play, Users } from 'lucide-react';
import { api } from '../services/api';
import { Badge, Banner, Card, CardHeader, PageHeader, Skeleton, StatCard } from '../components/ui';
import { fmt4, fmtPct } from '../utils/format';

export default function ModelConsensusPage() {
  const [evidence, setEvidence] = useState(
    'Blues legend B.B. King was hospitalized for dehydration caused by Type II diabetes. His daughter Claudette King told the Los Angeles Times that he is much better and resting comfortably at home.',
  );
  const [summary, setSummary] = useState(
    'B.B. King was hospitalized briefly for dehydration due to Type II diabetes and is now recovering well at home.',
  );
  const [liveRes, setLiveRes] = useState<any>(null);

  const { data: status } = useQuery({ queryKey: ['consensusStatus'], queryFn: api.consensusStatus });
  const { data: results, isLoading } = useQuery({ queryKey: ['consensusResults'], queryFn: api.consensusResults });
  const verifyMut = useMutation({
    mutationFn: () => api.consensusVerify({ evidence, summary }),
    onSuccess: (res) => setLiveRes(res),
  });

  if (isLoading) return <Skeleton className="h-96" />;

  const rows: any[] = results?.conditions ?? [];
  const clean = rows.find((r) => r.condition === 'clean');
  const irrLow = rows.find((r) => r.condition === 'irrelevance_low');
  const irrMed = rows.find((r) => r.condition === 'irrelevance_medium');
  const irrHigh = rows.find((r) => r.condition === 'irrelevance_high');

  const chartData = rows.map((r) => ({
    name: r.condition.replace('irrelevance_', 'Irr ').replace('deletion_', 'Del ').replace('contradiction_', 'Con '),
    Consensus: r.consensus_accuracy,
    Seed42: r.individual_accuracies.seed42,
    Seed123: r.individual_accuracies.seed123,
    Seed7: r.individual_accuracies.seed7,
  }));

  return (
    <div className="space-y-6">
      <PageHeader
        title="Multi-Model Consensus (3-Seed Majority Vote)"
        description="Dynamic majority-vote ensemble across seeds 42, 123, and 7 (≥2 votes determine final label)."
        actions={
          <Badge variant={status?.live_consensus_available ? 'emerald' : 'amber'}>
            <Users className="h-3 w-3" />
            {status?.loaded_checkpoint_count ?? 1} / 3 Checkpoints Loaded
          </Badge>
        }
      />

      <Banner tone={status?.live_consensus_available ? 'success' : 'warning'} title="Live Consensus Checkpoint Status">
        {status?.note}
      </Banner>

      {/* Checkpoint readiness cards */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        {(status?.models ?? []).map((m: any) => (
          <Card key={m.id} className="p-4 space-y-2">
            <div className="flex items-center justify-between">
              <span className="font-semibold text-sm">{m.folder}</span>
              <Badge variant={m.available ? 'emerald' : 'amber'}>{m.available ? 'Loaded' : 'Missing'}</Badge>
            </div>
            <div className="text-xs text-slate-500">Seed {m.seed} · {m.temperature_note}</div>
          </Card>
        ))}
      </div>

      {/* Live 3-Model Majority Vote Tester */}
      <Card>
        <CardHeader
          title="Live 3-Model Consensus Verification"
          subtitle="Runs all three independent fine-tuned DeBERTa-v3-base checkpoints (seeds 42, 123, 7)"
          action={
            <button
              onClick={() => verifyMut.mutate()}
              disabled={!status?.live_consensus_available || verifyMut.isPending || !evidence.trim() || !summary.trim()}
              className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
            >
              {verifyMut.isPending ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Play className="h-3.5 w-3.5" />}
              Run 3-Model Vote
            </button>
          }
        />
        <div className="p-5 space-y-4">
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <textarea value={evidence} onChange={(e) => setEvidence(e.target.value)} rows={4} className="w-full rounded-lg border border-slate-200 p-3 text-xs dark:border-slate-700 dark:bg-slate-800" placeholder="Evidence passage..." />
            <textarea value={summary} onChange={(e) => setSummary(e.target.value)} rows={4} className="w-full rounded-lg border border-slate-200 p-3 text-xs dark:border-slate-700 dark:bg-slate-800" placeholder="Generated summary..." />
          </div>
          {verifyMut.isError && <Banner tone="warning">{(verifyMut.error as Error).message}</Banner>}
          {liveRes && (
            <div className="space-y-3 rounded-xl border border-indigo-200 bg-indigo-50/40 p-4 dark:border-indigo-900 dark:bg-indigo-950/20">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <span className="text-xs font-semibold">Majority Decision:</span>
                  <Badge variant={liveRes.final_predicted_label === 'Supported' ? 'emerald' : 'red'}>{liveRes.final_predicted_label}</Badge>
                  <Badge variant="indigo">{liveRes.agreement_type}</Badge>
                </div>
                <span className="text-xs font-mono text-slate-500">Total latency: {liveRes.total_inference_time_ms} ms</span>
              </div>
              <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs">
                {liveRes.individual_results.map((r: any) => (
                  <div key={r.id} className="rounded-lg border border-slate-200 bg-white p-3 dark:border-slate-700 dark:bg-slate-900 space-y-1">
                    <div className="flex justify-between font-semibold">
                      <span>{r.folder} (Seed {r.seed})</span>
                      <Badge variant={r.predicted_label === 'Supported' ? 'emerald' : 'red'}>{r.predicted_label}</Badge>
                    </div>
                    <div>Raw Conf: <span className="font-mono">{fmt4(r.raw_confidence)}</span></div>
                    <div>Calibrated: <span className="font-mono">{r.calibrated_confidence === null ? 'N/A (T=1.0)' : `${fmt4(r.calibrated_confidence)} (T=${Number(r.temperature_used).toFixed(4)})`}</span></div>
                    <div className="text-slate-400">{r.inference_time_ms} ms · {r.token_count} tokens</div>
                  </div>
                ))}
              </div>
              <div className="text-[11px] text-slate-600 dark:text-slate-400">{liveRes.review_recommendation} · {liveRes.calibration_note}</div>
            </div>
          )}
        </div>
      </Card>

      {/* Key consensus metrics */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <StatCard label="Clean Consensus Acc" value={fmtPct(clean?.consensus_accuracy)} subtext={`F1: ${fmt4(clean?.consensus_macro_f1)} · ECE: ${fmt4(clean?.consensus_ece)}`} />
        <StatCard label="30% Replacement Acc" value={fmtPct(irrLow?.consensus_accuracy)} subtext={`Unanimous: ${fmtPct(irrLow?.unanimous_rate, 1)}`} />
        <StatCard label="50% Replacement Acc" value={fmtPct(irrMed?.consensus_accuracy)} subtext={`Unanimous: ${fmtPct(irrMed?.unanimous_rate, 1)}`} />
        <StatCard label="70% Replacement Acc" value={fmtPct(irrHigh?.consensus_accuracy)} subtext={`Unanimous: ${fmtPct(irrHigh?.unanimous_rate, 1)}`} />
      </div>

      <Card>
        <CardHeader title="Historical 3-Seed Majority Vote vs. Individual Seeds" subtitle={results?.scope} />
        <div className="h-80 p-4">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chartData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" className="dark:opacity-20" />
              <XAxis dataKey="name" tick={{ fontSize: 10 }} />
              <YAxis domain={[0.3, 0.8]} tick={{ fontSize: 11 }} />
              <Tooltip formatter={(v: number) => fmt4(v)} />
              <Legend wrapperStyle={{ fontSize: 12 }} />
              <Bar dataKey="Consensus" fill="#4f46e5" radius={[4, 4, 0, 0]} />
              <Bar dataKey="Seed42" fill="#10b981" radius={[4, 4, 0, 0]} />
              <Bar dataKey="Seed123" fill="#f59e0b" radius={[4, 4, 0, 0]} />
              <Bar dataKey="Seed7" fill="#94a3b8" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </Card>

      <Card>
        <CardHeader
          title="Consensus Reliability Breakdown (All 10 Conditions)"
          subtitle="Unanimous 3/3 agreement does NOT guarantee correctness — under 50% irrelevance, 273/461 unanimous predictions are incorrect."
        />
        <div className="overflow-x-auto">
          <table className="w-full text-xs text-left">
            <thead className="bg-slate-50 dark:bg-slate-800/70 border-b border-slate-200 dark:border-slate-700">
              <tr>
                <th className="px-4 py-2.5 font-semibold">Condition</th>
                <th className="px-3 py-2.5 font-semibold">Consensus Acc</th>
                <th className="px-3 py-2.5 font-semibold">Macro-F1</th>
                <th className="px-3 py-2.5 font-semibold">ECE (Maj. Prob)</th>
                <th className="px-3 py-2.5 font-semibold">Unanimous (OK / Err)</th>
                <th className="px-3 py-2.5 font-semibold">Split (OK / Err)</th>
                <th className="px-3 py-2.5 font-semibold">Pred Sup / Hal</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
              {rows.map((r) => (
                <tr key={r.condition}>
                  <td className="px-4 py-2.5 font-medium">{r.label}</td>
                  <td className="px-3 py-2.5 tabular-nums font-semibold">{fmtPct(r.consensus_accuracy)}</td>
                  <td className="px-3 py-2.5 tabular-nums">{fmt4(r.consensus_macro_f1)}</td>
                  <td className="px-3 py-2.5 tabular-nums">{fmt4(r.consensus_ece)}</td>
                  <td className="px-3 py-2.5 tabular-nums">
                    {r.unanimous_count} (<span className="text-emerald-600">{r.unanimous_correct}</span> / <span className="text-red-600">{r.unanimous_incorrect}</span>)
                  </td>
                  <td className="px-3 py-2.5 tabular-nums">
                    {r.split_count} (<span className="text-emerald-600">{r.split_correct}</span> / <span className="text-red-600">{r.split_incorrect}</span>)
                  </td>
                  <td className="px-3 py-2.5 tabular-nums">{r.predicted_supported} / {r.predicted_hallucinated}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  );
}
