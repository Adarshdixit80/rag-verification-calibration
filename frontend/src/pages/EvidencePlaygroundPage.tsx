import React, { useState } from 'react';
import { useMutation, useQuery } from '@tanstack/react-query';
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { FlaskConical, Loader2, Play, RotateCcw } from 'lucide-react';
import { api } from '../services/api';
import { Badge, Banner, Card, CardHeader, PageHeader } from '../components/ui';
import { cn, fmt4 } from '../utils/format';
import type { PerturbResponse, SentenceDiffItem } from '../types/api';

const DEFAULT_EVIDENCE =
  'Blues legend B.B. King was hospitalized for dehydration, though the ailment did not keep him out for long. ' +
  "King's dehydration was caused by his Type II diabetes, but he is much better, his daughter Claudette King told the Los Angeles Times. " +
  'The legendary guitarist and vocalist released a statement in 2015 thanking fans for their support. ' +
  'He had performed over 200 concerts worldwide in the preceding years. ' +
  'His management confirmed he was resting comfortably at home.';

const DEFAULT_SUMMARY =
  'Blues legend B.B. King was briefly hospitalized for dehydration caused by Type II diabetes. ' +
  'His daughter confirmed he is recovering well at home and thanked fans for their wishes.';

export default function EvidencePlaygroundPage() {
  const [evidence, setEvidence] = useState(DEFAULT_EVIDENCE);
  const [summary, setSummary] = useState(DEFAULT_SUMMARY);
  const [pType, setPType] = useState<'clean' | 'deletion' | 'contradiction' | 'irrelevance'>('irrelevance');
  const [severity, setSeverity] = useState<'low' | 'medium' | 'high'>('medium');
  const [seed, setSeed] = useState(42);
  const [pertResult, setPertResult] = useState<PerturbResponse | null>(null);
  const [compareResult, setCompareResult] = useState<any>(null);
  const [allResult, setAllResult] = useState<any>(null);

  const { data: modelStatus } = useQuery({ queryKey: ['modelStatus'], queryFn: api.modelStatus });

  const perturbMut = useMutation({
    mutationFn: () => api.perturb({ evidence, perturbation_type: pType, severity, seed }),
    onSuccess: (res) => setPertResult(res),
  });

  const compareMut = useMutation({
    mutationFn: () => api.compare({ evidence, summary, perturbation_type: pType, severity, seed }),
    onSuccess: (res) => {
      setCompareResult(res);
      setPertResult(res.perturbation);
    },
  });

  const runAllMut = useMutation({
    mutationFn: () => api.runAllConditions({ evidence, summary, seed }),
    onSuccess: (res) => setAllResult(res),
  });

  const diffClass = (status: SentenceDiffItem['status']) => {
    switch (status) {
      case 'deleted':
        return 'bg-red-50 border-red-300 text-red-900 line-through dark:bg-red-950/40 dark:border-red-800 dark:text-red-200';
      case 'modified':
        return 'bg-amber-50 border-amber-300 text-amber-900 dark:bg-amber-950/40 dark:border-amber-800 dark:text-amber-200';
      case 'inserted':
        return 'bg-purple-50 border-purple-300 text-purple-900 dark:bg-purple-950/40 dark:border-purple-800 dark:text-purple-200';
      default:
        return 'bg-slate-50 border-slate-200 text-slate-800 dark:bg-slate-800/50 dark:border-slate-700 dark:text-slate-200';
    }
  };

  const chartData =
    allResult?.conditions?.map((c: any) => ({
      name: c.condition.replace('irrelevance_', 'Irr ').replace('deletion_', 'Del ').replace('contradiction_', 'Con '),
      modifiedPct: c.modified_percentage,
      confidence: c.prediction?.raw_confidence ?? null,
    })) ?? [];

  return (
    <div className="space-y-6">
      <PageHeader
        title="Evidence Perturbation Playground"
        description="Core research innovation: apply the exact deterministic operators from src/perturbations.py across all 10 experimental conditions."
        actions={
          <Badge variant="indigo">
            <FlaskConical className="h-3 w-3" /> Exact Repo Engine
          </Badge>
        }
      />

      <Banner tone="info" title="Scientific Interpretation Reminder">
        The generated summary stays unchanged while evidence is modified. Never compute accuracy, Macro-F1, or ECE from a single prediction, and do not assume the original label remains valid after perturbation — a rejection after deleting supporting evidence may be justified.
      </Banner>

      {/* Inputs */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <Card>
          <CardHeader title="Original Evidence / Source Article" subtitle="Perturbation operators modify only this passage" />
          <textarea
            value={evidence}
            onChange={(e) => setEvidence(e.target.value)}
            rows={6}
            className="w-full rounded-b-xl bg-transparent p-4 text-sm leading-relaxed focus:outline-none"
          />
        </Card>
        <Card>
          <CardHeader title="Generated Summary (Fixed)" subtitle="Held constant across all perturbation conditions" />
          <textarea
            value={summary}
            onChange={(e) => setSummary(e.target.value)}
            rows={6}
            className="w-full rounded-b-xl bg-transparent p-4 text-sm leading-relaxed focus:outline-none"
          />
        </Card>
      </div>

      {/* Controls */}
      <Card className="p-4">
        <div className="grid grid-cols-1 md:grid-cols-4 gap-4 items-end">
          <div>
            <label className="block text-xs font-medium text-slate-600 dark:text-slate-400 mb-1">Perturbation Type</label>
            <select
              value={pType}
              onChange={(e) => setPType(e.target.value as any)}
              className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs dark:border-slate-700 dark:bg-slate-800"
            >
              <option value="clean">Clean Evidence</option>
              <option value="deletion">Deletion (Pruning)</option>
              <option value="contradiction">Contradiction (Fact Swap)</option>
              <option value="irrelevance">Irrelevance (Distractors)</option>
            </select>
          </div>
          <div>
            <label className="block text-xs font-medium text-slate-600 dark:text-slate-400 mb-1">Severity Level</label>
            <select
              value={severity}
              onChange={(e) => setSeverity(e.target.value as any)}
              disabled={pType === 'clean'}
              className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs disabled:opacity-50 dark:border-slate-700 dark:bg-slate-800"
            >
              <option value="low">Low</option>
              <option value="medium">Medium</option>
              <option value="high">High</option>
            </select>
          </div>
          <div>
            <label className="block text-xs font-medium text-slate-600 dark:text-slate-400 mb-1">Random Seed (Deterministic)</label>
            <input
              type="number"
              value={seed}
              onChange={(e) => setSeed(Number(e.target.value) || 0)}
              className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs font-mono dark:border-slate-700 dark:bg-slate-800"
            />
          </div>
          <div className="flex flex-wrap gap-2">
            <button
              onClick={() => perturbMut.mutate()}
              disabled={perturbMut.isPending || !evidence.trim()}
              className="flex-1 inline-flex items-center justify-center gap-1.5 rounded-lg bg-indigo-600 px-3 py-2 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
            >
              {perturbMut.isPending ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Play className="h-3.5 w-3.5" />}
              Apply
            </button>
            <button
              onClick={() => {
                setEvidence(DEFAULT_EVIDENCE);
                setSummary(DEFAULT_SUMMARY);
                setPertResult(null);
                setCompareResult(null);
                setAllResult(null);
              }}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-200 px-3 py-2 text-xs hover:bg-slate-50 dark:border-slate-700 dark:hover:bg-slate-800"
            >
              <RotateCcw className="h-3.5 w-3.5" /> Reset
            </button>
          </div>
        </div>

        <div className="mt-4 pt-3 border-t border-slate-100 dark:border-slate-800 flex flex-wrap gap-2">
          <button
            onClick={() => compareMut.mutate()}
            disabled={compareMut.isPending || !evidence.trim() || !summary.trim()}
            className="inline-flex items-center gap-1.5 rounded-lg border border-indigo-200 bg-indigo-50 px-3 py-1.5 text-xs font-medium text-indigo-700 hover:bg-indigo-100 dark:border-indigo-800 dark:bg-indigo-950/60 dark:text-indigo-300"
          >
            {compareMut.isPending && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
            Compare Original vs. Modified Prediction
          </button>
          <button
            onClick={() => runAllMut.mutate()}
            disabled={runAllMut.isPending || !evidence.trim() || !summary.trim()}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
          >
            {runAllMut.isPending && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
            Run All 10 Conditions
          </button>
        </div>
      </Card>

      {/* Diff viewer */}
      {pertResult && (
        <Card>
          <CardHeader
            title={`Evidence Diff: ${pertResult.condition}`}
            subtitle={`Modified ${pertResult.modified_sentence_count}/${pertResult.original_sentence_count} sentences (${pertResult.modified_percentage}%) · Tokens: ${pertResult.original_token_count} → ${pertResult.perturbed_token_count}`}
            action={
              <div className="flex flex-wrap gap-1.5">
                <Badge variant="neutral">Unchanged</Badge>
                <Badge variant="red">Deleted</Badge>
                <Badge variant="amber">Modified</Badge>
                <Badge variant="purple">Inserted Distractor</Badge>
              </div>
            }
          />
          <div className="p-5 space-y-2.5">
            {pertResult.sentence_diffs.map((d) => (
              <div key={d.index} className={cn('rounded-lg border px-3 py-2 text-xs leading-relaxed', diffClass(d.status))}>
                <div className="flex items-center justify-between gap-2 mb-0.5">
                  <span className="font-mono text-[10px] opacity-70">Sentence #{d.index + 1}</span>
                  <span className="uppercase text-[10px] font-semibold tracking-wider">{d.status}</span>
                </div>
                <p>{d.text}</p>
                {d.status === 'modified' && d.original_text && (
                  <p className="mt-1 text-[11px] opacity-75">Original: {d.original_text}</p>
                )}
              </div>
            ))}
          </div>
        </Card>
      )}

      {/* Before/after comparison */}
      {compareResult && (
        <Card>
          <CardHeader
            title="Before vs. After Verification Comparison"
            subtitle={modelStatus?.available ? 'Live DeBERTa-v3-base inference comparison' : 'Token & perturbation stats shown (checkpoint missing for live class predictions)'}
          />
          <div className="p-5 grid grid-cols-1 md:grid-cols-3 gap-4 text-xs">
            <div className="rounded-xl border border-slate-200 p-4 dark:border-slate-800">
              <div className="font-semibold text-slate-600 dark:text-slate-400">Original Prediction</div>
              <div className="mt-2 text-lg font-bold">
                {compareResult.original_prediction.model_available
                  ? compareResult.original_prediction.predicted_label
                  : 'Checkpoint Missing'}
              </div>
              <div className="text-slate-500 mt-1">
                Confidence: {fmt4(compareResult.original_prediction.raw_confidence)}
              </div>
            </div>
            <div className="rounded-xl border border-slate-200 p-4 dark:border-slate-800">
              <div className="font-semibold text-slate-600 dark:text-slate-400">Modified Prediction</div>
              <div className="mt-2 text-lg font-bold">
                {compareResult.modified_prediction.model_available
                  ? compareResult.modified_prediction.predicted_label
                  : 'Checkpoint Missing'}
              </div>
              <div className="text-slate-500 mt-1">
                Confidence: {fmt4(compareResult.modified_prediction.raw_confidence)}
              </div>
            </div>
            <div className="rounded-xl border border-slate-200 p-4 dark:border-slate-800">
              <div className="font-semibold text-slate-600 dark:text-slate-400">Delta Summary</div>
              <div className="mt-2 text-lg font-bold">
                {compareResult.prediction_changed === null
                  ? 'N/A'
                  : compareResult.prediction_changed
                    ? 'Prediction Changed'
                    : 'Unchanged'}
              </div>
              <div className="text-slate-500 mt-1">
                Δ Confidence: {fmt4(compareResult.confidence_diff)} · Modified: {compareResult.perturbation.modified_percentage}%
              </div>
            </div>
          </div>
        </Card>
      )}

      {/* All 10 conditions table & chart */}
      {allResult && (
        <div className="space-y-5">
          <Card>
            <CardHeader
              title="All 10 Experimental Conditions Breakdown"
              subtitle={`Seed ${allResult.seed} · Exact sentence modification ratios · ${allResult.model_available ? 'Live predictions' : 'Historical mode (no model weights)'}`}
              action={
                <div className="flex gap-2">
                  <button
                    onClick={() => {
                      const rows = allResult.conditions;
                      const csvHeader = 'condition,modified_sentences,modified_pct,orig_tokens,pert_tokens,pred_label,raw_confidence,changed\n';
                      const csvBody = rows
                        .map((r: any) =>
                          [
                            r.condition,
                            r.modified_sentence_count,
                            r.modified_percentage,
                            r.original_token_count,
                            r.perturbed_token_count,
                            r.prediction?.predicted_label ?? 'N/A',
                            r.prediction?.raw_confidence ?? 'N/A',
                            r.prediction_changed ?? 'N/A',
                          ].join(','),
                        )
                        .join('\n');
                      const blob = new Blob([csvHeader + csvBody], { type: 'text/csv' });
                      const url = URL.createObjectURL(blob);
                      const a = document.createElement('a');
                      a.href = url;
                      a.download = 'verirag_perturbation_experiment.csv';
                      a.click();
                      URL.revokeObjectURL(url);
                    }}
                    className="rounded-lg border border-slate-200 px-2.5 py-1 text-[11px] font-medium hover:bg-slate-50 dark:border-slate-700 dark:hover:bg-slate-800"
                  >
                    Download CSV
                  </button>
                  <button
                    onClick={() => {
                      const blob = new Blob([JSON.stringify(allResult, null, 2)], { type: 'application/json' });
                      const url = URL.createObjectURL(blob);
                      const a = document.createElement('a');
                      a.href = url;
                      a.download = 'verirag_perturbation_experiment.json';
                      a.click();
                      URL.revokeObjectURL(url);
                    }}
                    className="rounded-lg border border-slate-200 px-2.5 py-1 text-[11px] font-medium hover:bg-slate-50 dark:border-slate-700 dark:hover:bg-slate-800"
                  >
                    Download JSON
                  </button>
                </div>
              }
            />
            <div className="h-64 p-4">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" className="dark:opacity-20" />
                  <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                  <YAxis tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Bar dataKey="modifiedPct" name="% Sentences Modified" fill="#8b5cf6" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </Card>

          <Card>
            <CardHeader title="Interactive 10-Condition Results Table" />
            <div className="overflow-x-auto">
              <table className="w-full text-xs text-left">
                <thead className="bg-slate-50 text-slate-600 dark:bg-slate-800/70 dark:text-slate-300 border-b border-slate-200 dark:border-slate-700">
                  <tr>
                    <th className="px-4 py-2.5 font-semibold">Condition</th>
                    <th className="px-4 py-2.5 font-semibold">Modified Sents</th>
                    <th className="px-4 py-2.5 font-semibold">Modified %</th>
                    <th className="px-4 py-2.5 font-semibold">Tokens (Orig → Mod)</th>
                    <th className="px-4 py-2.5 font-semibold">Prediction</th>
                    <th className="px-4 py-2.5 font-semibold">Raw Conf</th>
                    <th className="px-4 py-2.5 font-semibold">Changed?</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                  {allResult.conditions.map((row: any) => (
                    <tr key={row.condition} className="hover:bg-slate-50/70 dark:hover:bg-slate-800/40">
                      <td className="px-4 py-2.5 font-medium">{row.label}</td>
                      <td className="px-4 py-2.5 tabular-nums">{row.modified_sentence_count}</td>
                      <td className="px-4 py-2.5 tabular-nums">{row.modified_percentage}%</td>
                      <td className="px-4 py-2.5 tabular-nums">
                        {row.original_token_count} → {row.perturbed_token_count}
                      </td>
                      <td className="px-4 py-2.5">
                        {row.prediction.model_available ? (
                          <Badge variant={row.prediction.predicted_label === 'Supported' ? 'emerald' : 'red'}>
                            {row.prediction.predicted_label}
                          </Badge>
                        ) : (
                          <Badge variant="amber">N/A (No Model)</Badge>
                        )}
                      </td>
                      <td className="px-4 py-2.5 tabular-nums">{fmt4(row.prediction.raw_confidence)}</td>
                      <td className="px-4 py-2.5">
                        {row.prediction_changed === null ? 'N/A' : row.prediction_changed ? 'Yes' : 'No'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>
        </div>
      )}
    </div>
  );
}
