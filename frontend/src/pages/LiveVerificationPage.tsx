import React, { useState } from 'react';
import { useMutation, useQuery } from '@tanstack/react-query';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import {
  ArrowLeftRight,
  Check,
  Copy,
  Download,
  Loader2,
  ShieldCheck,
  Trash2,
} from 'lucide-react';
import { api } from '../services/api';
import { Badge, Banner, Card, CardHeader, PageHeader } from '../components/ui';
import { fmt4, fmtPct } from '../utils/format';
import type { VerifyResponse } from '../types/api';

export default function LiveVerificationPage() {
  const [evidence, setEvidence] = useState('');
  const [summary, setSummary] = useState('');
  const [exampleIdx, setExampleIdx] = useState(0);
  const [saveHistory, setSaveHistory] = useState(false);
  const [temperature, setTemperature] = useState(1.6773);
  const [copied, setCopied] = useState(false);
  const [result, setResult] = useState<VerifyResponse | null>(null);

  const { data: modelStatus, isSuccess: backendOnline } = useQuery({ queryKey: ['modelStatus'], queryFn: api.modelStatus });
  const { data: examplesData } = useQuery({ queryKey: ['examples'], queryFn: api.examples });
  const examples = examplesData?.examples ?? [];

  const approxTokens = Math.round(((evidence.trim().split(/\s+/).filter(Boolean).length + summary.trim().split(/\s+/).filter(Boolean).length) * 1.3)) + (evidence || summary ? 3 : 0);
  const willTruncate = approxTokens > 512;

  const verifyMut = useMutation({
    mutationFn: () =>
      api.verify({
        evidence,
        summary,
        temperature,
        condition: 'clean',
        save_to_history: saveHistory,
      }),
    onSuccess: (res) => setResult(res),
  });

  const loadExample = (idx: number) => {
    const ex = examples[idx];
    if (!ex) return;
    setEvidence(ex.evidence);
    setSummary(ex.summary);
    setExampleIdx(idx);
    setResult(null);
  };

  const swapExample = () => {
    if (!examples.length) return;
    loadExample((exampleIdx + 1) % examples.length);
  };

  const copyResult = async () => {
    if (!result) return;
    await navigator.clipboard.writeText(JSON.stringify(result, null, 2));
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  const exportResult = () => {
    if (!result) return;
    const blob = new Blob([JSON.stringify({ evidence, summary, result }, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'verirag_verification_result.json';
    a.click();
    URL.revokeObjectURL(url);
  };

  const probData =
    result && result.model_available
      ? [
          {
            label: 'Supported (Raw)',
            value: result.supported_probability ?? 0,
            color: '#10b981',
          },
          {
            label: 'Hallucinated (Raw)',
            value: result.hallucinated_probability ?? 0,
            color: '#ef4444',
          },
          {
            label: `Supported (T=${temperature.toFixed(2)})`,
            value: result.calibrated_supported_probability ?? 0,
            color: '#34d399',
          },
          {
            label: `Hallucinated (T=${temperature.toFixed(2)})`,
            value: result.calibrated_hallucinated_probability ?? 0,
            color: '#f87171',
          },
        ]
      : [];

  return (
    <div className="space-y-6">
      <PageHeader
        title="Live AI Verification"
        description="Run real binary sequence-classification inference using the fine-tuned DeBERTa-v3-base verifier ([CLS] Evidence [SEP] Summary [SEP])."
      />

      {/* 4 Explicit Status Indicators */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
        <div className="flex items-center justify-between rounded-xl border border-slate-200 bg-white px-3.5 py-2.5 text-xs dark:border-slate-800 dark:bg-slate-900">
          <span className="text-slate-600 dark:text-slate-400">Backend Online</span>
          <Badge variant={backendOnline ? 'emerald' : 'red'}>{backendOnline ? 'Online' : 'Offline'}</Badge>
        </div>
        <div className="flex items-center justify-between rounded-xl border border-slate-200 bg-white px-3.5 py-2.5 text-xs dark:border-slate-800 dark:bg-slate-900">
          <span className="text-slate-600 dark:text-slate-400">Research Data Available</span>
          <Badge variant={backendOnline ? 'emerald' : 'neutral'}>{backendOnline ? 'Available' : 'Unknown'}</Badge>
        </div>
        <div className="flex items-center justify-between rounded-xl border border-slate-200 bg-white px-3.5 py-2.5 text-xs dark:border-slate-800 dark:bg-slate-900">
          <span className="text-slate-600 dark:text-slate-400">AI Model Loaded</span>
          <Badge variant={modelStatus?.available ? 'emerald' : 'amber'}>{modelStatus?.available ? 'Loaded' : 'Not Loaded'}</Badge>
        </div>
        <div className="flex items-center justify-between rounded-xl border border-slate-200 bg-white px-3.5 py-2.5 text-xs dark:border-slate-800 dark:bg-slate-900">
          <span className="text-slate-600 dark:text-slate-400">Live Inference Available</span>
          <Badge variant={modelStatus?.available ? 'emerald' : 'amber'}>{modelStatus?.available ? 'Ready' : 'Awaiting Weights'}</Badge>
        </div>
      </div>

      {/* Live Token Counter & Truncation Warning */}
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs px-1">
        <span className="text-slate-500 dark:text-slate-400">
          Estimated input pair length: <span className={`font-mono font-semibold ${willTruncate ? 'text-amber-600 dark:text-amber-400' : 'text-slate-800 dark:text-slate-200'}`}>{approxTokens}</span> / 512 tokens
        </span>
        {willTruncate && (
          <Badge variant="amber">Truncation Warning: exceeds 512-token model limit</Badge>
        )}
      </div>

      {modelStatus && !modelStatus.available && (
        <Banner tone="warning" title="Fine-Tuned Model Checkpoint Required for Live Inference">
          <p>{modelStatus.message}</p>
          <p className="mt-1 font-mono text-[11px] bg-amber-100/80 dark:bg-amber-950/60 px-2 py-1 rounded">
            python scripts/import_model.py --source &lt;kaggle-checkpoint-dir-or-hf-repo&gt;
          </p>
          <p className="mt-1">
            In keeping with scientific integrity, VeriRAG never substitutes an untrained base classifier for the fine-tuned research model. All historical results, perturbation previews, calibration lab, reliability diagrams, and selective prediction tools remain fully functional.
          </p>
        </Banner>
      )}

      {/* Sample selector bar */}
      <Card className="p-4">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-xs font-medium text-slate-600 dark:text-slate-400 mr-1">Research Examples:</span>
          {examples.map((ex, i) => (
            <button
              key={ex.id}
              onClick={() => loadExample(i)}
              className={`rounded-full border px-2.5 py-1 text-[11px] font-medium transition-colors ${
                i === exampleIdx && evidence === ex.evidence
                  ? 'border-indigo-600 bg-indigo-600 text-white'
                  : 'border-slate-200 bg-white text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300'
              }`}
            >
              {ex.category}
            </button>
          ))}
        </div>
      </Card>

      {/* Dual input panels */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <Card className="flex flex-col">
          <CardHeader title="Source Article / Retrieved Evidence" subtitle="Premise (Text A) — tokenized first before [SEP]" />
          <textarea
            value={evidence}
            onChange={(e) => setEvidence(e.target.value)}
            placeholder="Paste the retrieved source article or evidence passage here..."
            rows={10}
            className="w-full flex-1 resize-y rounded-b-xl bg-transparent p-4 text-sm leading-relaxed text-slate-800 placeholder:text-slate-400 focus:outline-none dark:text-slate-100"
          />
        </Card>

        <Card className="flex flex-col">
          <CardHeader title="Generated Summary / Answer" subtitle="Hypothesis (Text B) — evaluated against the evidence above" />
          <textarea
            value={summary}
            onChange={(e) => setSummary(e.target.value)}
            placeholder="Paste the LLM-generated summary or answer to verify..."
            rows={10}
            className="w-full flex-1 resize-y rounded-b-xl bg-transparent p-4 text-sm leading-relaxed text-slate-800 placeholder:text-slate-400 focus:outline-none dark:text-slate-100"
          />
        </Card>
      </div>

      {/* Controls */}
      <Card className="p-4">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex flex-wrap items-center gap-2">
            <button
              onClick={() => verifyMut.mutate()}
              disabled={!evidence.trim() || !summary.trim() || verifyMut.isPending}
              className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50 transition-colors"
            >
              {verifyMut.isPending ? <Loader2 className="h-4 w-4 animate-spin" /> : <ShieldCheck className="h-4 w-4" />}
              Verify Summary
            </button>
            <button
              onClick={() => loadExample(exampleIdx)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
            >
              Load Research Example
            </button>
            <button
              onClick={swapExample}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
            >
              <ArrowLeftRight className="h-3.5 w-3.5" /> Swap Example
            </button>
            <button
              onClick={() => {
                setEvidence('');
                setSummary('');
                setResult(null);
              }}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
            >
              <Trash2 className="h-3.5 w-3.5" /> Clear Inputs
            </button>
          </div>

          <div className="flex flex-wrap items-center gap-4 text-xs">
            <label className="flex items-center gap-2 text-slate-600 dark:text-slate-400">
              <span>Temperature T:</span>
              <input
                type="number"
                step="0.05"
                min="0.05"
                max="5.0"
                value={temperature}
                onChange={(e) => setTemperature(Math.max(0.05, Math.min(5, Number(e.target.value) || 1)))}
                className="w-20 rounded-md border border-slate-200 px-2 py-1 text-xs font-mono dark:border-slate-700 dark:bg-slate-800"
              />
            </label>
            <label className="flex items-center gap-2 text-slate-600 dark:text-slate-400 cursor-pointer">
              <input
                type="checkbox"
                checked={saveHistory}
                onChange={(e) => setSaveHistory(e.target.checked)}
                className="rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"
              />
              Save to History (consent)
            </label>
          </div>
        </div>
      </Card>

      {/* Error */}
      {verifyMut.isError && (
        <Banner tone="warning" title="Verification request failed">
          {(verifyMut.error as Error).message}
        </Banner>
      )}

      {/* Results Panel */}
      {result && (
        <Card>
          <CardHeader
            title="Verification Output"
            subtitle={`Model: ${result.model_identifier} · Seed ${result.training_seed}`}
            action={
              <>
                <button
                  onClick={copyResult}
                  className="inline-flex items-center gap-1 rounded-lg border border-slate-200 px-2.5 py-1 text-xs hover:bg-slate-50 dark:border-slate-700 dark:hover:bg-slate-800"
                >
                  {copied ? <Check className="h-3.5 w-3.5 text-emerald-500" /> : <Copy className="h-3.5 w-3.5" />}
                  {copied ? 'Copied' : 'Copy Result'}
                </button>
                <button
                  onClick={exportResult}
                  className="inline-flex items-center gap-1 rounded-lg border border-slate-200 px-2.5 py-1 text-xs hover:bg-slate-50 dark:border-slate-700 dark:hover:bg-slate-800"
                >
                  <Download className="h-3.5 w-3.5" /> Export Result
                </button>
              </>
            }
          />
          <div className="p-5 space-y-5">
            {!result.model_available ? (
              <Banner tone="warning" title="Live Inference Unavailable (Checkpoint Missing)">
                <p>{result.error_detail}</p>
                <p className="mt-1">
                  Pre-flight tokenization check: estimated <strong>{result.token_count}</strong> / {result.max_length} tokens (
                  {result.truncated ? 'would be truncated' : 'fits within limit'}).
                </p>
              </Banner>
            ) : (
              <>
                <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
                  <div className="rounded-xl border border-slate-200 p-4 dark:border-slate-800">
                    <div className="text-xs text-slate-500">Predicted Class</div>
                    <div className="mt-1.5">
                      <Badge variant={result.predicted_label === 'Supported' ? 'emerald' : 'red'} className="text-sm px-3 py-1">
                        {result.predicted_label}
                      </Badge>
                    </div>
                  </div>
                  <div className="rounded-xl border border-slate-200 p-4 dark:border-slate-800">
                    <div className="text-xs text-slate-500">Raw Confidence (T=1.0)</div>
                    <div className="mt-1 text-2xl font-semibold tabular-nums">{fmtPct(result.raw_confidence)}</div>
                  </div>
                  <div className="rounded-xl border border-slate-200 p-4 dark:border-slate-800">
                    <div className="text-xs text-slate-500">Calibrated (T={result.temperature_applied.toFixed(2)})</div>
                    <div className="mt-1 text-2xl font-semibold tabular-nums text-indigo-600 dark:text-indigo-400">
                      {fmtPct(result.calibrated_confidence)}
                    </div>
                  </div>
                  <div className="rounded-xl border border-slate-200 p-4 dark:border-slate-800">
                    <div className="text-xs text-slate-500">Inference / Tokens</div>
                    <div className="mt-1 text-lg font-semibold tabular-nums">{result.inference_time_ms} ms</div>
                    <div className="text-[11px] text-slate-500">
                      {result.token_count} / {result.max_length} tokens {result.truncated ? '(Truncated)' : ''}
                    </div>
                  </div>
                </div>

                <div className="h-56">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={probData} layout="vertical" margin={{ left: 40, right: 20 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" className="dark:opacity-20" />
                      <XAxis type="number" domain={[0, 1]} tickFormatter={(v) => `${(v * 100).toFixed(0)}%`} tick={{ fontSize: 11 }} />
                      <YAxis type="category" dataKey="label" width={140} tick={{ fontSize: 11 }} />
                      <Tooltip formatter={(v: number) => fmt4(v)} />
                      <Bar dataKey="value" radius={[0, 6, 6, 0]}>
                        {probData.map((entry, idx) => (
                          <Cell key={idx} fill={entry.color} />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>

                <div className="flex flex-wrap items-center gap-3 text-xs">
                  <Badge variant="indigo">Recommendation: {result.review_recommendation}</Badge>
                  {result.saved_record_id && <Badge variant="emerald">Saved to History #{result.saved_record_id}</Badge>}
                </div>
              </>
            )}

            <Banner tone="info" title="Confidence Interpretation Note">
              {result.confidence_disclaimer} Binary classification does not localize individual hallucinated words.
            </Banner>
          </div>
        </Card>
      )}
    </div>
  );
}
