import React, { useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Download, Search, Trash2 } from 'lucide-react';
import { api } from '../services/api';
import { Badge, Banner, Card, CardHeader, PageHeader } from '../components/ui';
import { fmtPct } from '../utils/format';

export default function PredictionHistoryPage() {
  const [search, setSearch] = useState('');
  const [labelFilter, setLabelFilter] = useState('');
  const [minConf, setMinConf] = useState<string>('');
  const qc = useQueryClient();

  const { data: records = [], isLoading } = useQuery({
    queryKey: ['history', search, labelFilter, minConf],
    queryFn: () =>
      api.history({
        search: search || undefined,
        predicted_label: labelFilter || undefined,
        min_confidence: minConf ? Number(minConf) : undefined,
      }),
  });

  const deleteMut = useMutation({
    mutationFn: (id: number) => api.deleteHistory(id),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['history'] }),
  });

  const exportHistory = () => {
    const blob = new Blob([JSON.stringify(records, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'verirag_prediction_history.json';
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-6">
      <PageHeader
        title="Prediction History"
        description="Search, filter, export, and manage consent-saved live inference records stored in SQLite/PostgreSQL."
        actions={
          <button
            onClick={exportHistory}
            disabled={!records.length}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium hover:bg-slate-50 disabled:opacity-50 dark:border-slate-700 dark:bg-slate-800"
          >
            <Download className="h-3.5 w-3.5" /> Export JSON ({records.length})
          </button>
        }
      />

      <Banner tone="info" title="Privacy-First Storage">
        Submitted articles and summaries are <strong>never</strong> saved automatically. Records appear here only when a user explicitly enables the &ldquo;Save to History (consent)&rdquo; checkbox during live verification.
      </Banner>

      <Card className="p-4 grid grid-cols-1 sm:grid-cols-3 gap-3">
        <div className="relative">
          <Search className="h-4 w-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
          <input
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search evidence, summary, notes..."
            className="w-full rounded-lg border border-slate-200 pl-9 pr-3 py-1.5 text-xs dark:border-slate-700 dark:bg-slate-800"
          />
        </div>
        <select
          value={labelFilter}
          onChange={(e) => setLabelFilter(e.target.value)}
          className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs dark:border-slate-700 dark:bg-slate-800"
        >
          <option value="">All Predicted Classes</option>
          <option value="Supported">Supported</option>
          <option value="Hallucinated">Hallucinated</option>
        </select>
        <input
          type="number"
          step="0.05"
          min="0"
          max="1"
          value={minConf}
          onChange={(e) => setMinConf(e.target.value)}
          placeholder="Min confidence (e.g. 0.70)"
          className="rounded-lg border border-slate-200 px-3 py-1.5 text-xs font-mono dark:border-slate-700 dark:bg-slate-800"
        />
      </Card>

      <Card>
        <CardHeader title="Saved Verification Records" subtitle={isLoading ? 'Loading...' : `${records.length} record(s)`} />
        {!records.length ? (
          <div className="p-10 text-center text-xs text-slate-500">
            No saved predictions yet. Load a fine-tuned checkpoint and opt in to saving during Live Verification to build history.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left">
              <thead className="bg-slate-50 dark:bg-slate-800/70 border-b border-slate-200 dark:border-slate-700">
                <tr>
                  <th className="px-4 py-2.5 font-semibold">Timestamp</th>
                  <th className="px-4 py-2.5 font-semibold">Condition</th>
                  <th className="px-4 py-2.5 font-semibold">Prediction</th>
                  <th className="px-4 py-2.5 font-semibold">Raw Conf</th>
                  <th className="px-4 py-2.5 font-semibold">Summary Excerpt</th>
                  <th className="px-4 py-2.5 font-semibold text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                {records.map((rec) => (
                  <tr key={rec.id}>
                    <td className="px-4 py-2.5 font-mono text-[11px]">{new Date(rec.created_at).toLocaleString()}</td>
                    <td className="px-4 py-2.5"><Badge variant="neutral">{rec.condition}</Badge></td>
                    <td className="px-4 py-2.5">
                      <Badge variant={rec.predicted_label === 'Supported' ? 'emerald' : 'red'}>{rec.predicted_label}</Badge>
                    </td>
                    <td className="px-4 py-2.5 tabular-nums">{fmtPct(rec.raw_confidence)}</td>
                    <td className="px-4 py-2.5 max-w-xs truncate">{rec.summary_text}</td>
                    <td className="px-4 py-2.5 text-right">
                      <button
                        onClick={() => {
                          if (window.confirm(`Delete prediction record #${rec.id}?`)) deleteMut.mutate(rec.id);
                        }}
                        className="inline-flex items-center gap-1 rounded-md px-2 py-1 text-red-600 hover:bg-red-50 dark:hover:bg-red-950/40"
                      >
                        <Trash2 className="h-3.5 w-3.5" /> Delete
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>
    </div>
  );
}
