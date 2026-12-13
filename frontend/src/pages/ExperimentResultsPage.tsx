import React, { useMemo, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { ArrowUpDown, Download, FileJson, FileText, Search } from 'lucide-react';
import { api } from '../services/api';
import { Badge, Card, CardHeader, PageHeader, Skeleton } from '../components/ui';
import { fmt4 } from '../utils/format';

export default function ExperimentResultsPage() {
  const [search, setSearch] = useState('');
  const [filterType, setFilterType] = useState('all');
  const [sortKey, setSortKey] = useState<'mean_accuracy' | 'mean_macro_f1' | 'mean_ece' | 'mean_brier' | 'mean_nll'>('mean_macro_f1');
  const [sortDir, setSortDir] = useState<'asc' | 'desc'>('desc');

  const { data, isLoading } = useQuery({ queryKey: ['experiments'], queryFn: api.experiments });

  const rows: any[] = data?.condition_summary_3seed ?? [];
  const inventory: any[] = data?.artifact_inventory ?? [];

  const filtered = useMemo(() => {
    return rows
      .filter((r) => (filterType === 'all' ? true : r.perturbation_type === filterType))
      .filter((r) => r.label.toLowerCase().includes(search.toLowerCase()) || r.condition.toLowerCase().includes(search.toLowerCase()))
      .sort((a, b) => {
        const va = Number(a[sortKey] ?? 0);
        const vb = Number(b[sortKey] ?? 0);
        return sortDir === 'asc' ? va - vb : vb - va;
      });
  }, [rows, search, filterType, sortKey, sortDir]);

  const toggleSort = (key: typeof sortKey) => {
    if (sortKey === key) setSortDir((d) => (d === 'asc' ? 'desc' : 'asc'));
    else {
      setSortKey(key);
      setSortDir('desc');
    }
  };

  if (isLoading) return <Skeleton className="h-96" />;

  return (
    <div className="space-y-6">
      <PageHeader
        title="Experiment Results Explorer"
        description="Browse, filter, sort, and export the complete experimental artifacts from results/ with explicit provenance."
        actions={
          <div className="flex flex-wrap gap-2">
            <a href={api.exportUrl('csv')} className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-800">
              <Download className="h-3.5 w-3.5" /> CSV
            </a>
            <a href={api.exportUrl('json')} className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-800">
              <FileJson className="h-3.5 w-3.5" /> JSON
            </a>
            <a href={api.exportUrl('pdf')} className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700">
              <FileText className="h-3.5 w-3.5" /> Export PDF
            </a>
          </div>
        }
      />

      {/* Filter bar */}
      <Card className="p-4 flex flex-wrap items-center gap-3">
        <div className="relative flex-1 min-w-[200px]">
          <Search className="h-4 w-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
          <input
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search conditions..."
            className="w-full rounded-lg border border-slate-200 pl-9 pr-3 py-1.5 text-xs dark:border-slate-700 dark:bg-slate-800"
          />
        </div>
        <select
          value={filterType}
          onChange={(e) => setFilterType(e.target.value)}
          className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs dark:border-slate-700 dark:bg-slate-800"
        >
          <option value="all">All Perturbation Types</option>
          <option value="clean">Clean</option>
          <option value="deletion">Deletion</option>
          <option value="contradiction">Contradiction</option>
          <option value="irrelevance">Irrelevance</option>
        </select>
      </Card>

      {/* Main Table */}
      <Card>
        <CardHeader
          title="Table II — 3-Seed Performance & Calibration Results (n=582 per seed)"
          subtitle="Computed from seed42/123/7_predictions.json. Seed-42 bootstrap 95% CIs and temperature scaling shown separately."
        />
        <div className="overflow-x-auto">
          <table className="w-full text-xs text-left">
            <thead className="bg-slate-50 dark:bg-slate-800/70 border-b border-slate-200 dark:border-slate-700">
              <tr>
                <th className="px-4 py-2.5 font-semibold">Condition</th>
                <th className="px-3 py-2.5 font-semibold cursor-pointer" onClick={() => toggleSort('mean_accuracy')}>
                  <span className="inline-flex items-center gap-1">Acc (mean±std) <ArrowUpDown className="h-3 w-3" /></span>
                </th>
                <th className="px-3 py-2.5 font-semibold cursor-pointer" onClick={() => toggleSort('mean_macro_f1')}>
                  <span className="inline-flex items-center gap-1">Macro-F1 <ArrowUpDown className="h-3 w-3" /></span>
                </th>
                <th className="px-3 py-2.5 font-semibold">Mean Conf</th>
                <th className="px-3 py-2.5 font-semibold cursor-pointer" onClick={() => toggleSort('mean_ece')}>
                  <span className="inline-flex items-center gap-1">ECE <ArrowUpDown className="h-3 w-3" /></span>
                </th>
                <th className="px-3 py-2.5 font-semibold cursor-pointer" onClick={() => toggleSort('mean_brier')}>
                  <span className="inline-flex items-center gap-1">Brier <ArrowUpDown className="h-3 w-3" /></span>
                </th>
                <th className="px-3 py-2.5 font-semibold cursor-pointer" onClick={() => toggleSort('mean_nll')}>
                  <span className="inline-flex items-center gap-1">NLL <ArrowUpDown className="h-3 w-3" /></span>
                </th>
                <th className="px-3 py-2.5 font-semibold">95% CI F1 (s42)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
              {filtered.map((r) => (
                <tr key={r.condition} className="hover:bg-slate-50/70 dark:hover:bg-slate-800/40">
                  <td className="px-4 py-2.5 font-medium">{r.label}</td>
                  <td className="px-3 py-2.5 tabular-nums">{fmt4(r.mean_accuracy)} ± {fmt4(r.std_accuracy)}</td>
                  <td className="px-3 py-2.5 tabular-nums font-semibold">{fmt4(r.mean_macro_f1)} ± {fmt4(r.std_macro_f1)}</td>
                  <td className="px-3 py-2.5 tabular-nums">{fmt4(r.mean_confidence)}</td>
                  <td className="px-3 py-2.5 tabular-nums">{fmt4(r.mean_ece)}</td>
                  <td className="px-3 py-2.5 tabular-nums">{fmt4(r.mean_brier)}</td>
                  <td className="px-3 py-2.5 tabular-nums">{fmt4(r.mean_nll)}</td>
                  <td className="px-3 py-2.5 font-mono text-[11px]">
                    {r.bootstrap_f1_95ci_seed42
                      ? `[${fmt4(r.bootstrap_f1_95ci_seed42[0])}, ${fmt4(r.bootstrap_f1_95ci_seed42[1])}]`
                      : 'N/A'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>

      {/* Artifact Inventory */}
      <Card>
        <CardHeader title="Repository Artifact Inventory (results/)" subtitle="Verified read-only status of all 19 expected files" />
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2.5 p-4 text-xs">
          {inventory.map((item) => (
            <div key={item.filename} className="flex items-center justify-between rounded-lg border border-slate-200 px-3 py-2 dark:border-slate-800">
              <span className="font-mono text-[11px] truncate">{item.filename}</span>
              <Badge variant={item.exists ? 'emerald' : 'red'}>
                {item.exists ? `${(item.size_bytes / 1024).toFixed(1)} KB` : 'Missing'}
              </Badge>
            </div>
          ))}
        </div>
      </Card>
    </div>
  );
}
