import React, { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import {
  Bar,
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Download, Maximize2, X, ZoomIn, ZoomOut } from 'lucide-react';
import { api } from '../services/api';
import { Badge, Card, CardHeader, PageHeader, StatCard } from '../components/ui';
import { CONDITION_OPTIONS, fmt4 } from '../utils/format';
import type { ReliabilityBin } from '../types/api';

export default function ReliabilityAnalysisPage() {
  const [condition, setCondition] = useState('clean');
  const [seed, setSeed] = useState('all');
  const [bins, setBins] = useState(10);
  const [lightbox, setLightbox] = useState<{ url: string; title: string; filename: string } | null>(null);
  const [zoom, setZoom] = useState(1);

  const { data } = useQuery({
    queryKey: ['reliability', condition, seed, bins],
    queryFn: () => api.reliability({ condition, seed, bins }),
  });

  const binRows: ReliabilityBin[] = data?.bins ?? [];
  const chartData = binRows.map((b) => ({
    label: `${b.lower.toFixed(1)}–${b.upper.toFixed(1)}`,
    center: b.center,
    perfect: b.center,
    observed_accuracy: b.is_empty ? null : b.observed_accuracy,
    mean_confidence: b.is_empty ? null : b.mean_confidence,
    count: b.count,
    is_empty: b.is_empty,
  }));

  const figures = data?.archived_figures ?? [];

  return (
    <div className="space-y-6">
      <PageHeader
        title="Reliability Analysis & Diagrams"
        description="Interactive reliability diagrams computed from actual saved predictions alongside the three unmodified archived research figures."
      />

      {/* Interactive Controls */}
      <Card className="p-4">
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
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
            <label className="block text-xs font-medium text-slate-500 mb-1">Number of Bins</label>
            <div className="flex gap-2">
              {[5, 10, 15].map((n) => (
                <button
                  key={n}
                  onClick={() => setBins(n)}
                  className={`flex-1 rounded-lg border py-2 text-xs font-medium transition-colors ${
                    bins === n
                      ? 'border-indigo-600 bg-indigo-600 text-white'
                      : 'border-slate-200 bg-white text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200'
                  }`}
                >
                  {n} Bins
                </button>
              ))}
            </div>
          </div>
        </div>
      </Card>

      {/* Metrics summary */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <StatCard label="Observed ECE" value={fmt4(data?.metrics?.ece)} subtext={`${bins}-bin uniform`} />
        <StatCard label="Max Calibration Error (MCE)" value={fmt4(data?.metrics?.mce)} subtext="Worst non-empty bin gap" />
        <StatCard label="Mean Confidence" value={fmt4(data?.metrics?.mean_confidence)} subtext={data?.scope} />
        <StatCard label="Observed Accuracy" value={fmt4(data?.metrics?.accuracy)} subtext={`Gap: ${fmt4(data?.metrics?.calibration_gap)}`} />
      </div>

      {/* Interactive Reliability Diagram */}
      <Card>
        <CardHeader
          title={`Interactive Reliability Diagram — ${data?.condition_label ?? condition}`}
          subtitle="Empty bins are explicitly omitted from accuracy points rather than plotted as zero."
        />
        <div className="h-80 p-4">
          <ResponsiveContainer width="100%" height="100%">
            <ComposedChart data={chartData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" className="dark:opacity-20" />
              <XAxis dataKey="label" tick={{ fontSize: 10 }} />
              <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} />
              <Tooltip
                formatter={(val: any, name: string) => (val === null ? ['Empty bin', name] : [fmt4(val), name])}
              />
              <Legend wrapperStyle={{ fontSize: 12 }} />
              <Bar dataKey="observed_accuracy" name="Observed Accuracy" fill="#4f46e5" radius={[4, 4, 0, 0]} />
              <Line type="linear" dataKey="perfect" name="Perfect Calibration" stroke="#94a3b8" strokeDasharray="5 5" dot={false} />
              <Line type="monotone" dataKey="mean_confidence" name="Mean Confidence" stroke="#f59e0b" strokeWidth={2} connectNulls={false} />
              <ReferenceLine y={0.5} stroke="#cbd5e1" strokeDasharray="2 2" />
            </ComposedChart>
          </ResponsiveContainer>
        </div>
      </Card>

      {/* Bin table */}
      <Card>
        <CardHeader title="Confidence Bin Breakdown" subtitle="Exact counts, accuracy, confidence, and calibration gap" />
        <div className="overflow-x-auto">
          <table className="w-full text-xs text-left">
            <thead className="bg-slate-50 dark:bg-slate-800/70 border-b border-slate-200 dark:border-slate-700">
              <tr>
                <th className="px-4 py-2 font-semibold">Bin Range</th>
                <th className="px-4 py-2 font-semibold">Sample Count</th>
                <th className="px-4 py-2 font-semibold">Mean Confidence</th>
                <th className="px-4 py-2 font-semibold">Observed Accuracy</th>
                <th className="px-4 py-2 font-semibold">Gap (Conf − Acc)</th>
                <th className="px-4 py-2 font-semibold">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
              {binRows.map((b) => (
                <tr key={b.bin_index}>
                  <td className="px-4 py-2 font-mono">{b.lower.toFixed(2)} – {b.upper.toFixed(2)}</td>
                  <td className="px-4 py-2 tabular-nums">{b.count}</td>
                  <td className="px-4 py-2 tabular-nums">{b.is_empty ? '—' : fmt4(b.mean_confidence)}</td>
                  <td className="px-4 py-2 tabular-nums">{b.is_empty ? '—' : fmt4(b.observed_accuracy)}</td>
                  <td className="px-4 py-2 tabular-nums">{b.is_empty ? '—' : fmt4(b.calibration_gap)}</td>
                  <td className="px-4 py-2">
                    {b.is_empty ? <Badge variant="neutral">Empty Bin</Badge> : <Badge variant="indigo">Active</Badge>}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>

      {/* Archived original PNGs */}
      <div className="space-y-3">
        <h2 className="text-base font-semibold text-slate-900 dark:text-white">
          Archived Original Research Figures (Unmodified PNGs)
        </h2>
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
          {figures.map((fig: any) => (
            <Card key={fig.id} className="overflow-hidden flex flex-col">
              <div className="bg-white p-2 border-b border-slate-100 dark:border-slate-800">
                <img
                  src={api.figureUrl(fig.filename)}
                  alt={fig.title}
                  className="h-48 w-full object-contain cursor-pointer"
                  onClick={() => {
                    setZoom(1);
                    setLightbox({ url: api.figureUrl(fig.filename), title: fig.title, filename: fig.filename });
                  }}
                />
              </div>
              <div className="p-4 flex-1 flex flex-col justify-between gap-3">
                <div>
                  <h3 className="text-xs font-semibold">{fig.title}</h3>
                  <p className="mt-1 text-[11px] text-slate-500">{fig.description}</p>
                </div>
                <div className="flex items-center gap-2">
                  <button
                    onClick={() => {
                      setZoom(1);
                      setLightbox({ url: api.figureUrl(fig.filename), title: fig.title, filename: fig.filename });
                    }}
                    className="inline-flex items-center gap-1 rounded-lg border border-slate-200 px-2.5 py-1 text-[11px] font-medium hover:bg-slate-50 dark:border-slate-700 dark:hover:bg-slate-800"
                  >
                    <Maximize2 className="h-3 w-3" /> Fullscreen
                  </button>
                  <a
                    href={api.figureUrl(fig.filename)}
                    download={fig.filename}
                    className="inline-flex items-center gap-1 rounded-lg border border-slate-200 px-2.5 py-1 text-[11px] font-medium hover:bg-slate-50 dark:border-slate-700 dark:hover:bg-slate-800"
                  >
                    <Download className="h-3 w-3" /> Download PNG
                  </a>
                </div>
              </div>
            </Card>
          ))}
        </div>
      </div>

      {/* Fullscreen lightbox */}
      {lightbox && (
        <div className="fixed inset-0 z-50 flex flex-col bg-slate-950/90 p-4">
          <div className="flex items-center justify-between text-white pb-3 border-b border-slate-800">
            <div className="text-sm font-semibold">{lightbox.title} ({lightbox.filename})</div>
            <div className="flex items-center gap-2">
              <button onClick={() => setZoom((z) => Math.max(0.5, z - 0.25))} className="rounded-md bg-slate-800 p-1.5 hover:bg-slate-700" aria-label="Zoom out">
                <ZoomOut className="h-4 w-4" />
              </button>
              <span className="text-xs font-mono w-12 text-center">{Math.round(zoom * 100)}%</span>
              <button onClick={() => setZoom((z) => Math.min(3, z + 0.25))} className="rounded-md bg-slate-800 p-1.5 hover:bg-slate-700" aria-label="Zoom in">
                <ZoomIn className="h-4 w-4" />
              </button>
              <a href={lightbox.url} download={lightbox.filename} className="rounded-md bg-indigo-600 px-3 py-1.5 text-xs font-medium hover:bg-indigo-700">
                Download
              </a>
              <button onClick={() => setLightbox(null)} className="rounded-md bg-slate-800 p-1.5 hover:bg-slate-700" aria-label="Close">
                <X className="h-4 w-4" />
              </button>
            </div>
          </div>
          <div className="flex-1 overflow-auto flex items-center justify-center p-4">
            <img
              src={lightbox.url}
              alt={lightbox.title}
              style={{ transform: `scale(${zoom})`, transformOrigin: 'center' }}
              className="max-h-full rounded bg-white p-2 transition-transform"
            />
          </div>
        </div>
      )}
    </div>
  );
}
