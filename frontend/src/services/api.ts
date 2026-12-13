import type {
  DashboardPayload,
  HistoryItem,
  ModelStatus,
  PerturbResponse,
  ResearchExample,
  VerifyResponse,
} from '../types/api';

const BASE = (import.meta.env.VITE_API_BASE_URL || '').replace(/\/$/, '');

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    headers: { 'Content-Type': 'application/json', ...(options?.headers || {}) },
    ...options,
  });
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const err = await res.json();
      detail = err.detail || detail;
    } catch {
      // ignore non-json error body
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => request<{ status: string; model_available: boolean; model_identifier: string }>('/api/health'),
  modelStatus: () => request<ModelStatus>('/api/model/status'),
  modelInfo: () => request<Record<string, unknown>>('/api/model/info'),
  dashboard: () => request<DashboardPayload>('/api/dashboard'),
  examples: () => request<{ examples: ResearchExample[]; audit_samples_count: number }>('/api/examples'),
  verify: (payload: {
    evidence: string;
    summary: string;
    temperature?: number;
    condition?: string;
    save_to_history?: boolean;
    notes?: string;
  }) => request<VerifyResponse>('/api/verify', { method: 'POST', body: JSON.stringify(payload) }),
  perturb: (payload: { evidence: string; perturbation_type: string; severity: string; seed: number }) =>
    request<PerturbResponse>('/api/perturb', { method: 'POST', body: JSON.stringify(payload) }),
  compare: (payload: {
    evidence: string;
    summary: string;
    perturbation_type: string;
    severity: string;
    seed: number;
    temperature?: number;
  }) =>
    request<{
      perturbation: PerturbResponse;
      original_prediction: VerifyResponse;
      modified_prediction: VerifyResponse;
      prediction_changed: boolean | null;
      confidence_diff: number | null;
      interpretation: string;
    }>('/api/compare', { method: 'POST', body: JSON.stringify(payload) }),
  runAllConditions: (payload: { evidence: string; summary: string; seed: number; temperature?: number }) =>
    request<{
      model_available: boolean;
      seed: number;
      conditions: Array<{
        condition: string;
        label: string;
        perturbation_type: string;
        severity: string;
        modified_sentence_count: number;
        modified_percentage: number;
        perturbed_evidence: string;
        original_token_count: number;
        perturbed_token_count: number;
        original_truncated: boolean;
        perturbed_truncated: boolean;
        prediction: VerifyResponse;
        prediction_changed: boolean | null;
        confidence_diff: number | null;
      }>;
      note: string;
    }>('/api/run-all-conditions', { method: 'POST', body: JSON.stringify(payload) }),
  calibration: () => request<Record<string, any>>('/api/calibration'),
  calibrate: (payload: { logits?: [number, number]; temperature: number; condition: string; seed: string }) =>
    request<Record<string, any>>('/api/calibrate', { method: 'POST', body: JSON.stringify(payload) }),
  reliability: (params: { condition: string; seed: string; bins: number; temperature?: number }) =>
    request<Record<string, any>>(
      `/api/reliability?condition=${encodeURIComponent(params.condition)}&seed=${encodeURIComponent(params.seed)}&bins=${params.bins}&temperature=${params.temperature ?? 1.0}`,
    ),
  baselines: () => request<Record<string, any>>('/api/baselines'),
  ablation: () => request<Record<string, any>>('/api/ablation'),
  metrics: () => request<{ metrics: Array<Record<string, string>> }>('/api/metrics'),
  experiments: () => request<Record<string, any>>('/api/experiments'),
  selectivePrediction: (payload: {
    condition: string;
    seed: string;
    threshold: number;
    mode: 'threshold' | 'coverage';
    target_coverage?: number;
  }) => request<Record<string, any>>('/api/selective-prediction', { method: 'POST', body: JSON.stringify(payload) }),
  history: (params?: { search?: string; predicted_label?: string; min_confidence?: number }) => {
    const q = new URLSearchParams();
    if (params?.search) q.set('search', params.search);
    if (params?.predicted_label) q.set('predicted_label', params.predicted_label);
    if (params?.min_confidence !== undefined) q.set('min_confidence', String(params.min_confidence));
    const qs = q.toString();
    return request<HistoryItem[]>(`/api/history${qs ? `?${qs}` : ''}`);
  },
  deleteHistory: (id: number) => request<{ deleted: boolean; id: number }>(`/api/history/${id}`, { method: 'DELETE' }),
  exportUrl: (format: 'csv' | 'json' | 'pdf') => `${BASE}/api/export/${format}`,
  figureUrl: (filename: string) => `${BASE}/api/reliability/figures/${filename}`,
  paperStatus: () =>
    request<{ filename: string; path: string; available: boolean; size_bytes: number; url: string | null; message: string | null }>(
      '/api/paper/status',
    ),
  paperPdfUrl: () => `${BASE}/api/paper/pdf`,
  consensusStatus: () => request<Record<string, any>>('/api/consensus/status'),
  consensusResults: () => request<Record<string, any>>('/api/consensus/results'),
  consensusVerify: (payload: { evidence: string; summary: string }) =>
    request<Record<string, any>>('/api/consensus/verify', { method: 'POST', body: JSON.stringify(payload) }),
};
