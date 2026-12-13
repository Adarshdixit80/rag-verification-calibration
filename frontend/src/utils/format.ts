export function fmt4(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) return 'N/A';
  return Number(value).toFixed(4);
}

export function fmtPct(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || Number.isNaN(value)) return 'N/A';
  return `${(Number(value) * 100).toFixed(digits)}%`;
}

export function cn(...classes: Array<string | false | null | undefined>): string {
  return classes.filter(Boolean).join(' ');
}

export const CONDITION_OPTIONS = [
  { value: 'clean', label: 'Clean Evidence' },
  { value: 'deletion_low', label: 'Deletion (Low)' },
  { value: 'deletion_medium', label: 'Deletion (Medium)' },
  { value: 'deletion_high', label: 'Deletion (High)' },
  { value: 'contradiction_low', label: 'Contradiction (Low)' },
  { value: 'contradiction_medium', label: 'Contradiction (Medium)' },
  { value: 'contradiction_high', label: 'Contradiction (High)' },
  { value: 'irrelevance_low', label: 'Irrelevance (Low · 30%)' },
  { value: 'irrelevance_medium', label: 'Irrelevance (Medium · 50%)' },
  { value: 'irrelevance_high', label: 'Irrelevance (High · 70%)' },
];
