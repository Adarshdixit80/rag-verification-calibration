import { describe, expect, it } from 'vitest';
import { CONDITION_OPTIONS, fmt4, fmtPct } from './format';

describe('VeriRAG formatting helpers', () => {
  it('formats numbers to 4 decimal places with leading zeros', () => {
    expect(fmt4(0.6638029)).toBe('0.6638');
    expect(fmt4(0.0506)).toBe('0.0506');
    expect(fmt4(null)).toBe('N/A');
    expect(fmt4(undefined)).toBe('N/A');
  });

  it('formats percentages safely', () => {
    expect(fmtPct(0.750859, 2)).toBe('75.09%');
    expect(fmtPct(null)).toBe('N/A');
  });

  it('lists all 10 experimental conditions', () => {
    expect(CONDITION_OPTIONS).toHaveLength(10);
    expect(CONDITION_OPTIONS[0].value).toBe('clean');
  });
});
