import React from 'react';
import { Card, CardHeader, PageHeader } from '../components/ui';

export default function AboutProjectPage() {
  return (
    <div className="space-y-6">
      <PageHeader
        title="About VeriRAG"
        description="Verify the Evidence. Measure the Confidence. — End Semester Examination research platform."
      />
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <Card>
          <CardHeader title="Project Identity" />
          <div className="p-5 space-y-2 text-xs text-slate-700 dark:text-slate-300">
            <p><strong>Platform:</strong> VeriRAG — RAG Verification and Reliability Analysis Platform</p>
            <p><strong>Institution:</strong> Department of CSE (AI &amp; ML), KIET Deemed to be University, Ghaziabad, India</p>
            <p><strong>Team:</strong> Adarsh Dixit, Abhay Pratap Singh, Ankush Rao, Aman Yadav, Akash Singh</p>
            <p><strong>Core Architecture:</strong> React + TypeScript + Vite + Tailwind + FastAPI + PyTorch + Transformers + SQLAlchemy</p>
          </div>
        </Card>
        <Card>
          <CardHeader title="Scientific Integrity Guarantees" />
          <ul className="p-5 space-y-2 text-xs text-slate-700 dark:text-slate-300 list-disc list-inside">
            <li>Zero hardcoded fake predictions or fabricated evaluation numbers.</li>
            <li>Untrained models are never substituted for fine-tuned research weights.</li>
            <li>Original research source files and archived results PNG/JSON/CSV files remain untouched.</li>
            <li>Single-seed (seed 42) and 3-seed aggregate metrics are explicitly distinguished.</li>
            <li>Temperature scaling is clearly explained as accuracy-preserving post-hoc calibration.</li>
          </ul>
        </Card>
      </div>
    </div>
  );
}
