import React, { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { ArrowDown, Download, ExternalLink, Github, Maximize2, X } from 'lucide-react';
import { api } from '../services/api';
import { Badge, Banner, Card, CardHeader, PageHeader } from '../components/ui';

const AUTHORS = [
  'Adarsh Dixit',
  'Abhay Pratap Singh',
  'Ankush Rao',
  'Aman Yadav',
  'Akash Singh',
];

const PIPELINE_STEPS = [
  { title: 'Source Article + Generated Summary', detail: 'RAGTruth CNN/DailyMail pairs (582 held-out test summaries, 97 unique source articles)' },
  { title: 'Evidence Perturbation Engine', detail: 'Clean + Deletion, Contradiction, Irrelevance at Low / Medium / High severities (10 conditions)' },
  { title: 'Tokenizer & Preprocessing', detail: 'Cross-encoder pair formatting: [CLS] Evidence [SEP] Summary [SEP], max_length = 512' },
  { title: 'Fine-tuned DeBERTa-v3-base', detail: 'Class-weighted CrossEntropyLoss, 6 epochs, 3 independent seeds (42, 123, 7)' },
  { title: 'Classification Logits', detail: 'Binary outputs: class 0 = Hallucinated (REFUTED), class 1 = Supported' },
  { title: 'Softmax / Temperature Scaling', detail: 'Post-hoc calibration: softmax(logits / T) with validation-fitted T = 1.6773 (seed 42)' },
  { title: 'Verification & Confidence', detail: 'Prediction label, raw & calibrated confidence, operational review recommendation' },
  { title: 'Calibration & Reliability Analysis', detail: 'ECE, MCE, Brier, NLL, reliability diagrams, bootstrap CIs, selective risk-coverage' },
];

export default function ResearchPaperPage() {
  const [pdfFullscreen, setPdfFullscreen] = useState(false);
  const { data: paperStatus } = useQuery({ queryKey: ['paperStatus'], queryFn: api.paperStatus });

  return (
    <div className="space-y-6">
      <PageHeader
        title="Research Paper"
        description="Calibration and Reliability of RAG Verification Systems under Evidence Perturbations"
        actions={
          <a
            href="https://github.com/Adarshdixit80/rag-verification-calibration"
            target="_blank"
            rel="noreferrer"
            className="inline-flex items-center gap-1.5 rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-semibold text-white hover:bg-slate-800 dark:bg-indigo-600 dark:hover:bg-indigo-700"
          >
            <Github className="h-3.5 w-3.5" /> View Repository <ExternalLink className="h-3 w-3" />
          </a>
        }
      />

      <Card className="p-6 space-y-4">
        <div className="flex flex-wrap gap-2">
          <Badge variant="indigo">Research Project</Badge>
          <Badge variant="neutral">Department of CSE (AI &amp; ML)</Badge>
          <Badge variant="neutral">KIET Deemed to be University, Ghaziabad, India</Badge>
        </div>
        <h2 className="text-xl font-bold text-slate-900 dark:text-white leading-snug">
          Calibration and Reliability of RAG Verification Systems under Evidence Perturbations
        </h2>
        <div className="flex flex-wrap gap-x-4 gap-y-1 text-sm text-slate-700 dark:text-slate-300 font-medium">
          {AUTHORS.map((a) => (
            <span key={a}>{a}</span>
          ))}
        </div>
      </Card>

      <Card>
        <CardHeader
          title="Research Paper PDF (report/RAG-21.pdf)"
          subtitle={paperStatus?.available ? `Available (${(paperStatus.size_bytes / 1024).toFixed(1)} KB)` : 'Missing file fallback'}
          action={
            paperStatus?.available && (
              <div className="flex gap-2">
                <button
                  onClick={() => setPdfFullscreen(true)}
                  className="inline-flex items-center gap-1 rounded-lg border border-slate-200 px-2.5 py-1 text-xs font-medium hover:bg-slate-50 dark:border-slate-700 dark:hover:bg-slate-800"
                >
                  <Maximize2 className="h-3.5 w-3.5" /> Fullscreen
                </button>
                <a
                  href={api.paperPdfUrl()}
                  download="RAG-21.pdf"
                  className="inline-flex items-center gap-1 rounded-lg bg-indigo-600 px-2.5 py-1 text-xs font-semibold text-white hover:bg-indigo-700"
                >
                  <Download className="h-3.5 w-3.5" /> Download PDF
                </a>
              </div>
            )
          }
        />
        <div className="p-5">
          {paperStatus?.available ? (
            <iframe
              src={api.paperPdfUrl()}
              title="RAG-21 Research Paper"
              className="h-[600px] w-full rounded-lg border border-slate-200 dark:border-slate-700"
            />
          ) : (
            <Banner tone="warning" title="Paper PDF Not Found (report/RAG-21.pdf)">
              {paperStatus?.message || 'Place your compiled research paper at report/RAG-21.pdf to enable embedded reading and download. All paper metadata, findings, and architecture remain available below.'}
            </Banner>
          )}
        </div>
      </Card>

      {pdfFullscreen && paperStatus?.available && (
        <div className="fixed inset-0 z-50 flex flex-col bg-slate-950/95 p-4">
          <div className="flex items-center justify-between text-white pb-3">
            <span className="text-sm font-semibold">RAG-21.pdf — Fullscreen Reader</span>
            <button onClick={() => setPdfFullscreen(false)} className="rounded-md bg-slate-800 p-1.5 hover:bg-slate-700">
              <X className="h-4 w-4" />
            </button>
          </div>
          <iframe src={api.paperPdfUrl()} title="RAG-21 Fullscreen" className="flex-1 w-full rounded bg-white" />
        </div>
      )}

      <Card>
        <CardHeader title="Abstract" />
        <div className="p-5 text-sm leading-relaxed text-slate-700 dark:text-slate-300 space-y-3">
          <p>
            Retrieval-Augmented Generation (RAG) systems rely on verification modules to flag unsupported or contradictory claims. Existing hallucination detectors report strong accuracy on benchmarks such as RAGTruth, but their calibration — whether a verifier&rsquo;s confidence actually tracks its correctness — is rarely examined under degraded evidence.
          </p>
          <p>
            We build a controlled evidence-perturbation framework (deletion, contradiction, irrelevance at three severities each), fine-tune a DeBERTa-v3-base verifier on RAGTruth with a strictly leakage-free article-grouped split, and systematically measure accuracy, macro-F1, and Expected Calibration Error (ECE) across ten evaluation conditions.
          </p>
          <p>
            Deletion and contradiction perturbations degrade the verifier gradually, whereas irrelevance perturbation causes a disproportionate collapse in both accuracy (0.6638 → 0.4227) and calibration (ECE 0.0506 → 0.2700). Temperature scaling (T = 1.6773) reduces ECE across every condition without closing the gap between clean and irrelevance-perturbed evidence. Confidence-based abstention is monotonic on clean evidence but becomes non-monotonic and unreliable under evidence irrelevance.
          </p>
        </div>
      </Card>

      <Card>
        <CardHeader title="System Architecture Pipeline" subtitle="End-to-end verification and calibration workflow" />
        <div className="p-5 flex flex-col items-center gap-2">
          {PIPELINE_STEPS.map((step, i) => (
            <React.Fragment key={step.title}>
              <div className="w-full max-w-2xl rounded-xl border border-indigo-200 bg-indigo-50/50 px-4 py-3 text-center dark:border-indigo-900 dark:bg-indigo-950/30">
                <div className="text-xs font-semibold text-indigo-900 dark:text-indigo-200">{step.title}</div>
                <div className="mt-0.5 text-[11px] text-slate-600 dark:text-slate-400">{step.detail}</div>
              </div>
              {i < PIPELINE_STEPS.length - 1 && <ArrowDown className="h-4 w-4 text-slate-400" />}
            </React.Fragment>
          ))}
        </div>
      </Card>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <Card>
          <CardHeader title="Key Research Findings" />
          <ul className="p-5 space-y-2.5 text-xs leading-relaxed text-slate-700 dark:text-slate-300 list-disc list-inside">
            <li>Irrelevance perturbations trigger severe overconfidence: accuracy drops below random (0.4227) while confidence remains ~0.6927.</li>
            <li>Evidence-reliance ablation confirms removing evidence drops Macro-F1 from 0.5669 to 0.4817 (−0.0852).</li>
            <li>Majority baseline reaches 0.7509 accuracy with 0.4289 Macro-F1, demonstrating accuracy fails under class imbalance.</li>
            <li>Temperature scaling (T = 1.6773) lowers seed-42 ECE in every condition but preserves class rankings.</li>
            <li>Selective prediction abstention becomes non-monotonic under irrelevance noise.</li>
          </ul>
        </Card>

        <Card>
          <CardHeader title="Limitations & Scope" />
          <ul className="p-5 space-y-2.5 text-xs leading-relaxed text-slate-700 dark:text-slate-300 list-disc list-inside">
            <li>Evaluated on CNN/DailyMail summarization subset of RAGTruth (582 test responses, 97 articles).</li>
            <li>Rule-based contradiction perturbation uses regex/entity banks rather than human-authored adversarial rewrites.</li>
            <li>Binary sequence classifier does not perform token-level or span-level hallucination localization.</li>
            <li>Fine-tuned model weights are hosted externally and must be imported locally for live inference.</li>
            <li>No conference acceptance or publication status claims are asserted here.</li>
          </ul>
        </Card>
      </div>

      <Card>
        <CardHeader title="Key References" />
        <ol className="p-5 space-y-2 text-xs text-slate-600 dark:text-slate-400 list-decimal list-inside">
          <li>He, P., Gao, J., &amp; Chen, W. (2021). DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing.</li>
          <li>Guo, C., Pleiss, G., Sun, Y., &amp; Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. ICML.</li>
          <li>Wu, Y., et al. (2024). RAGTruth: A Hallucination Corpus for Developing Trustworthy Retrieval-Augmented Language Models. ACL.</li>
          <li>Es, S., James, J., Espinosa-Anke, L., &amp; Schockaert, S. (2024). RAGAS: Automated Evaluation of Retrieval Augmented Generation. EACL.</li>
          <li>Saad-Falcon, J., et al. (2024). ARES: An Automated Evaluation Framework for Retrieval-Augmented Generation Systems. NAACL.</li>
          <li>Kryscinski, W., et al. (2020). Evaluating the Factual Consistency of Abstractive Text Summarization (FactCC). EMNLP.</li>
          <li>Zha, Y., et al. (2023). AlignScore: Evaluating Factual Consistency with a Unified Alignment Function. ACL.</li>
        </ol>
      </Card>
    </div>
  );
}
