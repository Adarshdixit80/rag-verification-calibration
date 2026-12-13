import React from 'react';
import { useQuery } from '@tanstack/react-query';
import { api } from '../services/api';
import { Badge, Banner, Card, CardHeader, PageHeader } from '../components/ui';

export default function SettingsPage() {
  const { data: status } = useQuery({ queryKey: ['modelStatus'], queryFn: api.modelStatus });
  const { data: info } = useQuery({ queryKey: ['modelInfo'], queryFn: api.modelInfo });

  return (
    <div className="space-y-6">
      <PageHeader
        title="Settings & Model Configuration"
        description="Inspect backend connectivity, checkpoint status, and local/Hugging Face import instructions."
      />

      <Card>
        <CardHeader
          title="Fine-Tuned Model Checkpoint Status"
          action={<Badge variant={status?.available ? 'emerald' : 'amber'}>{status?.available ? 'Loaded' : 'Missing'}</Badge>}
        />
        <div className="p-5 space-y-3 text-xs">
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            <div><span className="text-slate-500">Architecture:</span> <span className="font-mono">{status?.model_architecture}</span></div>
            <div><span className="text-slate-500">Device:</span> <span className="font-mono">{status?.device}</span></div>
            <div><span className="text-slate-500">Max Token Length:</span> <span className="font-mono">{status?.max_length}</span></div>
            <div><span className="text-slate-500">Default Temperature:</span> <span className="font-mono">{status?.default_temperature?.toFixed(4)}</span></div>
            <div><span className="text-slate-500">Checkpoint Source:</span> <span className="font-mono">{status?.checkpoint_source}</span></div>
            <div><span className="text-slate-500">Models Directory:</span> <span className="font-mono break-all">{String(info?.local_models_dir ?? '')}</span></div>
          </div>
          <Banner tone={status?.available ? 'success' : 'warning'} title="Checkpoint Import Instructions">
            <p>{status?.import_instructions}</p>
            <pre className="mt-2 rounded-lg bg-slate-900 p-3 text-[11px] text-slate-100 overflow-x-auto">
{`# Import a local Kaggle-exported checkpoint directory:
python scripts/import_model.py --source /path/to/kaggle_checkpoint

# Or download from Hugging Face Hub:
python scripts/import_model.py --source <org>/<repo-name> --hf`}
            </pre>
          </Banner>
        </div>
      </Card>
    </div>
  );
}
