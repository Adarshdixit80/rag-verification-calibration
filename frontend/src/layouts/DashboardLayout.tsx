import React, { useEffect, useState } from 'react';
import { NavLink, Outlet } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import {
  Activity,
  BarChart3,
  BookOpen,
  ChevronLeft,
  ChevronRight,
  Database,
  FlaskConical,
  GitCompareArrows,
  History,
  Info,
  LayoutDashboard,
  Menu,
  Moon,
  Presentation,
  Scale,
  Settings,
  ShieldCheck,
  Sliders,
  Stethoscope,
  Sun,
  Users,
  X,
} from 'lucide-react';
import { api } from '../services/api';
import { cn } from '../utils/format';
import ResearchDemoModal from '../components/ResearchDemoModal';

const NAV_ITEMS = [
  { to: '/', label: 'Overview', icon: LayoutDashboard, end: true },
  { to: '/verify', label: 'Live Verification', icon: ShieldCheck },
  { to: '/playground', label: 'Evidence Playground', icon: FlaskConical },
  { to: '/calibration', label: 'Calibration Lab', icon: Sliders },
  { to: '/reliability', label: 'Reliability Analysis', icon: Activity },
  { to: '/comparison', label: 'Model Comparison', icon: GitCompareArrows },
  { to: '/consensus', label: 'Model Consensus', icon: Users },
  { to: '/diagnostics', label: 'Model Diagnostics', icon: Stethoscope },
  { to: '/selective', label: 'Selective Prediction', icon: Scale },
  { to: '/experiments', label: 'Experiment Results', icon: Database },
  { to: '/history', label: 'Prediction History', icon: History },
  { to: '/paper', label: 'Research Paper', icon: BookOpen },
  { to: '/about', label: 'About Project', icon: Info },
  { to: '/settings', label: 'Settings', icon: Settings },
];

export default function DashboardLayout() {
  const [collapsed, setCollapsed] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);
  const [demoOpen, setDemoOpen] = useState(false);
  const [dark, setDark] = useState(() => localStorage.getItem('verirag_theme') === 'dark');

  useEffect(() => {
    document.documentElement.classList.toggle('dark', dark);
    localStorage.setItem('verirag_theme', dark ? 'dark' : 'light');
  }, [dark]);

  const { data: health, isError: backendDown } = useQuery({
    queryKey: ['health'],
    queryFn: api.health,
    refetchInterval: 30000,
    retry: 1,
  });

  const SidebarContent = (
    <div className="flex h-full flex-col bg-navy-900 text-slate-200 border-r border-navy-800">
      {/* Brand */}
      <div className="flex items-center justify-between px-4 py-4 border-b border-navy-800">
        <div className="flex items-center gap-2.5 overflow-hidden">
          <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-indigo-600 text-white shadow-sm">
            <BarChart3 className="h-4.5 w-4.5" />
          </div>
          {!collapsed && (
            <div className="min-w-0">
              <div className="text-sm font-bold tracking-tight text-white">VeriRAG</div>
              <div className="truncate text-[10px] text-slate-400">RAG Reliability Lab</div>
            </div>
          )}
        </div>
        <button
          onClick={() => setCollapsed((c) => !c)}
          className="hidden lg:inline-flex rounded-md p-1 text-slate-400 hover:bg-navy-800 hover:text-white transition-colors"
          aria-label="Toggle sidebar"
        >
          {collapsed ? <ChevronRight className="h-4 w-4" /> : <ChevronLeft className="h-4 w-4" />}
        </button>
        <button
          onClick={() => setMobileOpen(false)}
          className="lg:hidden rounded-md p-1 text-slate-400 hover:text-white"
          aria-label="Close navigation"
        >
          <X className="h-5 w-5" />
        </button>
      </div>

      {/* Nav links */}
      <nav className="flex-1 overflow-y-auto px-2.5 py-3 space-y-0.5">
        {NAV_ITEMS.map(({ to, label, icon: Icon, end }) => (
          <NavLink
            key={to}
            to={to}
            end={end}
            onClick={() => setMobileOpen(false)}
            title={collapsed ? label : undefined}
            className={({ isActive }) =>
              cn(
                'flex items-center gap-3 rounded-lg px-2.5 py-2 text-[13px] font-medium transition-colors',
                isActive
                  ? 'bg-indigo-600 text-white shadow-sm'
                  : 'text-slate-300 hover:bg-navy-800 hover:text-white',
                collapsed && 'justify-center px-0',
              )
            }
          >
            <Icon className="h-4 w-4 shrink-0" />
            {!collapsed && <span className="truncate">{label}</span>}
          </NavLink>
        ))}
      </nav>

      {/* Status Footer */}
      <div className="border-t border-navy-800 p-3 space-y-2 text-[11px]">
        <div className={cn('flex items-center gap-2', collapsed && 'justify-center')}>
          <span
            className={cn(
              'h-2 w-2 shrink-0 rounded-full',
              backendDown ? 'bg-red-500' : 'bg-emerald-400',
            )}
          />
          {!collapsed && (
            <span className="truncate text-slate-300">
              API: {backendDown ? 'Offline' : 'Connected'}
            </span>
          )}
        </div>
        <div className={cn('flex items-center gap-2', collapsed && 'justify-center')}>
          <span
            className={cn(
              'h-2 w-2 shrink-0 rounded-full',
              health?.model_available ? 'bg-emerald-400' : 'bg-amber-400',
            )}
          />
          {!collapsed && (
            <span className="truncate text-slate-400">
              Model: {health?.model_available ? 'Checkpoint Loaded' : 'Historical Mode'}
            </span>
          )}
        </div>
      </div>
    </div>
  );

  return (
    <div className="flex h-screen overflow-hidden bg-slate-50 dark:bg-slate-950">
      {/* Desktop sidebar */}
      <aside className={cn('hidden lg:block shrink-0 transition-all duration-200', collapsed ? 'w-16' : 'w-60')}>
        {SidebarContent}
      </aside>

      {/* Mobile drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div className="fixed inset-0 bg-slate-900/60" onClick={() => setMobileOpen(false)} />
          <div className="relative z-10 w-64 max-w-[85vw]">{SidebarContent}</div>
        </div>
      )}

      {/* Main area */}
      <div className="flex flex-1 flex-col min-w-0 overflow-hidden">
        <header className="flex h-14 shrink-0 items-center justify-between border-b border-slate-200 bg-white px-4 lg:px-6 dark:border-slate-800 dark:bg-slate-900">
          <div className="flex items-center gap-3 min-w-0">
            <button
              onClick={() => setMobileOpen(true)}
              className="lg:hidden rounded-lg p-1.5 text-slate-500 hover:bg-slate-100 dark:hover:bg-slate-800"
              aria-label="Open navigation"
            >
              <Menu className="h-5 w-5" />
            </button>
            <div className="min-w-0">
              <div className="text-xs font-semibold text-slate-900 dark:text-white truncate">
                Verify the Evidence. Measure the Confidence.
              </div>
              <div className="hidden sm:block text-[11px] text-slate-500 dark:text-slate-400 truncate">
                Calibration and Reliability of RAG Verification Systems under Evidence Perturbations
              </div>
            </div>
          </div>

          <div className="flex items-center gap-2.5">
            <button
              onClick={() => setDemoOpen(true)}
              className="hidden md:inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3 py-1.5 text-[11px] font-semibold text-white hover:bg-indigo-700 transition-colors"
            >
              <Presentation className="h-3.5 w-3.5" /> Start Research Demo
            </button>
            <div
              className={cn(
                'hidden sm:inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] font-medium',
                health?.model_available
                  ? 'border-emerald-200 bg-emerald-50 text-emerald-700 dark:border-emerald-800 dark:bg-emerald-950/60 dark:text-emerald-300'
                  : 'border-amber-200 bg-amber-50 text-amber-700 dark:border-amber-800 dark:bg-amber-950/60 dark:text-amber-300',
              )}
            >
              <span className={cn('h-1.5 w-1.5 rounded-full', health?.model_available ? 'bg-emerald-500' : 'bg-amber-500')} />
              {health?.model_available ? 'Live DeBERTa-v3 Ready' : 'Model Checkpoint Missing'}
            </div>

            <button
              onClick={() => setDark((d) => !d)}
              className="rounded-lg border border-slate-200 p-1.5 text-slate-600 hover:bg-slate-100 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800 transition-colors"
              aria-label="Toggle dark mode"
            >
              {dark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            </button>
          </div>
        </header>

        <main className="flex-1 overflow-y-auto px-4 py-6 lg:px-7">
          <div className="mx-auto max-w-7xl space-y-6">
            <Outlet />
          </div>
        </main>
      </div>
      <ResearchDemoModal open={demoOpen} onClose={() => setDemoOpen(false)} />
    </div>
  );
}
