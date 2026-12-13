import React from 'react';
import { Navigate, Route, Routes } from 'react-router-dom';
import DashboardLayout from './layouts/DashboardLayout';
import OverviewPage from './pages/OverviewPage';
import LiveVerificationPage from './pages/LiveVerificationPage';
import EvidencePlaygroundPage from './pages/EvidencePlaygroundPage';
import CalibrationLabPage from './pages/CalibrationLabPage';
import ReliabilityAnalysisPage from './pages/ReliabilityAnalysisPage';
import ModelComparisonPage from './pages/ModelComparisonPage';
import SelectivePredictionPage from './pages/SelectivePredictionPage';
import ExperimentResultsPage from './pages/ExperimentResultsPage';
import PredictionHistoryPage from './pages/PredictionHistoryPage';
import ResearchPaperPage from './pages/ResearchPaperPage';
import AboutProjectPage from './pages/AboutProjectPage';
import SettingsPage from './pages/SettingsPage';
import ModelConsensusPage from './pages/ModelConsensusPage';
import ModelDiagnosticsPage from './pages/ModelDiagnosticsPage';

export default function App() {
  return (
    <Routes>
      <Route element={<DashboardLayout />}>
        <Route path="/" element={<OverviewPage />} />
        <Route path="/verify" element={<LiveVerificationPage />} />
        <Route path="/playground" element={<EvidencePlaygroundPage />} />
        <Route path="/calibration" element={<CalibrationLabPage />} />
        <Route path="/reliability" element={<ReliabilityAnalysisPage />} />
        <Route path="/comparison" element={<ModelComparisonPage />} />
        <Route path="/consensus" element={<ModelConsensusPage />} />
        <Route path="/diagnostics" element={<ModelDiagnosticsPage />} />
        <Route path="/selective" element={<SelectivePredictionPage />} />
        <Route path="/experiments" element={<ExperimentResultsPage />} />
        <Route path="/history" element={<PredictionHistoryPage />} />
        <Route path="/paper" element={<ResearchPaperPage />} />
        <Route path="/about" element={<AboutProjectPage />} />
        <Route path="/settings" element={<SettingsPage />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Route>
    </Routes>
  );
}
