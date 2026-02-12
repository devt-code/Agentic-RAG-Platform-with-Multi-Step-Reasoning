import React, { useEffect, useState } from 'react';
import {
  BarChart3,
  Play,
  Loader2,
  CheckCircle,
  XCircle,
  Clock,
  Target,
  Brain,
  Shield,
  TrendingUp,
} from 'lucide-react';
import { motion } from 'framer-motion';
import { evaluationApi } from '../services/api';

interface EvalRun {
  id: string;
  name: string;
  status: string;
  config: any;
  results: any;
  created_at: string;
  completed_at: string | null;
}

export const EvaluationPage: React.FC = () => {
  const [runs, setRuns] = useState<EvalRun[]>([]);
  const [loading, setLoading] = useState(true);
  const [running, setRunning] = useState(false);
  const [evalName, setEvalName] = useState('');
  const [sampleSize, setSampleSize] = useState(20);
  const [selectedRun, setSelectedRun] = useState<EvalRun | null>(null);

  useEffect(() => {
    loadRuns();
  }, []);

  const loadRuns = async () => {
    try {
      const { data } = await evaluationApi.listRuns();
      setRuns(data);
    } catch (error) {
      console.error('Failed to load runs:', error);
    } finally {
      setLoading(false);
    }
  };

  const startEvaluation = async () => {
    if (!evalName.trim()) return;
    setRunning(true);
    try {
      const { data } = await evaluationApi.run({
        name: evalName,
        sample_size: sampleSize,
      });
      await loadRuns();
      setEvalName('');
    } catch (error: any) {
      alert(error.response?.data?.detail || 'Evaluation failed');
    } finally {
      setRunning(false);
    }
  };

  const metricCards = [
    { key: 'faithfulness_mean', label: 'Faithfulness', icon: Shield, color: 'text-emerald-400' },
    { key: 'answer_relevancy_mean', label: 'Relevancy', icon: Target, color: 'text-sky-400' },
    { key: 'correctness_mean', label: 'Correctness', icon: CheckCircle, color: 'text-purple-400' },
    { key: 'context_precision_mean', label: 'Precision', icon: TrendingUp, color: 'text-amber-400' },
  ];

  return (
    <div className="flex-1 h-screen overflow-y-auto p-6">
      <div className="max-w-5xl mx-auto">
        {/* Header */}
        <div className="mb-6">
          <h1 className="text-2xl font-semibold text-white">Evaluation Dashboard</h1>
          <p className="text-sm text-gray-400 mt-1">
            Measure RAG pipeline quality with automated evaluation
          </p>
        </div>

        {/* Run New Evaluation */}
        <div className="glass-panel p-6 mb-6">
          <h2 className="text-lg font-medium text-white mb-4 flex items-center gap-2">
            <Brain className="w-5 h-5 text-primary-400" />
            Run Evaluation
          </h2>
          <div className="flex gap-3 items-end">
            <div className="flex-1">
              <label className="text-xs text-gray-400 mb-1 block">Evaluation Name</label>
              <input
                type="text"
                value={evalName}
                onChange={(e) => setEvalName(e.target.value)}
                placeholder="e.g., baseline_v1"
                className="input-field w-full"
              />
            </div>
            <div>
              <label className="text-xs text-gray-400 mb-1 block">Sample Size</label>
              <select
                value={sampleSize}
                onChange={(e) => setSampleSize(Number(e.target.value))}
                className="input-field"
              >
                {[10, 20, 50, 100].map((n) => (
                  <option key={n} value={n}>{n} samples</option>
                ))}
              </select>
            </div>
            <button
              onClick={startEvaluation}
              disabled={running || !evalName.trim()}
              className="btn-primary flex items-center gap-2"
            >
              {running ? <Loader2 className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4" />}
              {running ? 'Running...' : 'Start'}
            </button>
          </div>
        </div>

        {/* Selected Run Details */}
        {selectedRun && selectedRun.results?.summary && (
          <motion.div
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            className="glass-panel p-6 mb-6"
          >
            <div className="flex items-center justify-between mb-4">
              <h2 className="text-lg font-medium text-white">{selectedRun.name}</h2>
              <span className={`badge ${selectedRun.status === 'completed' ? 'badge-success' : 'badge-warning'}`}>
                {selectedRun.status}
              </span>
            </div>

            {/* Metric Cards */}
            <div className="grid grid-cols-2 md:grid-cols-4 gap-3 mb-6">
              {metricCards.map((metric) => {
                const value = selectedRun.results?.summary?.[metric.key];
                return (
                  <div key={metric.key} className="glass-panel-light p-4 text-center">
                    <metric.icon className={`w-6 h-6 ${metric.color} mx-auto mb-2`} />
                    <div className="text-2xl font-semibold text-white">
                      {value !== undefined ? `${(value * 100).toFixed(0)}%` : 'N/A'}
                    </div>
                    <div className="text-xs text-gray-400 mt-1">{metric.label}</div>
                  </div>
                );
              })}
            </div>

            {/* Summary Stats */}
            <div className="grid grid-cols-3 gap-3">
              <div className="glass-panel-light p-3 text-center">
                <div className="text-lg font-medium text-white">
                  {selectedRun.results?.total_samples || 0}
                </div>
                <div className="text-xs text-gray-400">Total Samples</div>
              </div>
              <div className="glass-panel-light p-3 text-center">
                <div className="text-lg font-medium text-emerald-400">
                  {selectedRun.results?.successful_evaluations || 0}
                </div>
                <div className="text-xs text-gray-400">Successful</div>
              </div>
              <div className="glass-panel-light p-3 text-center">
                <div className="text-lg font-medium text-white">
                  {selectedRun.results?.avg_latency_ms
                    ? `${Math.round(selectedRun.results.avg_latency_ms)}ms`
                    : 'N/A'}
                </div>
                <div className="text-xs text-gray-400">Avg Latency</div>
              </div>
            </div>
          </motion.div>
        )}

        {/* Evaluation Runs List */}
        <div className="glass-panel p-6">
          <h2 className="text-lg font-medium text-white mb-4 flex items-center gap-2">
            <BarChart3 className="w-5 h-5 text-primary-400" />
            Evaluation History
          </h2>

          {loading ? (
            <div className="flex items-center justify-center py-10">
              <Loader2 className="w-6 h-6 animate-spin text-primary-500" />
            </div>
          ) : runs.length === 0 ? (
            <div className="text-center py-10 text-gray-500">
              <BarChart3 className="w-12 h-12 mx-auto mb-3 text-gray-700" />
              <p>No evaluation runs yet</p>
              <p className="text-xs mt-1">Run an evaluation to measure your RAG quality</p>
            </div>
          ) : (
            <div className="space-y-2">
              {runs.map((run) => (
                <motion.div
                  key={run.id}
                  layout
                  className="glass-panel-light p-4 cursor-pointer hover:border-primary-500/30 transition-colors"
                  onClick={() => setSelectedRun(run)}
                >
                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-3">
                      {run.status === 'completed' ? (
                        <CheckCircle className="w-5 h-5 text-emerald-400" />
                      ) : run.status === 'running' ? (
                        <Loader2 className="w-5 h-5 animate-spin text-amber-400" />
                      ) : (
                        <XCircle className="w-5 h-5 text-red-400" />
                      )}
                      <div>
                        <h3 className="text-sm font-medium text-white">{run.name}</h3>
                        <p className="text-[11px] text-gray-500 flex items-center gap-1">
                          <Clock className="w-3 h-3" />
                          {new Date(run.created_at).toLocaleDateString()}
                        </p>
                      </div>
                    </div>
                    <div className="text-right">
                      {run.results?.summary?.faithfulness_mean !== undefined && (
                        <span className="text-sm text-emerald-400">
                          {(run.results.summary.faithfulness_mean * 100).toFixed(0)}% faithful
                        </span>
                      )}
                    </div>
                  </div>
                </motion.div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
