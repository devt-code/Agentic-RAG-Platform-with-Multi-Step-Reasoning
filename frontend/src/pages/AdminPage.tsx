import React, { useEffect, useState } from 'react';
import {
  Settings,
  Database,
  GitBranch,
  Cpu,
  Loader2,
  Activity,
  Layers,
  MessageSquare,
  FileText,
  BarChart3,
  Zap,
} from 'lucide-react';
import { motion } from 'framer-motion';
import { adminApi, SystemStats } from '../services/api';

export const AdminPage: React.FC = () => {
  const [stats, setStats] = useState<SystemStats | null>(null);
  const [health, setHealth] = useState<any>(null);
  const [graphStats, setGraphStats] = useState<any>(null);
  const [models, setModels] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);
  const [finetuning, setFinetuning] = useState(false);
  const [buildingGraph, setBuildingGraph] = useState(false);

  // Fine-tune form
  const [ftName, setFtName] = useState('');
  const [ftEpochs, setFtEpochs] = useState(3);
  const [ftSamples, setFtSamples] = useState(500);

  useEffect(() => {
    loadData();
  }, []);

  const loadData = async () => {
    try {
      const [statsRes, healthRes, graphRes, modelsRes] = await Promise.allSettled([
        adminApi.getStats(),
        adminApi.health(),
        adminApi.getGraphStats(),
        adminApi.listModels(),
      ]);

      if (statsRes.status === 'fulfilled') setStats(statsRes.value.data);
      if (healthRes.status === 'fulfilled') setHealth(healthRes.value.data);
      if (graphRes.status === 'fulfilled') setGraphStats(graphRes.value.data);
      if (modelsRes.status === 'fulfilled') setModels(modelsRes.value.data);
    } catch (error) {
      console.error('Failed to load admin data:', error);
    } finally {
      setLoading(false);
    }
  };

  const handleFineTune = async () => {
    if (!ftName.trim()) return;
    setFinetuning(true);
    try {
      const { data } = await adminApi.fineTune({
        name: ftName,
        epochs: ftEpochs,
        sample_size: ftSamples,
      });
      alert(`Fine-tuning complete! Model saved to: ${data.model_path}`);
      setFtName('');
      const modelsRes = await adminApi.listModels();
      setModels(modelsRes.data);
    } catch (error: any) {
      alert(error.response?.data?.detail || 'Fine-tuning failed');
    } finally {
      setFinetuning(false);
    }
  };

  const handleBuildGraphAll = async () => {
    setBuildingGraph(true);
    try {
      const { data } = await adminApi.buildGraphAll();
      alert(`Graph built: ${data.entities_created} entities, ${data.relations_created} relations`);
      loadData();
    } catch (error: any) {
      alert(error.response?.data?.detail || 'Failed to build graph');
    } finally {
      setBuildingGraph(false);
    }
  };

  const statCards = stats
    ? [
        { label: 'Documents', value: stats.total_documents, icon: FileText, color: 'text-primary-400' },
        { label: 'Chunks', value: stats.total_chunks, icon: Layers, color: 'text-sky-400' },
        { label: 'Entities', value: stats.total_entities, icon: GitBranch, color: 'text-emerald-400' },
        { label: 'Relations', value: stats.total_relations, icon: GitBranch, color: 'text-amber-400' },
        { label: 'Conversations', value: stats.total_conversations, icon: MessageSquare, color: 'text-purple-400' },
        { label: 'Evaluations', value: stats.total_evaluations, icon: BarChart3, color: 'text-pink-400' },
      ]
    : [];

  if (loading) {
    return (
      <div className="flex-1 flex items-center justify-center">
        <Loader2 className="w-8 h-8 animate-spin text-primary-500" />
      </div>
    );
  }

  return (
    <div className="flex-1 h-screen overflow-y-auto p-6">
      <div className="max-w-5xl mx-auto">
        {/* Header */}
        <div className="mb-6">
          <h1 className="text-2xl font-semibold text-white flex items-center gap-2">
            <Settings className="w-6 h-6 text-primary-400" />
            System Administration
          </h1>
          <p className="text-sm text-gray-400 mt-1">Manage your RAG system, fine-tune embeddings, and monitor health</p>
        </div>

        {/* Health Status */}
        {health && (
          <div className="glass-panel p-4 mb-6 flex items-center gap-3">
            <Activity className={`w-5 h-5 ${health.status === 'ok' ? 'text-emerald-400' : 'text-amber-400'}`} />
            <span className="text-sm text-gray-300">
              System: <span className={health.status === 'ok' ? 'text-emerald-400' : 'text-amber-400'}>{health.status}</span>
            </span>
            <span className="text-sm text-gray-500 ml-4">
              Database: <span className={health.database === 'healthy' ? 'text-emerald-400' : 'text-red-400'}>{health.database}</span>
            </span>
          </div>
        )}

        {/* Stats Grid */}
        <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-3 mb-6">
          {statCards.map((stat, i) => (
            <motion.div
              key={stat.label}
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ delay: i * 0.05 }}
              className="glass-panel p-4 text-center"
            >
              <stat.icon className={`w-5 h-5 ${stat.color} mx-auto mb-2`} />
              <div className="text-xl font-semibold text-white">{stat.value.toLocaleString()}</div>
              <div className="text-[11px] text-gray-500">{stat.label}</div>
            </motion.div>
          ))}
        </div>

        <div className="grid md:grid-cols-2 gap-6">
          {/* Knowledge Graph */}
          <div className="glass-panel p-6">
            <h2 className="text-lg font-medium text-white mb-4 flex items-center gap-2">
              <GitBranch className="w-5 h-5 text-emerald-400" />
              Knowledge Graph
            </h2>

            {graphStats && (
              <div className="grid grid-cols-2 gap-3 mb-4">
                <div className="glass-panel-light p-3 text-center">
                  <div className="text-lg font-medium text-white">{graphStats.total_entities}</div>
                  <div className="text-xs text-gray-400">Entities</div>
                </div>
                <div className="glass-panel-light p-3 text-center">
                  <div className="text-lg font-medium text-white">{graphStats.total_relations}</div>
                  <div className="text-xs text-gray-400">Relations</div>
                </div>
              </div>
            )}

            <button
              onClick={handleBuildGraphAll}
              disabled={buildingGraph}
              className="w-full btn-secondary flex items-center justify-center gap-2"
            >
              {buildingGraph ? (
                <Loader2 className="w-4 h-4 animate-spin" />
              ) : (
                <GitBranch className="w-4 h-4" />
              )}
              {buildingGraph ? 'Building...' : 'Build Graph from All Documents'}
            </button>
          </div>

          {/* Fine-tuning */}
          <div className="glass-panel p-6">
            <h2 className="text-lg font-medium text-white mb-4 flex items-center gap-2">
              <Cpu className="w-5 h-5 text-purple-400" />
              Fine-tune Embeddings
            </h2>

            <div className="space-y-3 mb-4">
              <input
                type="text"
                value={ftName}
                onChange={(e) => setFtName(e.target.value)}
                placeholder="Model name (e.g., domain_v1)"
                className="input-field w-full"
              />
              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="text-xs text-gray-400 mb-1 block">Epochs</label>
                  <select
                    value={ftEpochs}
                    onChange={(e) => setFtEpochs(Number(e.target.value))}
                    className="input-field w-full"
                  >
                    {[1, 2, 3, 5, 10].map((n) => (
                      <option key={n} value={n}>{n}</option>
                    ))}
                  </select>
                </div>
                <div>
                  <label className="text-xs text-gray-400 mb-1 block">Training Samples</label>
                  <select
                    value={ftSamples}
                    onChange={(e) => setFtSamples(Number(e.target.value))}
                    className="input-field w-full"
                  >
                    {[100, 500, 1000, 5000].map((n) => (
                      <option key={n} value={n}>{n}</option>
                    ))}
                  </select>
                </div>
              </div>
            </div>

            <button
              onClick={handleFineTune}
              disabled={finetuning || !ftName.trim()}
              className="w-full btn-primary flex items-center justify-center gap-2"
            >
              {finetuning ? (
                <Loader2 className="w-4 h-4 animate-spin" />
              ) : (
                <Zap className="w-4 h-4" />
              )}
              {finetuning ? 'Training...' : 'Start Fine-tuning'}
            </button>

            {/* Trained Models */}
            {models.length > 0 && (
              <div className="mt-4">
                <h3 className="text-sm font-medium text-gray-300 mb-2">Trained Models</h3>
                <div className="space-y-2">
                  {models.map((model, i) => (
                    <div key={i} className="glass-panel-light p-3 text-xs">
                      <div className="flex items-center justify-between">
                        <span className="text-gray-200">{model.base_model?.split('/').pop()}</span>
                        <span className="badge-success">{model.training_samples} samples</span>
                      </div>
                      <div className="text-gray-500 mt-1">
                        {model.epochs} epochs | {model.timestamp}
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
