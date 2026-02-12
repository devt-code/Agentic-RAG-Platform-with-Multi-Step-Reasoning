import React, { useEffect, useState } from 'react';
import {
  FileText,
  Upload,
  Plus,
  Trash2,
  GitBranch,
  Search,
  Loader2,
  X,
  FileUp,
} from 'lucide-react';
import { motion, AnimatePresence } from 'framer-motion';
import { formatDistanceToNow } from 'date-fns';
import { documentsApi, DocumentResponse } from '../services/api';

export const DocumentsPage: React.FC = () => {
  const [documents, setDocuments] = useState<DocumentResponse[]>([]);
  const [loading, setLoading] = useState(true);
  const [showUpload, setShowUpload] = useState(false);
  const [showAddText, setShowAddText] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [searchQuery, setSearchQuery] = useState('');
  const [searchResults, setSearchResults] = useState<any[]>([]);
  const [searching, setSearching] = useState(false);

  // Text document form
  const [textTitle, setTextTitle] = useState('');
  const [textContent, setTextContent] = useState('');

  useEffect(() => {
    loadDocuments();
  }, []);

  const loadDocuments = async () => {
    try {
      const { data } = await documentsApi.list();
      setDocuments(data);
    } catch (error) {
      console.error('Failed to load documents:', error);
    } finally {
      setLoading(false);
    }
  };

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    setUploading(true);
    try {
      await documentsApi.upload(file);
      await loadDocuments();
      setShowUpload(false);
    } catch (error: any) {
      alert(error.response?.data?.detail || 'Upload failed');
    } finally {
      setUploading(false);
    }
  };

  const handleAddText = async () => {
    if (!textTitle.trim() || !textContent.trim()) return;

    setUploading(true);
    try {
      await documentsApi.create({ title: textTitle, content: textContent });
      await loadDocuments();
      setShowAddText(false);
      setTextTitle('');
      setTextContent('');
    } catch (error: any) {
      alert(error.response?.data?.detail || 'Failed to add document');
    } finally {
      setUploading(false);
    }
  };

  const handleDelete = async (id: string) => {
    if (!confirm('Delete this document and all its chunks?')) return;
    try {
      await documentsApi.delete(id);
      setDocuments((prev) => prev.filter((d) => d.id !== id));
    } catch (error) {
      console.error('Delete failed:', error);
    }
  };

  const handleBuildGraph = async (id: string) => {
    try {
      const { data } = await documentsApi.buildGraph(id);
      alert(`Graph built: ${data.entities_created} entities, ${data.relations_created} relations`);
    } catch (error: any) {
      alert(error.response?.data?.detail || 'Failed to build graph');
    }
  };

  const handleSearch = async () => {
    if (!searchQuery.trim()) return;
    setSearching(true);
    try {
      const { data } = await documentsApi.search(searchQuery);
      setSearchResults(data);
    } catch (error) {
      console.error('Search failed:', error);
    } finally {
      setSearching(false);
    }
  };

  return (
    <div className="flex-1 h-screen overflow-y-auto p-6">
      <div className="max-w-5xl mx-auto">
        {/* Header */}
        <div className="flex items-center justify-between mb-6">
          <div>
            <h1 className="text-2xl font-semibold text-white">Knowledge Base</h1>
            <p className="text-sm text-gray-400 mt-1">
              {documents.length} documents indexed
            </p>
          </div>
          <div className="flex gap-2">
            <button onClick={() => setShowAddText(true)} className="btn-secondary flex items-center gap-2 text-sm">
              <Plus className="w-4 h-4" /> Add Text
            </button>
            <button onClick={() => setShowUpload(true)} className="btn-primary flex items-center gap-2 text-sm">
              <Upload className="w-4 h-4" /> Upload File
            </button>
          </div>
        </div>

        {/* Search */}
        <div className="glass-panel p-4 mb-6">
          <div className="flex gap-2">
            <input
              type="text"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              onKeyDown={(e) => e.key === 'Enter' && handleSearch()}
              placeholder="Search knowledge base..."
              className="input-field flex-1"
            />
            <button onClick={handleSearch} disabled={searching} className="btn-primary flex items-center gap-2">
              {searching ? <Loader2 className="w-4 h-4 animate-spin" /> : <Search className="w-4 h-4" />}
              Search
            </button>
          </div>

          {searchResults.length > 0 && (
            <div className="mt-4 space-y-2">
              <h3 className="text-sm font-medium text-gray-300">Search Results</h3>
              {searchResults.map((result: any, i: number) => (
                <div key={i} className="glass-panel-light p-3">
                  <div className="flex items-center justify-between mb-1">
                    <span className="text-xs badge-success">{(result.score * 100).toFixed(0)}% match</span>
                  </div>
                  <p className="text-sm text-gray-300 line-clamp-3">{result.content}</p>
                </div>
              ))}
            </div>
          )}
        </div>

        {/* Documents Grid */}
        {loading ? (
          <div className="flex items-center justify-center py-20">
            <Loader2 className="w-8 h-8 animate-spin text-primary-500" />
          </div>
        ) : documents.length === 0 ? (
          <div className="text-center py-20">
            <FileText className="w-16 h-16 text-gray-700 mx-auto mb-4" />
            <h3 className="text-lg text-gray-400">No documents yet</h3>
            <p className="text-sm text-gray-600 mt-1">Upload files or add text to build your knowledge base</p>
          </div>
        ) : (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {documents.map((doc) => (
              <motion.div
                key={doc.id}
                layout
                initial={{ opacity: 0, scale: 0.95 }}
                animate={{ opacity: 1, scale: 1 }}
                className="glass-panel p-5 hover:border-primary-500/30 transition-colors"
              >
                <div className="flex items-start justify-between mb-3">
                  <div className="flex items-center gap-3">
                    <div className="w-10 h-10 rounded-xl bg-primary-600/20 flex items-center justify-center">
                      <FileText className="w-5 h-5 text-primary-400" />
                    </div>
                    <div>
                      <h3 className="font-medium text-white text-sm">{doc.title}</h3>
                      <p className="text-[11px] text-gray-500">
                        {formatDistanceToNow(new Date(doc.created_at), { addSuffix: true })}
                      </p>
                    </div>
                  </div>
                </div>

                <p className="text-xs text-gray-400 line-clamp-3 mb-3">{doc.content}</p>

                <div className="flex items-center justify-between">
                  <div className="flex gap-2">
                    <span className="badge-primary text-[10px]">{doc.chunk_count} chunks</span>
                    {doc.source && <span className="badge-info text-[10px]">{doc.source}</span>}
                  </div>
                  <div className="flex gap-1">
                    <button
                      onClick={() => handleBuildGraph(doc.id)}
                      className="p-1.5 rounded-lg text-gray-500 hover:text-primary-400 hover:bg-primary-600/10 transition-colors"
                      title="Build Knowledge Graph"
                    >
                      <GitBranch className="w-4 h-4" />
                    </button>
                    <button
                      onClick={() => handleDelete(doc.id)}
                      className="p-1.5 rounded-lg text-gray-500 hover:text-red-400 hover:bg-red-500/10 transition-colors"
                      title="Delete"
                    >
                      <Trash2 className="w-4 h-4" />
                    </button>
                  </div>
                </div>
              </motion.div>
            ))}
          </div>
        )}

        {/* Upload Modal */}
        <AnimatePresence>
          {showUpload && (
            <motion.div
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              className="fixed inset-0 z-50 bg-black/60 flex items-center justify-center p-4"
              onClick={() => setShowUpload(false)}
            >
              <motion.div
                initial={{ scale: 0.95 }}
                animate={{ scale: 1 }}
                exit={{ scale: 0.95 }}
                className="glass-panel p-8 max-w-md w-full"
                onClick={(e) => e.stopPropagation()}
              >
                <div className="flex items-center justify-between mb-6">
                  <h2 className="text-lg font-semibold text-white">Upload Document</h2>
                  <button onClick={() => setShowUpload(false)} className="text-gray-500 hover:text-gray-300">
                    <X className="w-5 h-5" />
                  </button>
                </div>

                <label className="flex flex-col items-center justify-center w-full h-48 border-2 border-dashed border-surface-700 rounded-xl cursor-pointer hover:border-primary-500/50 transition-colors">
                  {uploading ? (
                    <Loader2 className="w-10 h-10 animate-spin text-primary-500" />
                  ) : (
                    <>
                      <FileUp className="w-10 h-10 text-gray-500 mb-3" />
                      <p className="text-sm text-gray-400">Click to upload or drag & drop</p>
                      <p className="text-xs text-gray-600 mt-1">PDF, DOCX, TXT, HTML, MD</p>
                    </>
                  )}
                  <input type="file" className="hidden" onChange={handleFileUpload} accept=".pdf,.docx,.txt,.html,.htm,.md,.csv" />
                </label>
              </motion.div>
            </motion.div>
          )}
        </AnimatePresence>

        {/* Add Text Modal */}
        <AnimatePresence>
          {showAddText && (
            <motion.div
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              className="fixed inset-0 z-50 bg-black/60 flex items-center justify-center p-4"
              onClick={() => setShowAddText(false)}
            >
              <motion.div
                initial={{ scale: 0.95 }}
                animate={{ scale: 1 }}
                exit={{ scale: 0.95 }}
                className="glass-panel p-8 max-w-2xl w-full"
                onClick={(e) => e.stopPropagation()}
              >
                <div className="flex items-center justify-between mb-6">
                  <h2 className="text-lg font-semibold text-white">Add Text Document</h2>
                  <button onClick={() => setShowAddText(false)} className="text-gray-500 hover:text-gray-300">
                    <X className="w-5 h-5" />
                  </button>
                </div>

                <input
                  type="text"
                  value={textTitle}
                  onChange={(e) => setTextTitle(e.target.value)}
                  placeholder="Document title"
                  className="input-field w-full mb-4"
                />

                <textarea
                  value={textContent}
                  onChange={(e) => setTextContent(e.target.value)}
                  placeholder="Paste or type document content..."
                  rows={12}
                  className="input-field w-full mb-4 resize-none"
                />

                <div className="flex justify-end gap-2">
                  <button onClick={() => setShowAddText(false)} className="btn-secondary">Cancel</button>
                  <button
                    onClick={handleAddText}
                    disabled={!textTitle.trim() || !textContent.trim() || uploading}
                    className="btn-primary flex items-center gap-2"
                  >
                    {uploading ? <Loader2 className="w-4 h-4 animate-spin" /> : <Plus className="w-4 h-4" />}
                    Add Document
                  </button>
                </div>
              </motion.div>
            </motion.div>
          )}
        </AnimatePresence>
      </div>
    </div>
  );
};
