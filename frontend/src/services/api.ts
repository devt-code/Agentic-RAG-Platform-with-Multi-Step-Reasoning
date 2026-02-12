import axios from 'axios';

const API_BASE = '/api';

const api = axios.create({
  baseURL: API_BASE,
  headers: { 'Content-Type': 'application/json' },
});

// ---------- Chat ----------

export interface ChatRequest {
  message: string;
  conversation_id?: string | null;
  use_agent?: boolean;
  use_graph_rag?: boolean;
  stream?: boolean;
  max_sources?: number;
  temperature?: number;
}

export interface Source {
  chunk_id: string;
  document_title: string;
  content: string;
  score: number;
  metadata: Record<string, any>;
}

export interface ReasoningStep {
  step: number;
  action: string;
  thought: string;
  result?: string;
  confidence?: number;
}

export interface ChatResponse {
  message: string;
  conversation_id: string;
  sources: Source[];
  reasoning_steps: ReasoningStep[];
  tool_calls: Record<string, any>[];
  metadata: Record<string, any>;
}

export interface Conversation {
  id: string;
  title: string | null;
  created_at: string;
  updated_at: string;
  message_count: number;
}

export interface Message {
  id: string;
  role: string;
  content: string;
  sources: any[];
  reasoning_steps: any[];
  tool_calls: any[];
  created_at: string;
}

export const chatApi = {
  send: (data: ChatRequest) =>
    api.post<ChatResponse>('/chat/', data),

  getConversations: (skip = 0, limit = 20) =>
    api.get<Conversation[]>('/chat/conversations', { params: { skip, limit } }),

  getMessages: (conversationId: string) =>
    api.get<Message[]>(`/chat/conversations/${conversationId}/messages`),

  deleteConversation: (id: string) =>
    api.delete(`/chat/conversations/${id}`),
};

// ---------- Documents ----------

export interface DocumentCreate {
  title: string;
  source?: string;
  content: string;
  metadata?: Record<string, any>;
}

export interface DocumentResponse {
  id: string;
  title: string;
  source: string | null;
  content: string;
  metadata: Record<string, any>;
  created_at: string;
  chunk_count: number;
}

export const documentsApi = {
  create: (data: DocumentCreate) =>
    api.post<DocumentResponse>('/documents/', data),

  upload: (file: File, title?: string) => {
    const formData = new FormData();
    formData.append('file', file);
    if (title) formData.append('title', title);
    return api.post<DocumentResponse>('/documents/upload', formData, {
      headers: { 'Content-Type': 'multipart/form-data' },
    });
  },

  list: (skip = 0, limit = 20) =>
    api.get<DocumentResponse[]>('/documents/', { params: { skip, limit } }),

  get: (id: string) =>
    api.get<DocumentResponse>(`/documents/${id}`),

  delete: (id: string) =>
    api.delete(`/documents/${id}`),

  search: (query: string, k = 5, strategy = 'hybrid') =>
    api.post('/documents/search', null, { params: { query, k, strategy } }),

  buildGraph: (id: string) =>
    api.post(`/documents/${id}/build-graph`),
};

// ---------- Evaluation ----------

export interface EvaluationConfig {
  name: string;
  sample_size?: number;
  metrics?: string[];
  use_agent?: boolean;
}

export const evaluationApi = {
  run: (config: EvaluationConfig) =>
    api.post('/evaluation/run', config),

  generateSynthetic: (sampleSize = 20) =>
    api.post('/evaluation/generate-synthetic', null, { params: { sample_size: sampleSize } }),

  listRuns: () =>
    api.get('/evaluation/runs'),

  getRun: (id: string) =>
    api.get(`/evaluation/runs/${id}`),
};

// ---------- Admin ----------

export interface SystemStats {
  total_documents: number;
  total_chunks: number;
  total_entities: number;
  total_relations: number;
  total_conversations: number;
  total_evaluations: number;
}

export const adminApi = {
  getStats: () =>
    api.get<SystemStats>('/admin/stats'),

  health: () =>
    api.get('/admin/health'),

  fineTune: (config: { name: string; epochs?: number; batch_size?: number; sample_size?: number }) =>
    api.post('/admin/fine-tune', config),

  listModels: () =>
    api.get('/admin/fine-tune/models'),

  getGraphStats: () =>
    api.get('/admin/graph/stats'),

  buildGraphAll: () =>
    api.post('/admin/graph/build-all'),
};

export default api;
