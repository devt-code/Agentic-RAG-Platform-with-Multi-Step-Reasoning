import { create } from 'zustand';
import { chatApi, ChatRequest, ChatResponse, Conversation, Message } from '../services/api';

interface ChatState {
  conversations: Conversation[];
  currentConversationId: string | null;
  messages: Message[];
  isLoading: boolean;
  error: string | null;

  // Settings
  useAgent: boolean;
  useGraphRag: boolean;
  maxSources: number;

  // Actions
  setUseAgent: (value: boolean) => void;
  setUseGraphRag: (value: boolean) => void;
  setMaxSources: (value: number) => void;
  loadConversations: () => Promise<void>;
  loadMessages: (conversationId: string) => Promise<void>;
  sendMessage: (message: string) => Promise<ChatResponse | null>;
  newConversation: () => void;
  deleteConversation: (id: string) => Promise<void>;
  clearError: () => void;
}

export const useChatStore = create<ChatState>((set, get) => ({
  conversations: [],
  currentConversationId: null,
  messages: [],
  isLoading: false,
  error: null,
  useAgent: true,
  useGraphRag: false,
  maxSources: 5,

  setUseAgent: (value) => set({ useAgent: value }),
  setUseGraphRag: (value) => set({ useGraphRag: value }),
  setMaxSources: (value) => set({ maxSources: value }),

  loadConversations: async () => {
    try {
      const { data } = await chatApi.getConversations();
      set({ conversations: data });
    } catch (error: any) {
      set({ error: error.message });
    }
  },

  loadMessages: async (conversationId: string) => {
    try {
      const { data } = await chatApi.getMessages(conversationId);
      set({ messages: data, currentConversationId: conversationId });
    } catch (error: any) {
      set({ error: error.message });
    }
  },

  sendMessage: async (message: string) => {
    const state = get();
    set({ isLoading: true, error: null });

    // Add user message optimistically
    const userMessage: Message = {
      id: `temp-${Date.now()}`,
      role: 'user',
      content: message,
      sources: [],
      reasoning_steps: [],
      tool_calls: [],
      created_at: new Date().toISOString(),
    };
    set({ messages: [...state.messages, userMessage] });

    try {
      const request: ChatRequest = {
        message,
        conversation_id: state.currentConversationId,
        use_agent: state.useAgent,
        use_graph_rag: state.useGraphRag,
        max_sources: state.maxSources,
      };

      const { data } = await chatApi.send(request);

      // Add assistant message
      const assistantMessage: Message = {
        id: `resp-${Date.now()}`,
        role: 'assistant',
        content: data.message,
        sources: data.sources as any[],
        reasoning_steps: data.reasoning_steps as any[],
        tool_calls: data.tool_calls,
        created_at: new Date().toISOString(),
      };

      set({
        messages: [...get().messages, assistantMessage],
        currentConversationId: data.conversation_id,
        isLoading: false,
      });

      // Refresh conversations list
      get().loadConversations();
      return data;
    } catch (error: any) {
      set({
        isLoading: false,
        error: error.response?.data?.detail || error.message || 'Failed to send message',
      });
      return null;
    }
  },

  newConversation: () => {
    set({ currentConversationId: null, messages: [] });
  },

  deleteConversation: async (id: string) => {
    try {
      await chatApi.deleteConversation(id);
      const state = get();
      set({
        conversations: state.conversations.filter((c) => c.id !== id),
        ...(state.currentConversationId === id
          ? { currentConversationId: null, messages: [] }
          : {}),
      });
    } catch (error: any) {
      set({ error: error.message });
    }
  },

  clearError: () => set({ error: null }),
}));
