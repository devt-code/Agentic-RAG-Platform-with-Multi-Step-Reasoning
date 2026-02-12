import React, { useEffect } from 'react';
import { motion } from 'framer-motion';
import {
  MessageSquarePlus,
  MessageSquare,
  Trash2,
  FileText,
  BarChart3,
  Settings,
  Brain,
  Zap,
} from 'lucide-react';
import clsx from 'clsx';
import { formatDistanceToNow } from 'date-fns';
import { useChatStore } from '../hooks/useChat';

interface SidebarProps {
  currentPage: string;
  onNavigate: (page: string) => void;
}

export const Sidebar: React.FC<SidebarProps> = ({ currentPage, onNavigate }) => {
  const {
    conversations,
    currentConversationId,
    loadConversations,
    loadMessages,
    newConversation,
    deleteConversation,
  } = useChatStore();

  useEffect(() => {
    loadConversations();
  }, []);

  const navItems = [
    { id: 'chat', label: 'Chat', icon: MessageSquare },
    { id: 'documents', label: 'Documents', icon: FileText },
    { id: 'evaluation', label: 'Evaluation', icon: BarChart3 },
    { id: 'admin', label: 'Admin', icon: Settings },
  ];

  return (
    <div className="w-72 h-screen bg-surface-800/40 border-r border-surface-700/50 flex flex-col">
      {/* Header */}
      <div className="p-4 border-b border-surface-700/50">
        <div className="flex items-center gap-3">
          <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-primary-500 to-primary-700 flex items-center justify-center">
            <Brain className="w-6 h-6 text-white" />
          </div>
          <div>
            <h1 className="font-semibold text-sm text-white">Advanced RAG</h1>
            <p className="text-[11px] text-gray-500">Agentic Workflows</p>
          </div>
        </div>
      </div>

      {/* Navigation */}
      <div className="p-3">
        <div className="flex gap-1">
          {navItems.map((item) => (
            <button
              key={item.id}
              onClick={() => onNavigate(item.id)}
              className={clsx(
                'flex-1 flex flex-col items-center gap-1 p-2 rounded-xl transition-colors text-[10px]',
                currentPage === item.id
                  ? 'bg-primary-600/20 text-primary-400'
                  : 'text-gray-500 hover:text-gray-300 hover:bg-surface-700/50'
              )}
            >
              <item.icon className="w-4 h-4" />
              {item.label}
            </button>
          ))}
        </div>
      </div>

      {/* New Chat Button */}
      {currentPage === 'chat' && (
        <div className="px-3 mb-2">
          <button
            onClick={newConversation}
            className="w-full btn-primary flex items-center justify-center gap-2 text-sm py-2.5"
          >
            <MessageSquarePlus className="w-4 h-4" />
            New Chat
          </button>
        </div>
      )}

      {/* Conversations List */}
      {currentPage === 'chat' && (
        <div className="flex-1 overflow-y-auto px-3 space-y-1">
          {conversations.map((conv) => (
            <motion.div
              key={conv.id}
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              className={clsx(
                'group flex items-center gap-2 px-3 py-2.5 rounded-xl cursor-pointer transition-colors',
                currentConversationId === conv.id
                  ? 'bg-primary-600/15 text-primary-300 border border-primary-500/20'
                  : 'text-gray-400 hover:bg-surface-700/50 hover:text-gray-300'
              )}
              onClick={() => loadMessages(conv.id)}
            >
              <MessageSquare className="w-4 h-4 flex-shrink-0" />
              <div className="flex-1 min-w-0">
                <p className="text-sm truncate">{conv.title || 'New Chat'}</p>
                <p className="text-[10px] text-gray-600">
                  {formatDistanceToNow(new Date(conv.updated_at), { addSuffix: true })}
                </p>
              </div>
              <button
                onClick={(e) => {
                  e.stopPropagation();
                  deleteConversation(conv.id);
                }}
                className="opacity-0 group-hover:opacity-100 p-1 rounded hover:bg-red-500/20 hover:text-red-400 transition-all"
              >
                <Trash2 className="w-3.5 h-3.5" />
              </button>
            </motion.div>
          ))}
        </div>
      )}

      {/* Footer */}
      <div className="p-3 border-t border-surface-700/50">
        <div className="flex items-center gap-2 text-[11px] text-gray-600">
          <Zap className="w-3 h-3 text-primary-500" />
          <span>Powered by LangChain + pgvector</span>
        </div>
      </div>
    </div>
  );
};
