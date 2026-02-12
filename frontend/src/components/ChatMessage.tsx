import React, { useState } from 'react';
import ReactMarkdown from 'react-markdown';
import { motion } from 'framer-motion';
import {
  Bot,
  User,
  ChevronDown,
  ChevronUp,
  FileText,
  Brain,
  Wrench,
  Search,
  Globe,
  Calculator,
  Code,
  GitBranch,
  RefreshCw,
} from 'lucide-react';
import clsx from 'clsx';
import type { Message, ReasoningStep, Source } from '../services/api';

interface ChatMessageProps {
  message: Message;
}

const actionIcons: Record<string, React.ReactNode> = {
  search: <Search className="w-3.5 h-3.5" />,
  synthesize: <Brain className="w-3.5 h-3.5" />,
  web_search: <Globe className="w-3.5 h-3.5" />,
  calculate: <Calculator className="w-3.5 h-3.5" />,
  code_execute: <Code className="w-3.5 h-3.5" />,
  decompose: <GitBranch className="w-3.5 h-3.5" />,
  reflect: <RefreshCw className="w-3.5 h-3.5" />,
  graph_query: <GitBranch className="w-3.5 h-3.5" />,
  clarify: <Search className="w-3.5 h-3.5" />,
};

export const ChatMessage: React.FC<ChatMessageProps> = ({ message }) => {
  const [showReasoning, setShowReasoning] = useState(false);
  const [showSources, setShowSources] = useState(false);
  const isUser = message.role === 'user';

  const reasoningSteps = message.reasoning_steps as ReasoningStep[];
  const sources = message.sources as Source[];

  return (
    <motion.div
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.3 }}
      className={clsx('flex gap-4 px-4 py-6', isUser ? 'justify-end' : 'justify-start')}
    >
      {/* Avatar */}
      {!isUser && (
        <div className="flex-shrink-0 w-9 h-9 rounded-xl bg-primary-600/20 border border-primary-500/30 flex items-center justify-center">
          <Bot className="w-5 h-5 text-primary-400" />
        </div>
      )}

      {/* Message Content */}
      <div
        className={clsx(
          'max-w-[75%] rounded-2xl',
          isUser
            ? 'bg-primary-600 text-white px-5 py-3'
            : 'bg-surface-800/60 border border-surface-700/50 px-5 py-4'
        )}
      >
        {/* Reasoning Steps (Assistant only) */}
        {!isUser && reasoningSteps && reasoningSteps.length > 0 && (
          <div className="mb-3">
            <button
              onClick={() => setShowReasoning(!showReasoning)}
              className="flex items-center gap-2 text-xs text-gray-400 hover:text-gray-300 transition-colors mb-1"
            >
              <Brain className="w-3.5 h-3.5" />
              <span>{reasoningSteps.length} reasoning steps</span>
              {showReasoning ? <ChevronUp className="w-3 h-3" /> : <ChevronDown className="w-3 h-3" />}
            </button>

            {showReasoning && (
              <motion.div
                initial={{ height: 0, opacity: 0 }}
                animate={{ height: 'auto', opacity: 1 }}
                exit={{ height: 0, opacity: 0 }}
                className="space-y-2 mt-2 mb-3"
              >
                {reasoningSteps.map((step, i) => (
                  <div
                    key={i}
                    className="flex items-start gap-2 text-xs bg-surface-800/80 rounded-lg px-3 py-2 border border-surface-700/30"
                  >
                    <div className="flex-shrink-0 mt-0.5 text-primary-400">
                      {actionIcons[step.action] || <Wrench className="w-3.5 h-3.5" />}
                    </div>
                    <div>
                      <div className="text-gray-300 font-medium">
                        Step {step.step}: <span className="badge-info text-[10px] ml-1">{step.action}</span>
                      </div>
                      <div className="text-gray-400 mt-0.5">{step.thought}</div>
                      {step.result && (
                        <div className="text-gray-500 mt-1 italic text-[11px]">{step.result}</div>
                      )}
                    </div>
                  </div>
                ))}
              </motion.div>
            )}
          </div>
        )}

        {/* Message Text */}
        <div className={clsx('markdown-content', isUser ? 'text-white' : 'text-gray-200')}>
          <ReactMarkdown>{message.content}</ReactMarkdown>
        </div>

        {/* Sources (Assistant only) */}
        {!isUser && sources && sources.length > 0 && (
          <div className="mt-3 pt-3 border-t border-surface-700/50">
            <button
              onClick={() => setShowSources(!showSources)}
              className="flex items-center gap-2 text-xs text-gray-400 hover:text-gray-300 transition-colors"
            >
              <FileText className="w-3.5 h-3.5" />
              <span>{sources.length} sources</span>
              {showSources ? <ChevronUp className="w-3 h-3" /> : <ChevronDown className="w-3 h-3" />}
            </button>

            {showSources && (
              <motion.div
                initial={{ height: 0, opacity: 0 }}
                animate={{ height: 'auto', opacity: 1 }}
                className="space-y-2 mt-2"
              >
                {sources.map((source, i) => (
                  <div
                    key={i}
                    className="text-xs bg-surface-800/80 rounded-lg px-3 py-2 border border-surface-700/30"
                  >
                    <div className="flex items-center justify-between mb-1">
                      <span className="text-primary-400 font-medium">
                        [{i + 1}] {source.document_title}
                      </span>
                      <span className="badge-success text-[10px]">
                        {(source.score * 100).toFixed(0)}% match
                      </span>
                    </div>
                    <p className="text-gray-400 line-clamp-3">{source.content}</p>
                  </div>
                ))}
              </motion.div>
            )}
          </div>
        )}
      </div>

      {/* User Avatar */}
      {isUser && (
        <div className="flex-shrink-0 w-9 h-9 rounded-xl bg-primary-600 flex items-center justify-center">
          <User className="w-5 h-5 text-white" />
        </div>
      )}
    </motion.div>
  );
};
