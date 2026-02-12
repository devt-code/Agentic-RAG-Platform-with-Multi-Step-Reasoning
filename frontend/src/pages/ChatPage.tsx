import React, { useEffect, useRef } from 'react';
import { Bot, Sparkles, Search, Brain, Wrench, GitBranch } from 'lucide-react';
import { ChatMessage } from '../components/ChatMessage';
import { ChatInput } from '../components/ChatInput';
import { useChatStore } from '../hooks/useChat';

export const ChatPage: React.FC = () => {
  const { messages, isLoading, error, sendMessage, clearError } = useChatStore();
  const messagesEndRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  const features = [
    { icon: Search, label: 'Knowledge Search', desc: 'Search your indexed documents' },
    { icon: Brain, label: 'Multi-step Reasoning', desc: 'Chain of thought for complex queries' },
    { icon: Wrench, label: 'Tool Integration', desc: 'Web search, calculator, code execution' },
    { icon: GitBranch, label: 'Graph RAG', desc: 'Relationship-aware retrieval' },
  ];

  return (
    <div className="flex-1 flex flex-col h-screen">
      {/* Chat Messages Area */}
      <div className="flex-1 overflow-y-auto">
        {messages.length === 0 ? (
          /* Empty State */
          <div className="h-full flex items-center justify-center p-8">
            <div className="text-center max-w-2xl">
              <div className="w-20 h-20 rounded-2xl bg-gradient-to-br from-primary-500/20 to-primary-700/20 border border-primary-500/30 flex items-center justify-center mx-auto mb-6">
                <Bot className="w-10 h-10 text-primary-400" />
              </div>
              <h2 className="text-2xl font-semibold text-white mb-2">Advanced RAG Assistant</h2>
              <p className="text-gray-400 mb-8">
                Ask questions about your documents. I can search, reason, use tools, and self-correct to give you the best answers.
              </p>

              <div className="grid grid-cols-2 gap-3">
                {features.map((f, i) => (
                  <div
                    key={i}
                    className="glass-panel-light p-4 text-left hover:border-primary-500/30 transition-colors cursor-default"
                  >
                    <f.icon className="w-5 h-5 text-primary-400 mb-2" />
                    <h3 className="text-sm font-medium text-gray-200">{f.label}</h3>
                    <p className="text-xs text-gray-500 mt-1">{f.desc}</p>
                  </div>
                ))}
              </div>

              <div className="mt-8 flex flex-wrap justify-center gap-2">
                {[
                  'What is the main topic of my documents?',
                  'Compare the key concepts discussed',
                  'Summarize the findings',
                ].map((q, i) => (
                  <button
                    key={i}
                    onClick={() => sendMessage(q)}
                    className="text-xs glass-panel-light px-4 py-2 hover:border-primary-500/40 hover:text-primary-300 transition-colors text-gray-400"
                  >
                    <Sparkles className="w-3 h-3 inline mr-1.5 text-primary-500" />
                    {q}
                  </button>
                ))}
              </div>
            </div>
          </div>
        ) : (
          /* Messages */
          <div className="max-w-4xl mx-auto py-4">
            {messages.map((msg) => (
              <ChatMessage key={msg.id} message={msg} />
            ))}

            {/* Loading indicator */}
            {isLoading && (
              <div className="flex gap-4 px-4 py-6">
                <div className="w-9 h-9 rounded-xl bg-primary-600/20 border border-primary-500/30 flex items-center justify-center flex-shrink-0">
                  <Bot className="w-5 h-5 text-primary-400" />
                </div>
                <div className="glass-panel-light px-5 py-4">
                  <div className="flex items-center gap-2 text-sm text-gray-400">
                    <div className="flex gap-1">
                      <span className="w-2 h-2 bg-primary-500 rounded-full animate-bounce" style={{ animationDelay: '0ms' }} />
                      <span className="w-2 h-2 bg-primary-500 rounded-full animate-bounce" style={{ animationDelay: '150ms' }} />
                      <span className="w-2 h-2 bg-primary-500 rounded-full animate-bounce" style={{ animationDelay: '300ms' }} />
                    </div>
                    <span>Thinking and searching...</span>
                  </div>
                </div>
              </div>
            )}

            <div ref={messagesEndRef} />
          </div>
        )}
      </div>

      {/* Error Banner */}
      {error && (
        <div className="mx-4 mb-2 bg-red-500/10 border border-red-500/30 rounded-xl px-4 py-2 flex items-center justify-between">
          <span className="text-sm text-red-400">{error}</span>
          <button onClick={clearError} className="text-red-400 hover:text-red-300 text-xs">
            Dismiss
          </button>
        </div>
      )}

      {/* Input Area */}
      <div className="max-w-4xl mx-auto w-full px-4 pb-4">
        <ChatInput onSend={sendMessage} />
      </div>
    </div>
  );
};
