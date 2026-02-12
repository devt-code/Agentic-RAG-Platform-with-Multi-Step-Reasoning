import React, { useState, useRef, useEffect } from 'react';
import { Send, Loader2, Paperclip, Settings2 } from 'lucide-react';
import clsx from 'clsx';
import { useChatStore } from '../hooks/useChat';

interface ChatInputProps {
  onSend: (message: string) => void;
  disabled?: boolean;
}

export const ChatInput: React.FC<ChatInputProps> = ({ onSend, disabled }) => {
  const [input, setInput] = useState('');
  const [showSettings, setShowSettings] = useState(false);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const { isLoading, useAgent, useGraphRag, maxSources, setUseAgent, setUseGraphRag, setMaxSources } =
    useChatStore();

  useEffect(() => {
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto';
      textareaRef.current.style.height = `${Math.min(textareaRef.current.scrollHeight, 200)}px`;
    }
  }, [input]);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (input.trim() && !disabled && !isLoading) {
      onSend(input.trim());
      setInput('');
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSubmit(e);
    }
  };

  return (
    <div className="relative">
      {/* Settings Popover */}
      {showSettings && (
        <div className="absolute bottom-full mb-2 left-0 right-0 glass-panel p-4 animate-slide-up">
          <h4 className="text-sm font-medium text-gray-300 mb-3">Chat Settings</h4>
          <div className="space-y-3">
            <label className="flex items-center justify-between">
              <span className="text-sm text-gray-400">Agentic Mode</span>
              <button
                onClick={() => setUseAgent(!useAgent)}
                className={clsx(
                  'w-10 h-5 rounded-full transition-colors relative',
                  useAgent ? 'bg-primary-600' : 'bg-surface-700'
                )}
              >
                <span
                  className={clsx(
                    'absolute top-0.5 w-4 h-4 rounded-full bg-white transition-transform',
                    useAgent ? 'translate-x-5' : 'translate-x-0.5'
                  )}
                />
              </button>
            </label>
            <label className="flex items-center justify-between">
              <span className="text-sm text-gray-400">Graph RAG</span>
              <button
                onClick={() => setUseGraphRag(!useGraphRag)}
                className={clsx(
                  'w-10 h-5 rounded-full transition-colors relative',
                  useGraphRag ? 'bg-primary-600' : 'bg-surface-700'
                )}
              >
                <span
                  className={clsx(
                    'absolute top-0.5 w-4 h-4 rounded-full bg-white transition-transform',
                    useGraphRag ? 'translate-x-5' : 'translate-x-0.5'
                  )}
                />
              </button>
            </label>
            <label className="flex items-center justify-between">
              <span className="text-sm text-gray-400">Max Sources</span>
              <select
                value={maxSources}
                onChange={(e) => setMaxSources(Number(e.target.value))}
                className="bg-surface-800 border border-surface-700 rounded-lg px-2 py-1 text-sm text-gray-300"
              >
                {[3, 5, 7, 10].map((n) => (
                  <option key={n} value={n}>{n}</option>
                ))}
              </select>
            </label>
          </div>
        </div>
      )}

      {/* Input Form */}
      <form onSubmit={handleSubmit} className="glass-panel p-3">
        <div className="flex items-end gap-2">
          <button
            type="button"
            onClick={() => setShowSettings(!showSettings)}
            className={clsx(
              'p-2.5 rounded-xl transition-colors flex-shrink-0',
              showSettings
                ? 'bg-primary-600/20 text-primary-400'
                : 'text-gray-500 hover:text-gray-300 hover:bg-surface-700'
            )}
          >
            <Settings2 className="w-5 h-5" />
          </button>

          <textarea
            ref={textareaRef}
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="Ask anything about your documents..."
            rows={1}
            className="flex-1 bg-transparent resize-none text-gray-100 placeholder-gray-500 focus:outline-none py-2.5 max-h-[200px]"
            disabled={disabled || isLoading}
          />

          <button
            type="submit"
            disabled={!input.trim() || isLoading || disabled}
            className={clsx(
              'p-2.5 rounded-xl transition-all flex-shrink-0',
              input.trim() && !isLoading
                ? 'bg-primary-600 text-white hover:bg-primary-500 active:scale-95'
                : 'text-gray-600 cursor-not-allowed'
            )}
          >
            {isLoading ? (
              <Loader2 className="w-5 h-5 animate-spin" />
            ) : (
              <Send className="w-5 h-5" />
            )}
          </button>
        </div>

        {/* Active features indicator */}
        <div className="flex gap-2 mt-2 ml-12">
          {useAgent && <span className="badge-primary text-[10px]">Agent</span>}
          {useGraphRag && <span className="badge-info text-[10px]">Graph RAG</span>}
          <span className="badge-success text-[10px]">{maxSources} sources</span>
        </div>
      </form>
    </div>
  );
};
