import React from 'react';
import { Sliders, RotateCcw } from 'lucide-react';
import type { ChatSettings } from '../types/chat';

interface SettingsPanelProps {
  isOpen: boolean;
  settings: ChatSettings;
  onUpdateSettings: (partial: Partial<ChatSettings>) => void;
}

export const SettingsPanel: React.FC<SettingsPanelProps> = ({
  isOpen,
  settings,
  onUpdateSettings,
}) => {
  if (!isOpen) {
    return null;
  }

  const handleReset = () => {
    onUpdateSettings({
      systemPrompt: 'You are a helpful, accurate AI assistant.',
      model: '',
      temperature: 0.7,
      maxTokens: 1024,
    });
  };

  return (
    <div
      data-testid="settings-panel"
      className="border-b border-slate-800 bg-slate-900/95 px-4 py-4 transition-all"
    >
      <div className="max-w-6xl mx-auto space-y-4">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2 text-sm font-semibold text-slate-200">
            <Sliders className="w-4 h-4 text-indigo-400" />
            <span>Inference Settings</span>
          </div>
          <button
            type="button"
            onClick={handleReset}
            className="text-xs text-slate-400 hover:text-slate-200 inline-flex items-center gap-1 transition-colors"
          >
            <RotateCcw className="w-3 h-3" />
            <span>Reset to Defaults</span>
          </button>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs">
          {/* System Prompt */}
          <div className="md:col-span-2 space-y-1">
            <label
              htmlFor="system-prompt-input"
              className="block font-medium text-slate-300"
            >
              System Prompt
            </label>
            <textarea
              id="system-prompt-input"
              rows={2}
              value={settings.systemPrompt}
              onChange={(e) => onUpdateSettings({ systemPrompt: e.target.value })}
              className="w-full rounded-md bg-slate-950 border border-slate-800 px-3 py-2 text-slate-200 placeholder-slate-500 focus:outline-none focus:border-indigo-500 font-mono text-xs leading-relaxed"
              placeholder="Instructions provided to guide the assistant..."
            />
          </div>

          {/* Model Override */}
          <div className="space-y-1">
            <label
              htmlFor="model-override-input"
              className="block font-medium text-slate-300"
            >
              Model Override
            </label>
            <input
              id="model-override-input"
              type="text"
              value={settings.model}
              onChange={(e) => onUpdateSettings({ model: e.target.value })}
              placeholder="Leave empty to use backend .env default"
              className="w-full rounded-md bg-slate-950 border border-slate-800 px-3 py-2 text-slate-200 placeholder-slate-500 focus:outline-none focus:border-indigo-500 font-mono text-xs"
            />
          </div>

          {/* Max Tokens */}
          <div className="space-y-1">
            <label
              htmlFor="max-tokens-input"
              className="block font-medium text-slate-300"
            >
              Max Tokens
            </label>
            <input
              id="max-tokens-input"
              type="number"
              min={1}
              max={128000}
              value={settings.maxTokens}
              onChange={(e) =>
                onUpdateSettings({
                  maxTokens: Math.max(1, Math.min(128000, Number(e.target.value) || 1024)),
                })
              }
              className="w-full rounded-md bg-slate-950 border border-slate-800 px-3 py-2 text-slate-200 focus:outline-none focus:border-indigo-500 font-mono text-xs"
            />
          </div>

          {/* Temperature */}
          <div className="md:col-span-2 space-y-1">
            <div className="flex justify-between">
              <label
                htmlFor="temperature-input"
                className="font-medium text-slate-300"
              >
                Temperature: <span className="font-mono text-indigo-400">{settings.temperature.toFixed(1)}</span>
              </label>
              <span className="text-slate-500">0.0 (precise) – 2.0 (creative)</span>
            </div>
            <input
              id="temperature-input"
              type="range"
              min="0.0"
              max="2.0"
              step="0.1"
              value={settings.temperature}
              onChange={(e) =>
                onUpdateSettings({
                  temperature: parseFloat(e.target.value),
                })
              }
              className="w-full accent-indigo-500 cursor-pointer"
            />
          </div>
        </div>
      </div>
    </div>
  );
};
