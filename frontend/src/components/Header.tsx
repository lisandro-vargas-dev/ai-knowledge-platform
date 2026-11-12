import React from 'react';
import {
  Coins,
  Cpu,
  Database,
  FolderOpen,
  LogIn,
  LogOut,
  PanelLeftOpen,
  Plus,
  RefreshCw,
  RotateCcw,
  Search,
  Settings as SettingsIcon,
  User as UserIcon,
} from 'lucide-react';
import { useOptionalAuth } from '../context/useAuth';
import type { User } from '../types/auth';
import type { SearchMode, WorkspaceItem } from '../types/chat';

const SEARCH_MODE_OPTIONS: ReadonlyArray<{ value: SearchMode; label: string }> = [
  { value: 'hybrid', label: 'Hybrid' },
  { value: 'semantic', label: 'Semantic' },
  { value: 'lexical', label: 'Lexical' },
];

interface HeaderProps {
  healthStatus: 'online' | 'offline' | 'checking';
  onRefreshHealth: () => void;
  activeModel: string | null;
  totalTokensUsed: number;
  isSettingsOpen: boolean;
  onToggleSettings: () => void;
  onClearChat: () => void;
  hasMessages: boolean;
  workspaces?: WorkspaceItem[];
  selectedWorkspaceId?: string;
  onSelectWorkspace?: (workspaceId: string) => void;
  onOpenCreateWorkspace?: () => void;
  searchMode?: SearchMode;
  onSelectSearchMode?: (mode: SearchMode) => void;
  documentCount?: number;
  onOpenDocuments?: () => void;
  isStreaming?: boolean;
  isSidebarOpen?: boolean;
  onToggleSidebar?: () => void;
  authUser?: User | null;
  onOpenAuthModal?: () => void;
  onLogout?: () => void;
}

export const Header: React.FC<HeaderProps> = ({
  healthStatus,
  onRefreshHealth,
  activeModel,
  totalTokensUsed,
  isSettingsOpen,
  onToggleSettings,
  onClearChat,
  hasMessages,
  workspaces = [],
  selectedWorkspaceId = '',
  onSelectWorkspace,
  onOpenCreateWorkspace,
  searchMode = 'hybrid',
  onSelectSearchMode,
  documentCount = 0,
  onOpenDocuments,
  isStreaming = false,
  isSidebarOpen = true,
  onToggleSidebar,
  authUser,
  onOpenAuthModal,
  onLogout,
}) => {
  const auth = useOptionalAuth();
  const effectiveUser = authUser !== undefined ? authUser : (auth?.user ?? null);
  const handleLogout = onLogout ?? auth?.logout;

  return (
    <header className="border-b border-slate-800 bg-slate-900/80 backdrop-blur px-4 py-3 sticky top-0 z-20">
      <div className="max-w-7xl mx-auto flex flex-col md:flex-row md:items-center justify-between gap-3">
        {/* Title and Scope Info */}
        <div className="flex items-center gap-3">
          {onToggleSidebar && !isSidebarOpen && (
            <button
              type="button"
              onClick={onToggleSidebar}
              aria-label="Open conversations sidebar"
              title="Open conversations sidebar"
              className="p-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 hover:text-white border border-slate-700 transition-colors"
            >
              <PanelLeftOpen className="w-4 h-4" />
            </button>
          )}
          <div className="w-9 h-9 rounded-lg bg-indigo-600 flex items-center justify-center text-white font-bold shadow-md shadow-indigo-500/20">
            AI
          </div>
          <div>
            <h1 className="text-base font-semibold text-white tracking-tight">
              AI Knowledge Platform
            </h1>
            <p className="text-xs text-slate-400">
              Milestone 13 — JWT Authentication, RBAC &amp; Multi-Tenant Workspace RAG
            </p>
          </div>
        </div>

        {/* Status badges & Actions */}
        <div className="flex flex-wrap items-center gap-2 text-xs">
          {/* Health indicator */}
          <div
            className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full font-medium transition-colors ${
              healthStatus === 'online'
                ? 'bg-emerald-950/60 text-emerald-400 border border-emerald-800/80'
                : healthStatus === 'offline'
                  ? 'bg-rose-950/60 text-rose-400 border border-rose-800/80'
                  : 'bg-slate-800 text-slate-400 border border-slate-700'
            }`}
            data-testid="health-badge"
          >
            <span
              className={`w-2 h-2 rounded-full ${
                healthStatus === 'online'
                  ? 'bg-emerald-400 animate-pulse'
                  : healthStatus === 'offline'
                    ? 'bg-rose-400'
                    : 'bg-slate-500'
              }`}
            />
            <span>
              {healthStatus === 'online'
                ? 'Backend Online'
                : healthStatus === 'offline'
                  ? 'Backend Offline'
                  : 'Checking Backend...'}
            </span>
            <button
              type="button"
              onClick={onRefreshHealth}
              title="Refresh backend status"
              aria-label="Refresh backend status"
              className="ml-1 text-slate-400 hover:text-white transition-colors"
            >
              <RefreshCw
                className={`w-3 h-3 ${healthStatus === 'checking' ? 'animate-spin' : ''}`}
              />
            </button>
          </div>

          {/* Workspace Selector for RAG Streaming */}
          {onSelectWorkspace && (
            <div className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-slate-800 text-slate-300 border border-slate-700">
              <Database className="w-3.5 h-3.5 text-indigo-400 shrink-0" />
              <select
                aria-label="Workspace selector"
                value={selectedWorkspaceId}
                onChange={(e) => onSelectWorkspace(e.target.value)}
                disabled={isStreaming}
                className="bg-transparent text-xs text-slate-200 focus:outline-none cursor-pointer disabled:opacity-50"
              >
                <option value="" className="bg-slate-900 text-slate-200">
                  Direct Chat
                </option>
                {workspaces.map((ws) => (
                  <option
                    key={ws.id}
                    value={ws.id}
                    className="bg-slate-900 text-slate-200"
                  >
                    RAG: {ws.name}
                  </option>
                ))}
              </select>
              {onOpenCreateWorkspace && (
                <button
                  type="button"
                  onClick={onOpenCreateWorkspace}
                  disabled={isStreaming}
                  data-testid="create-workspace-button"
                  aria-label="Create workspace"
                  title="Create new workspace"
                  className="ml-0.5 inline-flex items-center justify-center p-0.5 rounded bg-slate-700/80 hover:bg-indigo-600 text-slate-300 hover:text-white transition-colors cursor-pointer disabled:opacity-50"
                >
                  <Plus className="w-3.5 h-3.5" />
                </button>
              )}
            </div>
          )}

          {/* Workspace Document Manager Trigger */}
          {onOpenDocuments && (
            <button
              type="button"
              onClick={onOpenDocuments}
              disabled={!selectedWorkspaceId}
              data-testid="manage-documents-button"
              aria-label="Manage workspace documents"
              title={
                selectedWorkspaceId
                  ? 'Manage Workspace Documents'
                  : 'Select a workspace to manage documents'
              }
              className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-slate-800 hover:bg-slate-700 text-slate-200 hover:text-white border border-slate-700 transition-colors cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
            >
              <FolderOpen className="w-3.5 h-3.5 text-indigo-400" />
              <span>Documents</span>
              {selectedWorkspaceId && (
                <span
                  data-testid="header-document-count"
                  className="px-1.5 py-0.2 rounded-full bg-indigo-950 text-indigo-300 border border-indigo-800 text-[10px] font-mono"
                >
                  {documentCount}
                </span>
              )}
            </button>
          )}

          {/* Search Mode Selector */}
          <div
            role="group"
            aria-label="Search mode"
            data-testid="search-mode-selector"
            className="inline-flex items-center gap-1 p-0.5 rounded-md bg-slate-800 border border-slate-700"
            title="Retrieval search strategy"
          >
            <Search className="w-3.5 h-3.5 text-indigo-400 ml-1.5 mr-0.5 shrink-0" />
            {SEARCH_MODE_OPTIONS.map((option) => {
              const isSelected = searchMode === option.value;
              return (
                <button
                  key={option.value}
                  type="button"
                  data-testid={`search-mode-${option.value}`}
                  aria-pressed={isSelected}
                  disabled={isStreaming}
                  onClick={() => onSelectSearchMode?.(option.value)}
                  className={`px-2 py-0.5 rounded text-xs font-medium transition-colors cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed ${
                    isSelected
                      ? 'bg-indigo-600 text-white shadow-xs'
                      : 'text-slate-300 hover:text-white hover:bg-slate-700/70'
                  }`}
                >
                  {option.label}
                </button>
              );
            })}
          </div>

          {/* Active Model */}
          <div
            className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-slate-800 text-slate-300 border border-slate-700"
            title="Active Model"
          >
            <Cpu className="w-3.5 h-3.5 text-indigo-400" />
            <span>
              Model: {activeModel ? activeModel : 'Default (.env)'}
            </span>
          </div>

          {/* Session Tokens */}
          <div
            className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-slate-800 text-slate-300 border border-slate-700"
            title="Session Token Usage"
          >
            <Coins className="w-3.5 h-3.5 text-amber-400" />
            <span>Tokens: {totalTokensUsed.toLocaleString()}</span>
          </div>

          {/* Clear Chat Button */}
          <button
            type="button"
            onClick={onClearChat}
            disabled={!hasMessages}
            title="Clear Conversation"
            className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md bg-slate-800 hover:bg-slate-700 text-slate-300 hover:text-white border border-slate-700 transition-colors disabled:opacity-40 disabled:cursor-not-allowed"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            <span>Clear</span>
          </button>

          {/* Settings Toggle */}
          <button
            type="button"
            onClick={onToggleSettings}
            title="Toggle Settings"
            className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-md border transition-colors ${
              isSettingsOpen
                ? 'bg-indigo-600 text-white border-indigo-500'
                : 'bg-slate-800 hover:bg-slate-700 text-slate-300 hover:text-white border border-slate-700'
            }`}
          >
            <SettingsIcon className="w-3.5 h-3.5" />
            <span>Settings</span>
          </button>

          {/* Authentication Status / Sign In / Logout */}
          {effectiveUser ? (
            <div className="inline-flex items-center gap-1.5">
              <div
                data-testid="header-user-email"
                title={`Signed in as ${effectiveUser.email}`}
                className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-indigo-950/60 text-indigo-200 border border-indigo-800/80"
              >
                <UserIcon className="w-3.5 h-3.5 text-indigo-400" />
                <span className="max-w-36 truncate">{effectiveUser.email}</span>
              </div>
              <button
                type="button"
                onClick={handleLogout}
                data-testid="logout-button"
                aria-label="Logout"
                title="Logout"
                className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md bg-slate-800 hover:bg-rose-950/70 text-slate-300 hover:text-rose-200 border border-slate-700 hover:border-rose-800 transition-colors cursor-pointer"
              >
                <LogOut className="w-3.5 h-3.5" />
                <span>Logout</span>
              </button>
            </div>
          ) : (
            <button
              type="button"
              onClick={onOpenAuthModal}
              data-testid="signin-button"
              aria-label="Sign In"
              title="Sign In or Create Account"
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md bg-indigo-600 hover:bg-indigo-500 text-white border border-indigo-500 transition-colors cursor-pointer"
            >
              <LogIn className="w-3.5 h-3.5" />
              <span>Sign In</span>
            </button>
          )}
        </div>
      </div>
    </header>
  );
};
