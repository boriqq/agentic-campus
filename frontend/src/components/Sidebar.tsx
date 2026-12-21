import { useState } from 'react';
import {
  Activity,
  BarChart2,
  BookOpen,
  BrainCircuit,
  Database,
  FileText,
  Inbox,
  MessageSquare,
  Plus,
  RotateCcw,
  Search,
  ShieldCheck,
  Terminal,
} from 'lucide-react';
import type { HealthResponse, NavTab } from '../types/api';
import { AgenticLogo } from './AgenticLogo';

export interface ComposerPrefillRequest {
  tick: number;
  mode: 'sop' | 'complaint' | 'ambiguous' | 'security';
  prompt: string;
}

export interface InspectorFocusRequest {
  tick: number;
  section: 'properties' | 'plan' | 'sources' | 'telemetry' | 'sop-catalog';
}

interface SidebarProps {
  activeTab: NavTab;
  onSelectTab: (tab: NavTab) => void;
  health: HealthResponse | null;
  useMemento: boolean;
  onToggleMemento: (next: boolean) => void;
  sessionId: string;
  onNewChatSession: () => void;
  onResetSession: () => void;
  onResetDemoDb: () => Promise<void>;
  onTriggerShortcut: (mode: 'sop' | 'complaint', prompt: string) => void;
  onOpenSopWorkspace: () => void;
  onOpenMementoWorkspace: () => void;
  onOpenGuardrailWorkspace: () => void;
  onFilterUnitTickets: (unitQuery: string) => void;
  onQuickSearchTickets: () => void;
  activeUnitFilter: string;
}

const CAMPUS_UNITS: Array<{ label: string; query: string; dotColor: string }> = [
  { label: 'PTIPD', query: 'PTIPD', dotColor: '#2DD4BF' },
  { label: 'BAK / Fakultas', query: 'BAK / Fakultas', dotColor: '#60A5FA' },
  { label: 'UPT Perpustakaan', query: 'UPT Perpustakaan', dotColor: '#A78BFA' },
  { label: 'Pusat Bahasa LC', query: 'Pusat Bahasa (LC)', dotColor: '#E5A00D' },
  { label: 'Bagian Umum', query: 'Bagian Umum', dotColor: '#8A8F98' },
];

export function Sidebar({
  activeTab,
  onSelectTab,
  health,
  useMemento,
  onToggleMemento,
  sessionId,
  onNewChatSession,
  onResetSession,
  onResetDemoDb,
  onTriggerShortcut,
  onOpenSopWorkspace,
  onOpenMementoWorkspace,
  onOpenGuardrailWorkspace,
  onFilterUnitTickets,
  onQuickSearchTickets,
  activeUnitFilter,
}: SidebarProps) {
  const [confirmingReset, setConfirmingReset] = useState(false);
  const [resetBusy, setResetBusy] = useState(false);

  const pendingCount = health?.pending_tickets ?? 0;
  const mementoCount = health?.memento_cases ?? 5;
  const ragChunks = health?.rag_chunks ?? 124;
  const tempVal = (health?.indobert_temp ?? 2.1046).toFixed(2);
  const systemHealthy = health !== null;

  const navItems: Array<{
    id: NavTab;
    label: string;
    icon: typeof MessageSquare;
    badge?: number;
  }> = [
    { id: 'student', label: 'Layanan', icon: MessageSquare },
    {
      id: 'tickets',
      label: 'Tiket & Memori',
      icon: Inbox,
      badge: pendingCount,
    },
    { id: 'analytics', label: 'Analitik', icon: BarChart2 },
    { id: 'evaluation', label: 'Evaluasi', icon: Activity },
  ];

  async function handleConfirmReset() {
    setResetBusy(true);
    try {
      await onResetDemoDb();
      setConfirmingReset(false);
    } finally {
      setResetBusy(false);
    }
  }

  return (
    <div className="flex h-full shrink-0 select-none">
      {/* Tier 1: Far-Left Icon Rail (48px) */}
      <aside
        aria-label="Bilah Ikon Cepat"
        className="flex h-full w-12 shrink-0 flex-col items-center justify-between border-r border-white/[0.06] bg-[#08090A] py-2.5"
      >
        <div className="flex flex-col items-center gap-3">
          <button
            type="button"
            onClick={() => onSelectTab('student')}
            title="Agentic — UIN SGD Bandung"
            aria-label="Ke Layanan Mahasiswa"
            className="flex h-8 w-8 items-center justify-center rounded-[6px] transition-opacity hover:opacity-90"
          >
            <AgenticLogo size={22} />
          </button>

          <div className="flex flex-col items-center gap-1">
            {navItems.map((item) => {
              const Icon = item.icon;
              const isActive = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => onSelectTab(item.id)}
                  title={item.label}
                  aria-label={item.label}
                  className={`relative flex h-8 w-8 items-center justify-center rounded-[6px] transition-colors ${
                    isActive
                      ? 'bg-[#1E2025] text-[#F7F8F8]'
                      : 'text-[#8A8F98] hover:bg-[#16171B] hover:text-[#F7F8F8]'
                  }`}
                >
                  <Icon size={16} strokeWidth={1.5} />
                  {item.id === 'tickets' && pendingCount > 0 && (
                    <span
                      aria-label={`${pendingCount} tiket menunggu`}
                      className="absolute top-1.5 right-1.5 h-1.5 w-1.5 rounded-full bg-[#E5A00D]"
                    />
                  )}
                </button>
              );
            })}

            <button
              type="button"
              onClick={onQuickSearchTickets}
              title="Cari Tiket & Kasus"
              aria-label="Cari Tiket & Kasus"
              className="flex h-8 w-8 items-center justify-center rounded-[6px] text-[#8A8F98] transition-colors hover:bg-[#16171B] hover:text-[#F7F8F8]"
            >
              <Search size={16} strokeWidth={1.5} />
            </button>
          </div>
        </div>

        {/* Bottom Rail System Health Indicator */}
        <div className="flex flex-col items-center pb-0.5">
          <div
            title={
              systemHealthy
                ? `Sistem Aktif · IndoBERT T=${tempVal} · RAG ${ragChunks} chunks`
                : 'Menghubungkan ke backend FastAPI...'
            }
            className="flex h-7 w-7 items-center justify-center"
          >
            <span
              className={`h-2 w-2 rounded-full ${
                systemHealthy ? 'bg-[#30A46C]' : 'bg-[#E5A00D]'
              }`}
            />
          </div>
        </div>
      </aside>

      {/* Tier 2: Secondary Navigation Sidebar (216px) */}
      <aside
        aria-label="Navigasi Ruang Kerja"
        className="flex h-full w-[216px] shrink-0 flex-col justify-between bg-[#0E0F12] text-[#9BA1A6]"
      >
        <div className="flex min-h-0 flex-1 flex-col overflow-y-auto">
          <div className="flex h-11 shrink-0 items-center justify-between px-3">
            <div className="flex items-center gap-2 min-w-0">
              <span className="truncate text-[13px] font-semibold tracking-[-0.01em] text-[#F7F8F8]">
                Agentic
              </span>
              <span className="rounded-[4px] bg-[#1A1C22] px-1.5 py-0.5 text-[10px] font-medium text-[#62666D]">
                UIN SGD
              </span>
            </div>
            <button
              type="button"
              onClick={onNewChatSession}
              title="Mulai Sesi Baru"
              aria-label="Mulai Sesi Baru"
              className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-[#1D1F24] text-[#C8CDD5] transition-colors hover:bg-[#25272E] hover:text-[#F7F8F8]"
            >
              <Plus size={13} strokeWidth={1.75} />
            </button>
          </div>

          {/* Primary Navigation */}
          <nav className="px-2 space-y-0.5" aria-label="Menu Utama">
            {navItems.map((item) => {
              const Icon = item.icon;
              const isActive = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => onSelectTab(item.id)}
                  className={`flex h-7 w-full items-center justify-between rounded-[6px] px-2 text-left text-[13px] transition-colors ${
                    isActive
                      ? 'bg-[#25272E] font-medium text-[#F7F8F8]'
                      : 'text-[#9BA1A6] hover:bg-[#1D1F24] hover:text-[#F7F8F8]'
                  }`}
                >
                  <span className="flex items-center gap-2 min-w-0">
                    <Icon
                      size={14}
                      strokeWidth={1.5}
                      className={isActive ? 'text-[#F7F8F8] shrink-0' : 'text-[#62666D] shrink-0'}
                    />
                    <span className="truncate">{item.label}</span>
                  </span>
                  {item.badge !== undefined && item.badge > 0 && (
                    <span className="num ml-1 rounded-[4px] bg-[#281E0E] px-1.5 py-0.2 text-[10.5px] font-medium text-[#FBBF24]">
                      {item.badge}
                    </span>
                  )}
                </button>
              );
            })}
          </nav>

          {/* Group: Pintasan */}
          <div className="mt-4 px-2">
            <div className="px-2 pb-1 text-[11px] font-medium text-[#62666D]">Pintasan</div>
            <div className="space-y-0.5">
              <button
                type="button"
                onClick={() =>
                  onTriggerShortcut(
                    'complaint',
                    'Saya Budi NIM 1237050999 nomor HP 081234567890, aplikasi SALAM error terus pas isi KRS padahal besok deadline!'
                  )
                }
                className="flex h-7 w-full items-center gap-2 rounded-[6px] px-2 text-left text-[12.5px] text-[#9BA1A6] transition-colors hover:bg-[#1D1F24] hover:text-[#F7F8F8]"
              >
                <Terminal size={13.5} strokeWidth={1.5} className="shrink-0 text-[#62666D]" />
                <span className="truncate">Kendala SALAM KRS</span>
              </button>
              <button
                type="button"
                onClick={() =>
                  onTriggerShortcut(
                    'sop',
                    'Bagaimana cara mengajukan surat keterangan aktif kuliah dan berapa lama prosesnya?'
                  )
                }
                className="flex h-7 w-full items-center gap-2 rounded-[6px] px-2 text-left text-[12.5px] text-[#9BA1A6] transition-colors hover:bg-[#1D1F24] hover:text-[#F7F8F8]"
              >
                <FileText size={13.5} strokeWidth={1.5} className="shrink-0 text-[#62666D]" />
                <span className="truncate">SOP Surat Aktif</span>
              </button>
            </div>
          </div>

          {/* Group: Ruang Kerja */}
          <div className="mt-4 px-2">
            <div className="px-2 pb-1 text-[11px] font-medium text-[#62666D]">Ruang Kerja</div>
            <div className="space-y-0.5">
              <button
                type="button"
                onClick={onOpenSopWorkspace}
                className="flex h-7 w-full items-center justify-between rounded-[6px] px-2 text-left text-[12.5px] text-[#9BA1A6] transition-colors hover:bg-[#1D1F24] hover:text-[#F7F8F8]"
              >
                <span className="flex items-center gap-2 min-w-0">
                  <BookOpen size={13.5} strokeWidth={1.5} className="shrink-0 text-[#62666D]" />
                  <span className="truncate">Basis SOP</span>
                </span>
                <span className="num text-[11px] text-[#62666D]">8</span>
              </button>

              <button
                type="button"
                onClick={onOpenMementoWorkspace}
                className="flex h-7 w-full items-center justify-between rounded-[6px] px-2 text-left text-[12.5px] text-[#9BA1A6] transition-colors hover:bg-[#1D1F24] hover:text-[#F7F8F8]"
              >
                <span className="flex items-center gap-2 min-w-0">
                  <BrainCircuit size={13.5} strokeWidth={1.5} className="shrink-0 text-[#62666D]" />
                  <span className="truncate">Memori Memento</span>
                </span>
                <span className="num text-[11px] text-[#62666D]">{mementoCount}</span>
              </button>

              <button
                type="button"
                onClick={onOpenGuardrailWorkspace}
                className="flex h-7 w-full items-center justify-between rounded-[6px] px-2 text-left text-[12.5px] text-[#9BA1A6] transition-colors hover:bg-[#1D1F24] hover:text-[#F7F8F8]"
              >
                <span className="flex items-center gap-2 min-w-0">
                  <ShieldCheck size={13.5} strokeWidth={1.5} className="shrink-0 text-[#62666D]" />
                  <span className="truncate">Guardrail PII</span>
                </span>
                <span className="num text-[10.5px] text-[#30A46C]">100%</span>
              </button>
            </div>
          </div>

          {/* Group: Unit Kampus */}
          <div className="mt-4 px-2 pb-3">
            <div className="px-2 pb-1 text-[11px] font-medium text-[#62666D]">Unit Kampus</div>
            <div className="space-y-0.5">
              {CAMPUS_UNITS.map((u) => {
                const isUnitSelected =
                  activeTab === 'tickets' &&
                  activeUnitFilter.toLowerCase() === u.query.toLowerCase();
                return (
                  <button
                    key={u.query}
                    type="button"
                    onClick={() => onFilterUnitTickets(u.query)}
                    className={`flex h-7 w-full items-center gap-2.5 rounded-[6px] px-2 text-left text-[12.5px] transition-colors ${
                      isUnitSelected
                        ? 'bg-[#25272E] font-medium text-[#F7F8F8]'
                        : 'text-[#9BA1A6] hover:bg-[#1D1F24] hover:text-[#F7F8F8]'
                    }`}
                  >
                    <span
                      style={{ backgroundColor: u.dotColor }}
                      className="h-1.5 w-1.5 shrink-0 rounded-full opacity-85"
                    />
                    <span className="truncate">{u.label}</span>
                  </button>
                );
              })}
            </div>
          </div>
        </div>

        {/* Footer Compact Telemetry & Controls */}
        <div className="border-t border-white/[0.06] px-3 py-2.5">
          <div className="num space-y-0.5 text-[11px] leading-4 text-[#62666D]">
            <div className="truncate">
              IndoBERT T={tempVal} · RAG {ragChunks}
            </div>
            <div className="truncate">Memento {mementoCount} kasus · Flash-Lite</div>
          </div>

          <div className="mt-2 flex items-center justify-between border-t border-white/[0.06] pt-2">
            <span className="text-[11.5px] font-medium text-[#9BA1A6]">Memento CBR</span>
            <button
              type="button"
              role="switch"
              aria-checked={useMemento}
              aria-label="Toggle Memento CBR"
              onClick={() => onToggleMemento(!useMemento)}
              className={`relative inline-flex h-[16px] w-[28px] shrink-0 cursor-pointer items-center rounded-full transition-colors ${
                useMemento ? 'bg-[#30A46C]' : 'bg-[#282A30]'
              }`}
            >
              <span
                className={`inline-block h-[12px] w-[12px] transform rounded-full bg-[#F7F8F8] transition-transform ${
                  useMemento ? 'translate-x-[14px]' : 'translate-x-[2px]'
                }`}
              />
            </button>
          </div>

          <div className="mt-1.5 flex items-center justify-between text-[11px] text-[#62666D]">
            <span className="num truncate">Sesi {sessionId}</span>
            <div className="flex items-center gap-1 shrink-0">
              <button
                type="button"
                onClick={onResetSession}
                title="Reset Sesi"
                aria-label="Reset Sesi"
                className="flex h-5 w-5 items-center justify-center rounded-[4px] text-[#62666D] transition-colors hover:bg-[#1D1F24] hover:text-[#F7F8F8]"
              >
                <RotateCcw size={12} strokeWidth={1.5} />
              </button>
              <button
                type="button"
                onClick={() => setConfirmingReset((v) => !v)}
                title="Reset DB Demo (5 Seed Cases)"
                aria-label="Reset DB Demo (5 Seed Cases)"
                className={`flex h-5 w-5 items-center justify-center rounded-[4px] transition-colors ${
                  confirmingReset
                    ? 'bg-[#281E0E] text-[#FBBF24]'
                    : 'text-[#62666D] hover:bg-[#1D1F24] hover:text-[#F7F8F8]'
                }`}
              >
                <Database size={12} strokeWidth={1.5} />
              </button>
            </div>
          </div>

          {confirmingReset && (
            <div className="mt-2 rounded-[6px] border border-white/[0.08] bg-[#16171B] p-2.5">
              <p className="text-[11px] leading-4 text-[#C8CDD5]">
                Hapus semua tiket uji dan kembalikan Memento ke 5 kasus awal?
              </p>
              <div className="mt-2 flex items-center gap-1.5">
                <button
                  type="button"
                  disabled={resetBusy}
                  onClick={handleConfirmReset}
                  className="flex-1 rounded-[5px] bg-[#F7F8F8] px-2 py-1 text-[11px] font-medium text-[#08090A] hover:bg-white disabled:opacity-50"
                >
                  {resetBusy ? 'Mereset...' : 'Reset DB'}
                </button>
                <button
                  type="button"
                  disabled={resetBusy}
                  onClick={() => setConfirmingReset(false)}
                  className="rounded-[5px] bg-[#25272E] px-2 py-1 text-[11px] font-medium text-[#9BA1A6] hover:text-[#F7F8F8]"
                >
                  Batal
                </button>
              </div>
            </div>
          )}
        </div>
      </aside>
    </div>
  );
}
