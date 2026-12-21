import { useEffect, useMemo, useRef, useState } from 'react';
import {
  BookOpen,
  BrainCircuit,
  Check,
  ChevronDown,
  ChevronRight,
  Code2,
  Inbox,
  Loader2,
  Search,
  X,
} from 'lucide-react';
import {
  approveTicketApi,
  fetchMementoCases,
  fetchTickets,
  rejectTicketApi,
} from '../lib/api';
import type { MementoCaseRecord, TicketRecord, TicketsListResponse } from '../types/api';
import { Badge, type BadgeTone } from '../components/Badge';

interface TicketsMemoryScreenProps {
  initialSelectedTicketId: string | null;
  externalSearchQuery: string;
  onExternalSearchChange: (q: string) => void;
  searchFocusTick: number;
  mementoScrollTick: number;
  onDataMutated: () => Promise<void>;
}

const STATUS_TABS = [
  { key: 'ALL', label: 'Semua' },
  { key: 'PENDING_HUMAN_APPROVAL', label: 'Menunggu Verifikasi' },
  { key: 'APPROVED', label: 'Disetujui' },
  { key: 'REJECTED', label: 'Ditolak' },
];

const UNIT_SOP_MAP: Record<string, string> = {
  PTIPD: 'SOP-01-SALAM / SOP-02-EKNOWS / SOP-03-WIFI-SSO',
  'BAK / Fakultas': 'SOP-06-BAK / SOP-07-PENGADUAN-SLA',
  'Pusat Bahasa (LC)': 'SOP-04-LC',
  'UPT Perpustakaan': 'SOP-05-PERPUS',
  'Bagian Umum': 'SOP-07-PENGADUAN-SLA',
};

function renderRedactedText(text: string) {
  const parts = text.split(/(\[(?:NIM|PHONE|EMAIL|NIK)_REDACTED\])/g);
  return parts.map((part, idx) => {
    if (/^\[(?:NIM|PHONE|EMAIL|NIK)_REDACTED\]$/.test(part)) {
      return (
        <span
          key={idx}
          className="num rounded-[4px] bg-[#281E0E] px-1.5 py-0.5 text-[11px] font-medium text-[#FBBF24]"
        >
          {part}
        </span>
      );
    }
    return <span key={idx}>{part}</span>;
  });
}

function statusBadge(status: string): { label: string; tone: BadgeTone } {
  if (status === 'PENDING_HUMAN_APPROVAL') return { label: 'Menunggu Verifikasi', tone: 'warn' };
  if (status === 'APPROVED') return { label: 'Disetujui', tone: 'pos' };
  return { label: 'Ditolak', tone: 'neg' };
}

function priorityBadge(prio: string): { label: string; tone: BadgeTone } {
  if (prio === 'HIGH') return { label: 'Tinggi', tone: 'neg' };
  if (prio === 'MEDIUM') return { label: 'Sedang', tone: 'warn' };
  return { label: 'Rendah', tone: 'neu' };
}

export function TicketsMemoryScreen({
  initialSelectedTicketId,
  externalSearchQuery,
  onExternalSearchChange,
  searchFocusTick,
  mementoScrollTick,
  onDataMutated,
}: TicketsMemoryScreenProps) {
  const [statusFilter, setStatusFilter] = useState<string>('ALL');
  const [searchQuery, setSearchQuery] = useState<string>(externalSearchQuery);
  const [ticketsData, setTicketsData] = useState<TicketsListResponse | null>(null);
  const [mementoCases, setMementoCases] = useState<MementoCaseRecord[]>([]);
  const [mementoCounts, setMementoCounts] = useState<{ sql: number; chroma: number }>({
    sql: 5,
    chroma: 5,
  });
  const [selectedId, setSelectedId] = useState<string | null>(initialSelectedTicketId);
  const [loading, setLoading] = useState(true);
  const [showJson, setShowJson] = useState(false);
  const [reviewerNote, setReviewerNote] = useState('');
  const [actionBusy, setActionBusy] = useState(false);
  const [feedbackBanner, setFeedbackBanner] = useState<{
    tone: 'pos' | 'warn' | 'neg';
    message: string;
  } | null>(null);

  const searchInputRef = useRef<HTMLInputElement | null>(null);
  const mementoSectionRef = useRef<HTMLElement | null>(null);

  // Sync unit filter clicked in Sidebar
  useEffect(() => {
    setSearchQuery(externalSearchQuery);
    if (externalSearchQuery) {
      setStatusFilter('ALL');
    }
  }, [externalSearchQuery]);

  // Focus search input when Search icon in rail is clicked
  useEffect(() => {
    if (searchFocusTick > 0) {
      searchInputRef.current?.focus();
    }
  }, [searchFocusTick]);

  // Smooth scroll to Memento table when Memori Memento in Sidebar is clicked
  useEffect(() => {
    if (mementoScrollTick > 0) {
      setTimeout(() => {
        mementoSectionRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' });
      }, 60);
    }
  }, [mementoScrollTick]);

  async function loadAll(currentStatus = statusFilter, currentQuery = searchQuery) {
    setLoading(true);
    try {
      const [tRes, mRes] = await Promise.all([
        fetchTickets({ status: currentStatus, q: currentQuery }),
        fetchMementoCases(),
      ]);
      setTicketsData(tRes);
      setMementoCases(mRes.cases);
      setMementoCounts({ sql: mRes.total, chroma: mRes.chroma_total });

      if (tRes.tickets.length > 0) {
        setSelectedId((prev) => {
          if (
            initialSelectedTicketId &&
            tRes.tickets.some((x) => x.ticket_id === initialSelectedTicketId)
          ) {
            return initialSelectedTicketId;
          }
          if (prev && tRes.tickets.some((x) => x.ticket_id === prev)) {
            return prev;
          }
          return tRes.tickets[0].ticket_id;
        });
      } else {
        setSelectedId(null);
      }
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    loadAll(statusFilter, searchQuery);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [statusFilter]);

  useEffect(() => {
    const timer = setTimeout(() => {
      loadAll(statusFilter, searchQuery);
    }, 200);
    return () => clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [searchQuery]);

  useEffect(() => {
    if (initialSelectedTicketId) {
      setSelectedId(initialSelectedTicketId);
    }
  }, [initialSelectedTicketId]);

  const tickets = ticketsData?.tickets ?? [];
  const summary = ticketsData?.summary ?? { total: 0, pending: 0, approved: 0, rejected: 0 };

  const selectedTicket: TicketRecord | null = useMemo(
    () => tickets.find((t) => t.ticket_id === selectedId) ?? tickets[0] ?? null,
    [tickets, selectedId]
  );

  const groupedTickets = useMemo(() => {
    const groups: Array<{ status: string; title: string; items: TicketRecord[] }> = [
      { status: 'PENDING_HUMAN_APPROVAL', title: 'Menunggu Verifikasi Admin', items: [] },
      { status: 'APPROVED', title: 'Disetujui & Tersimpan di Memento', items: [] },
      { status: 'REJECTED', title: 'Ditolak', items: [] },
    ];
    tickets.forEach((t) => {
      const target = groups.find((g) => g.status === t.status);
      if (target) target.items.push(t);
    });
    return groups.filter((g) => g.items.length > 0);
  }, [tickets]);

  async function handleApprove() {
    if (!selectedTicket || actionBusy) return;
    setActionBusy(true);
    setFeedbackBanner(null);
    try {
      const res = await approveTicketApi(selectedTicket.ticket_id, reviewerNote);
      setReviewerNote('');
      setFeedbackBanner({
        tone: 'pos',
        message: `Tiket ${selectedTicket.ticket_id} disetujui dan kasus ${res.memento_case_id} dicatat di Memori Memento (${res.memento_cases} kasus aktif).`,
      });
      await loadAll(statusFilter, searchQuery);
      await onDataMutated();
    } catch (err) {
      setFeedbackBanner({
        tone: 'neg',
        message: err instanceof Error ? err.message : 'Gagal menyetujui tiket.',
      });
    } finally {
      setActionBusy(false);
    }
  }

  async function handleReject() {
    if (!selectedTicket || actionBusy) return;
    setActionBusy(true);
    setFeedbackBanner(null);
    try {
      await rejectTicketApi(
        selectedTicket.ticket_id,
        reviewerNote || 'Ditolak oleh verifikator admin.'
      );
      setReviewerNote('');
      setFeedbackBanner({
        tone: 'warn',
        message: `Tiket ${selectedTicket.ticket_id} ditandai Ditolak.`,
      });
      await loadAll(statusFilter, searchQuery);
      await onDataMutated();
    } catch (err) {
      setFeedbackBanner({
        tone: 'neg',
        message: err instanceof Error ? err.message : 'Gagal menolak tiket.',
      });
    } finally {
      setActionBusy(false);
    }
  }

  function updateSearch(val: string) {
    setSearchQuery(val);
    onExternalSearchChange(val);
  }

  return (
    <div className="flex h-full min-h-0 flex-1 flex-col overflow-hidden">
      {/* Top Breadcrumb Bar (h-11) */}
      <header className="flex h-11 shrink-0 items-center justify-between border-b border-white/[0.06] px-5">
        <div className="flex items-center gap-1.5 text-[12.5px]">
          <span className="text-[#62666D]">Ruang Kerja</span>
          <ChevronRight size={13} strokeWidth={1.5} className="text-[#62666D]" />
          <span className="font-medium text-[#F7F8F8]">Tiket &amp; Memori</span>
          {searchQuery && (
            <span className="ml-2 inline-flex items-center gap-1 rounded-[4px] bg-[#1E2026] px-1.5 py-0.5 text-[11px] text-[#C8CDD5]">
              Filter: {searchQuery}
              <button
                type="button"
                onClick={() => updateSearch('')}
                aria-label="Hapus filter"
                className="text-[#62666D] hover:text-[#F7F8F8]"
              >
                <X size={11} strokeWidth={1.5} />
              </button>
            </span>
          )}
        </div>

        <button
          type="button"
          onClick={() =>
            mementoSectionRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' })
          }
          className="inline-flex h-7 items-center gap-1.5 rounded-[6px] border border-white/[0.08] bg-[#16171B] px-2.5 text-[12px] font-medium text-[#C8CDD5] transition-colors hover:bg-[#1D1F24] hover:text-[#F7F8F8]"
        >
          <BrainCircuit size={13} strokeWidth={1.5} />
          <span>Memori Memento ({mementoCounts.sql})</span>
        </button>
      </header>

      {/* Sub-Header Filter Pill Strip + Search (h-11) */}
      <div className="flex h-11 shrink-0 items-center justify-between border-b border-white/[0.06] px-5">
        <div className="flex items-center gap-1">
          {STATUS_TABS.map((tab) => {
            const active = statusFilter === tab.key;
            return (
              <button
                key={tab.key}
                type="button"
                onClick={() => setStatusFilter(tab.key)}
                className={`inline-flex h-7 items-center rounded-full px-3 text-[12px] font-medium transition-colors ${
                  active
                    ? 'bg-[#25272E] text-[#F7F8F8]'
                    : 'text-[#9BA1A6] hover:bg-[#1D1F24] hover:text-[#F7F8F8]'
                }`}
              >
                {tab.label}
              </button>
            );
          })}
        </div>

        <div className="relative">
          <Search
            size={13}
            strokeWidth={1.5}
            className="pointer-events-none absolute top-1/2 left-2.5 -translate-y-1/2 text-[#62666D]"
          />
          <input
            ref={searchInputRef}
            type="text"
            value={searchQuery}
            onChange={(e) => updateSearch(e.target.value)}
            placeholder="Cari ID tiket, unit, masalah..."
            className="h-7 w-[240px] rounded-[6px] border border-white/[0.08] bg-[#16171B] pr-7 pl-7 text-[12px] text-[#F7F8F8] placeholder:text-[#62666D] focus:border-white/[0.2] focus:outline-none"
          />
          {searchQuery && (
            <button
              type="button"
              onClick={() => updateSearch('')}
              aria-label="Bersihkan pencarian"
              className="absolute top-1/2 right-2 -translate-y-1/2 text-[#62666D] hover:text-[#F7F8F8]"
            >
              <X size={12} strokeWidth={1.5} />
            </button>
          )}
        </div>
      </div>

      <div className="flex-1 overflow-y-auto p-6">
        <div className="mx-auto max-w-[1280px] space-y-5">
          {feedbackBanner && (
            <div
              className={`flex items-center justify-between rounded-[8px] px-3.5 py-2.5 text-[12px] font-medium ${
                feedbackBanner.tone === 'pos'
                  ? 'bg-[#13261D] text-[#6EE7B7]'
                  : feedbackBanner.tone === 'warn'
                    ? 'bg-[#281E0E] text-[#FBBF24]'
                    : 'bg-[#2B1416] text-[#F87171]'
              }`}
            >
              <span>{feedbackBanner.message}</span>
              <button
                type="button"
                onClick={() => setFeedbackBanner(null)}
                aria-label="Tutup notifikasi"
                className="ml-3 opacity-75 hover:opacity-100"
              >
                <X size={13} strokeWidth={1.5} />
              </button>
            </div>
          )}

          {/* 4 Compact KPI Cards */}
          <div className="grid grid-cols-4 gap-3">
            <div className="rounded-[8px] border border-white/[0.06] bg-[#141519] p-3.5">
              <div className="text-[11.5px] font-medium text-[#9BA1A6]">Total Tiket</div>
              <div className="num mt-1 text-[24px] font-semibold leading-7 text-[#F7F8F8]">
                {summary.total}
              </div>
            </div>
            <div className="rounded-[8px] border border-white/[0.06] bg-[#141519] p-3.5">
              <div className="flex items-center gap-1.5 text-[11.5px] font-medium text-[#9BA1A6]">
                <span className="h-1.5 w-1.5 rounded-full bg-[#E5A00D]" />
                Menunggu Verifikasi
              </div>
              <div className="num mt-1 text-[24px] font-semibold leading-7 text-[#F7F8F8]">
                {summary.pending}
              </div>
            </div>
            <div className="rounded-[8px] border border-white/[0.06] bg-[#141519] p-3.5">
              <div className="flex items-center gap-1.5 text-[11.5px] font-medium text-[#9BA1A6]">
                <span className="h-1.5 w-1.5 rounded-full bg-[#30A46C]" />
                Disetujui ke Memento
              </div>
              <div className="num mt-1 text-[24px] font-semibold leading-7 text-[#F7F8F8]">
                {summary.approved}
              </div>
            </div>
            <div className="rounded-[8px] border border-white/[0.06] bg-[#141519] p-3.5">
              <div className="flex items-center gap-1.5 text-[11.5px] font-medium text-[#9BA1A6]">
                <span className="h-1.5 w-1.5 rounded-full bg-[#E5484D]" />
                Ditolak
              </div>
              <div className="num mt-1 text-[24px] font-semibold leading-7 text-[#F7F8F8]">
                {summary.rejected}
              </div>
            </div>
          </div>

          {/* Split View: Linear Queue List + Detail Panel (380px) */}
          <section className="overflow-hidden rounded-[8px] border border-white/[0.06] bg-[#141519]">
            <div className="flex min-h-[360px] divide-x divide-white/[0.06]">
              {/* Left Queue List */}
              <div className="max-h-[500px] flex-1 overflow-y-auto">
                {loading ? (
                  <div className="flex items-center justify-center py-16 text-[12.5px] text-[#62666D]">
                    <Loader2 size={15} strokeWidth={1.5} className="mr-2 animate-spin" />
                    Memuat antrean tiket...
                  </div>
                ) : groupedTickets.length === 0 ? (
                  <div className="flex flex-col items-center justify-center px-6 py-16 text-center">
                    <Inbox size={20} strokeWidth={1.5} className="mb-2 text-[#62666D]" />
                    <p className="text-[13px] font-medium text-[#F7F8F8]">
                      Belum ada tiket pada filter ini
                    </p>
                    <p className="mt-1 max-w-md text-[12px] leading-5 text-[#62666D]">
                      Tiket baru akan muncul otomatis ketika laporan keluhan dari halaman Layanan
                      memenuhi kriteria eskalasi.
                    </p>
                  </div>
                ) : (
                  groupedTickets.map((group) => (
                    <div key={group.status}>
                      <div className="flex h-8 items-center justify-between border-b border-white/[0.06] bg-[#16171B] px-4">
                        <span className="text-[11px] font-semibold uppercase tracking-[0.05em] text-[#62666D]">
                          {group.title}
                        </span>
                        <span className="num text-[11px] text-[#62666D]">{group.items.length}</span>
                      </div>
                      <div className="divide-y divide-white/[0.05]">
                        {group.items.map((tkt) => {
                          const isSel = selectedTicket?.ticket_id === tkt.ticket_id;
                          const prio = priorityBadge(tkt.prioritas);
                          return (
                            <button
                              key={tkt.ticket_id}
                              type="button"
                              onClick={() => {
                                setSelectedId(tkt.ticket_id);
                                setShowJson(false);
                                setReviewerNote(tkt.reviewer_note ?? '');
                              }}
                              className={`flex min-h-[42px] w-full flex-col justify-center gap-1 border-l-2 px-4 py-2.5 text-left transition-colors ${
                                isSel
                                  ? 'border-l-[#F7F8F8] bg-[#1D1F26]'
                                  : 'border-l-transparent bg-transparent hover:bg-[#181A20]'
                              }`}
                            >
                              <div className="flex items-center justify-between gap-2">
                                <div className="flex items-center gap-2 min-w-0">
                                  <span className="num shrink-0 text-[12px] font-medium text-[#F7F8F8]">
                                    {tkt.ticket_id}
                                  </span>
                                  <Badge tone={prio.tone}>{prio.label}</Badge>
                                  <span className="truncate text-[12px] font-medium text-[#C8CDD5]">
                                    {tkt.unit_tujuan}
                                  </span>
                                </div>
                                <span className="num shrink-0 text-[11px] text-[#62666D]">
                                  SLA {tkt.sla_target_jam}j
                                </span>
                              </div>
                              <p className="line-clamp-1 text-[12px] text-[#9BA1A6]">
                                {renderRedactedText(tkt.ringkasan_masalah)}
                              </p>
                            </button>
                          );
                        })}
                      </div>
                    </div>
                  ))
                )}
              </div>

              {/* Right Detail Panel (380px) */}
              <div className="max-h-[500px] w-[380px] shrink-0 overflow-y-auto bg-[#0F1013] p-4">
                {!selectedTicket ? (
                  <div className="flex h-full flex-col items-center justify-center text-center text-[12px] text-[#62666D]">
                    Pilih tiket di sebelah kiri untuk meninjau properti dan melakukan verifikasi.
                  </div>
                ) : (
                  <div className="space-y-4">
                    {/* Ticket Title & Status */}
                    <div className="flex items-start justify-between gap-2 border-b border-white/[0.06] pb-3">
                      <div>
                        <div className="num text-[13.5px] font-semibold text-[#F7F8F8]">
                          {selectedTicket.ticket_id}
                        </div>
                        <div className="num mt-0.5 text-[11px] text-[#62666D]">
                          {selectedTicket.session_id} ·{' '}
                          {selectedTicket.created_at.slice(0, 19).replace('T', ' ')}
                        </div>
                      </div>
                      <Badge tone={statusBadge(selectedTicket.status).tone} dot>
                        {statusBadge(selectedTicket.status).label}
                      </Badge>
                    </div>

                    {/* Clean Linear Property Rows */}
                    <div className="space-y-2 text-[12px]">
                      <div className="flex items-center justify-between">
                        <span className="text-[#62666D]">Unit Tujuan</span>
                        <span className="font-medium text-[#F7F8F8]">
                          {selectedTicket.unit_tujuan}
                        </span>
                      </div>
                      <div className="flex items-center justify-between">
                        <span className="text-[#62666D]">Prioritas &amp; SLA</span>
                        <div className="flex items-center gap-1.5">
                          <Badge tone={priorityBadge(selectedTicket.prioritas).tone}>
                            {priorityBadge(selectedTicket.prioritas).label}
                          </Badge>
                          <span className="num text-[#C8CDD5]">
                            {selectedTicket.sla_target_jam} jam kerja
                          </span>
                        </div>
                      </div>
                      <div className="flex items-center justify-between">
                        <span className="text-[#62666D]">Dimensi SERVQUAL</span>
                        <span className="text-[#C8CDD5]">{selectedTicket.dimensi_servqual}</span>
                      </div>
                      <div className="flex items-center justify-between">
                        <span className="text-[#62666D]">Sentimen IndoBERT</span>
                        <span className="num text-[#F7F8F8]">
                          {selectedTicket.sentimen} (
                          {(selectedTicket.confidence_calibrated * 100).toFixed(1)}%)
                        </span>
                      </div>
                    </div>

                    {/* Redacted Complaint */}
                    <div>
                      <div className="mb-1.5 text-[11px] font-medium text-[#62666D]">
                        Keluhan Teredaksi
                      </div>
                      <div className="rounded-[6px] border border-white/[0.06] bg-[#15161A] p-3 text-[12.5px] leading-[19px] text-[#D0D6E0]">
                        {renderRedactedText(selectedTicket.ringkasan_masalah)}
                      </div>
                    </div>

                    {/* SOP Reference */}
                    <div className="flex items-center gap-2 rounded-[6px] bg-[#16171B] px-2.5 py-2 text-[11px] text-[#C8CDD5]">
                      <BookOpen size={12.5} strokeWidth={1.5} className="shrink-0 text-[#2DD4BF]" />
                      <span className="num truncate">
                        {UNIT_SOP_MAP[selectedTicket.unit_tujuan] ?? 'SOP-07-PENGADUAN-SLA'}
                      </span>
                    </div>

                    {/* Collapsible JSON Payload */}
                    <div className="overflow-hidden rounded-[6px] border border-white/[0.06] bg-[#141519]">
                      <button
                        type="button"
                        onClick={() => setShowJson((v) => !v)}
                        className="flex w-full items-center justify-between px-3 py-2 text-[11.5px] font-medium text-[#9BA1A6] hover:bg-[#1D1F24] hover:text-[#F7F8F8]"
                      >
                        <span className="flex items-center gap-1.5">
                          <Code2 size={12.5} strokeWidth={1.5} />
                          Payload JSON
                        </span>
                        {showJson ? (
                          <ChevronDown size={13} strokeWidth={1.5} />
                        ) : (
                          <ChevronRight size={13} strokeWidth={1.5} />
                        )}
                      </button>
                      {showJson && (
                        <pre className="num max-h-44 overflow-auto border-t border-white/[0.06] bg-[#0A0B0D] p-3 text-[10.5px] leading-4 text-[#9BA1A6]">
                          {JSON.stringify(selectedTicket.payload ?? selectedTicket, null, 2)}
                        </pre>
                      )}
                    </div>

                    {/* Reviewer Controls */}
                    {selectedTicket.status === 'PENDING_HUMAN_APPROVAL' ? (
                      <div className="space-y-2.5 border-t border-white/[0.06] pt-3">
                        <label
                          htmlFor="reviewer-note"
                          className="block text-[11px] font-medium text-[#9BA1A6]"
                        >
                          Catatan Verifikator
                        </label>
                        <textarea
                          id="reviewer-note"
                          value={reviewerNote}
                          onChange={(e) => setReviewerNote(e.target.value)}
                          placeholder="Arahan tindak lanjut unit atau catatan verifikasi..."
                          className="h-[68px] w-full resize-none rounded-[6px] border border-white/[0.11] bg-[#16171B] p-2.5 text-[12px] text-[#F7F8F8] placeholder:text-[#62666D] focus:border-white/[0.22] focus:outline-none"
                        />
                        <div className="flex items-center gap-2">
                          <button
                            type="button"
                            disabled={actionBusy}
                            onClick={handleApprove}
                            className="inline-flex h-8 flex-1 items-center justify-center gap-1.5 rounded-[6px] bg-[#F7F8F8] px-3 text-[12px] font-medium text-[#08090A] transition-colors hover:bg-white disabled:opacity-40"
                          >
                            {actionBusy ? (
                              <Loader2 size={13} strokeWidth={1.75} className="animate-spin" />
                            ) : (
                              <Check size={13} strokeWidth={2} />
                            )}
                            <span>Setujui &amp; Simpan ke Memento</span>
                          </button>
                          <button
                            type="button"
                            disabled={actionBusy}
                            onClick={handleReject}
                            className="inline-flex h-8 items-center justify-center rounded-[6px] border border-white/[0.12] bg-transparent px-3 text-[12px] font-medium text-[#9BA1A6] transition-colors hover:border-[#F87171]/40 hover:bg-[#2B1416] hover:text-[#F87171] disabled:opacity-40"
                          >
                            Tolak
                          </button>
                        </div>
                      </div>
                    ) : (
                      selectedTicket.reviewer_note && (
                        <div className="rounded-[6px] border border-white/[0.06] bg-[#141519] p-2.5 text-[12px] text-[#9BA1A6]">
                          <div className="text-[10.5px] font-medium text-[#62666D]">
                            Catatan Verifikator
                          </div>
                          <p className="mt-1 text-[#D0D6E0]">{selectedTicket.reviewer_note}</p>
                        </div>
                      )
                    )}
                  </div>
                )}
              </div>
            </div>
          </section>

          {/* Bottom Section: Memento Episodic Case Memory Table */}
          <section
            ref={mementoSectionRef}
            id="memento-memory-section"
            className="overflow-hidden rounded-[8px] border border-white/[0.06] bg-[#141519]"
          >
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.06] px-4 py-3">
              <div className="flex items-center gap-2">
                <BrainCircuit size={15} strokeWidth={1.5} className="text-[#9BA1A6]" />
                <div>
                  <h2 className="text-[13.5px] font-semibold text-[#F7F8F8]">
                    Memori Episodik Memento
                  </h2>
                  <p className="text-[11.5px] text-[#62666D]">
                    Kasus terselesaikan yang dijadikan rujukan otomatis untuk keluhan serupa
                    berikutnya.
                  </p>
                </div>
              </div>
              <Badge tone="pos" mono dot>
                {mementoCounts.sql} SQLite · {mementoCounts.chroma} ChromaDB
              </Badge>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full border-collapse text-left">
                <thead>
                  <tr className="h-8 border-b border-white/[0.06] bg-[#15161A] text-[11px] font-semibold uppercase tracking-[0.05em] text-[#62666D]">
                    <th className="w-[164px] px-4">Case ID</th>
                    <th className="w-[132px] px-3">Unit</th>
                    <th className="w-[152px] px-3">Aspek Layanan</th>
                    <th className="px-3">Ringkasan Kasus</th>
                    <th className="px-4">Lesson Learned</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/[0.05] text-[12px]">
                  {mementoCases.map((c) => (
                    <tr key={c.case_id} className="align-top transition-colors hover:bg-[#181A20]">
                      <td className="num px-4 py-2.5 font-medium text-[#C8CDD5] whitespace-nowrap">
                        {c.case_id}
                      </td>
                      <td className="px-3 py-2.5 font-medium text-[#F7F8F8]">{c.unit_tujuan}</td>
                      <td className="px-3 py-2.5 text-[#9BA1A6]">{c.aspek_layanan}</td>
                      <td className="px-3 py-2.5 leading-[18px] text-[#9BA1A6]">
                        {c.problem_description}
                      </td>
                      <td className="px-4 py-2.5 leading-[18px] text-[#D0D6E0]">
                        {c.lesson_learned}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </div>
      </div>
    </div>
  );
}
