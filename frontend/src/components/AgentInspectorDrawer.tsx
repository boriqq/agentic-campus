import { useEffect, useRef } from 'react';
import {
  Activity,
  ArrowUpRight,
  BookOpen,
  BrainCircuit,
  Layers,
  ShieldAlert,
  X,
} from 'lucide-react';
import type { ChatResponse } from '../types/api';
import { Badge, type BadgeTone } from './Badge';

export interface SopCatalogItem {
  code: string;
  title: string;
  unit: string;
  samplePrompt: string;
}

export const SOP_CATALOG: SopCatalogItem[] = [
  {
    code: 'SOP-01-SALAM',
    title: 'Akses Portal SALAM, KRS & KHS',
    unit: 'PTIPD & BAK',
    samplePrompt: 'Bagaimana solusi jika portal SALAM gagal login atau error captcha saat pengisian KRS?',
  },
  {
    code: 'SOP-02-EKNOWS',
    title: 'LMS E-Knows, Presensi & Kuis',
    unit: 'PTIPD',
    samplePrompt: 'Mata kuliah saya belum muncul di E-Knows dan presensi daring tidak tercatat, apa prosedurnya?',
  },
  {
    code: 'SOP-03-WIFI-SSO',
    title: 'Jaringan WiFi Kampus & Akun SSO',
    unit: 'PTIPD',
    samplePrompt: 'Bagaimana cara aktivasi dan reset password akun SSO WiFi kampus UIN SGD?',
  },
  {
    code: 'SOP-04-LC',
    title: 'Tes TOEFL/TOAFL & Sertifikat LC',
    unit: 'Pusat Bahasa (LC)',
    samplePrompt: 'Berapa skor minimal TOEFL dan TOAFL di Pusat Bahasa LC untuk syarat sidang skripsi?',
  },
  {
    code: 'SOP-05-PERPUS',
    title: 'Peminjaman & Surat Bebas Pustaka',
    unit: 'UPT Perpustakaan',
    samplePrompt: 'Apa saja syarat berkas dan alur mengurus surat bebas pustaka untuk wisuda?',
  },
  {
    code: 'SOP-06-BAK',
    title: 'Surat Aktif, Transkrip & Cuti Akademik',
    unit: 'BAK / Fakultas',
    samplePrompt: 'Bagaimana cara mengajukan surat keterangan aktif kuliah dan berapa lama prosesnya?',
  },
  {
    code: 'SOP-07-PENGADUAN-SLA',
    title: 'Klasifikasi Prioritas, Routing & SLA',
    unit: 'BAK / Bagian Umum',
    samplePrompt: 'Bagaimana aturan klasifikasi prioritas SLA penanganan keluhan akademik di kampus?',
  },
  {
    code: 'SOP-08-SERVQUAL-IKM',
    title: 'Kerangka 5 Dimensi SERVQUAL & IKM',
    unit: 'BAK / Fakultas',
    samplePrompt: 'Bagaimana metode perhitungan Indeks Kepuasan Mahasiswa (IKM) dan 5 dimensi SERVQUAL?',
  },
];

interface AgentInspectorDrawerProps {
  data: ChatResponse | null;
  highlightedCitation: string | null;
  focusedSection: 'properties' | 'plan' | 'sources' | 'telemetry' | 'sop-catalog' | null;
  onSelectSopPrompt: (prompt: string) => void;
  onClose: () => void;
}

function sentimentTone(label?: string): BadgeTone {
  if (label === 'negatif') return 'neg';
  if (label === 'positif') return 'pos';
  return 'warn';
}

export function AgentInspectorDrawer({
  data,
  highlightedCitation,
  focusedSection,
  onSelectSopPrompt,
  onClose,
}: AgentInspectorDrawerProps) {
  const propRef = useRef<HTMLElement | null>(null);
  const planRef = useRef<HTMLElement | null>(null);
  const sourcesRef = useRef<HTMLElement | null>(null);
  const telemetryRef = useRef<HTMLElement | null>(null);
  const catalogRef = useRef<HTMLElement | null>(null);

  useEffect(() => {
    if (!focusedSection) return;
    const map: Record<string, HTMLElement | null> = {
      properties: propRef.current,
      plan: planRef.current,
      sources: sourcesRef.current ?? catalogRef.current,
      telemetry: telemetryRef.current,
      'sop-catalog': catalogRef.current ?? sourcesRef.current,
    };
    map[focusedSection]?.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }, [focusedSection, data]);

  const lat = data?.latency_ms;
  const tok = data?.token_usage;
  const totalParts = lat
    ? Math.max(
        lat.reasoning_ms + lat.retrieval_ms + lat.tool_execution_ms + lat.coordination_ms,
        1
      )
    : 1;

  const pctReasoning = lat ? (lat.reasoning_ms / totalParts) * 100 : 0;
  const pctRetrieval = lat ? (lat.retrieval_ms / totalParts) * 100 : 0;
  const pctTool = lat ? (lat.tool_execution_ms / totalParts) * 100 : 0;
  const pctCoord = lat ? (lat.coordination_ms / totalParts) * 100 : 0;

  return (
    <aside className="flex h-full w-[320px] shrink-0 flex-col border-l border-white/[0.06] bg-[#0F1013]">
      <div className="flex h-10 shrink-0 items-center justify-between border-b border-white/[0.06] px-4">
        <div className="flex items-center gap-2">
          <Activity size={14} strokeWidth={1.5} className="text-[#9BA1A6]" />
          <h2 className="text-[12.5px] font-semibold text-[#F7F8F8]">Inspeksi Agen (X-Ray)</h2>
        </div>
        <button
          type="button"
          onClick={onClose}
          aria-label="Tutup Panel Inspeksi"
          className="flex h-6 w-6 items-center justify-center rounded-[5px] text-[#62666D] transition-colors hover:bg-[#1D1F24] hover:text-[#F7F8F8]"
        >
          <X size={14} strokeWidth={1.5} />
        </button>
      </div>

      <div className="flex-1 overflow-y-auto divide-y divide-white/[0.06]">
        {!data ? (
          <div className="p-4">
            <div className="rounded-[8px] border border-white/[0.06] bg-[#141519] p-3.5">
              <div className="flex items-center gap-2 text-[12px] font-medium text-[#C8CDD5]">
                <Layers size={14} strokeWidth={1.5} className="text-[#62666D]" />
                <span>Belum ada jejak eksekusi aktif</span>
              </div>
              <p className="mt-1.5 text-[11.5px] leading-[17px] text-[#62666D]">
                Kirim pertanyaan atau pilih mode di bawah untuk melihat properti klasifikasi
                IndoBERT, rencana langkah, rujukan SOP, dan rincian latensi.
              </p>
            </div>
          </div>
        ) : (
          <>
            {/* Section 1: Properti Klasifikasi (Linear Issue Properties style) */}
            <section ref={propRef} className="px-4 py-3.5">
              <div className="mb-2.5 flex items-center justify-between">
                <h3 className="text-[11px] font-medium text-[#62666D]">Properti Klasifikasi</h3>
                <span className="num text-[10.5px] text-[#62666D]">{data.run_id}</span>
              </div>

              <div className="space-y-2 text-[12px]">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[#62666D]">Rute</span>
                  <Badge tone={data.is_blocked ? 'neg' : 'brand'} mono dot>
                    {data.route}
                  </Badge>
                </div>

                {data.sentiment && (
                  <>
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-[#62666D]">Sentimen</span>
                      <div className="flex items-center gap-1.5">
                        <Badge tone={sentimentTone(data.sentiment.label)} dot>
                          {data.sentiment.label}
                        </Badge>
                        <span className="num text-[11.5px] text-[#F7F8F8]">
                          {(data.sentiment.confidence_calibrated * 100).toFixed(1)}%
                        </span>
                      </div>
                    </div>

                    <div className="flex items-center justify-between gap-2">
                      <span className="text-[#62666D]">Unit</span>
                      <span className="truncate font-medium text-[#F7F8F8]">
                        {data.sentiment.unit_tujuan}
                      </span>
                    </div>

                    <div className="flex items-center justify-between gap-2">
                      <span className="text-[#62666D]">SERVQUAL</span>
                      <span className="num text-[11.5px] text-[#C8CDD5]">
                        {data.sentiment.dimensi_servqual}
                      </span>
                    </div>

                    <div className="flex items-center justify-between gap-2">
                      <span className="text-[#62666D]">Tindakan</span>
                      <Badge
                        tone={
                          data.sentiment.rekomendasi_tindakan === 'PERLU_DITINDAK'
                            ? 'neg'
                            : data.sentiment.rekomendasi_tindakan === 'TINJAU_MANUAL'
                              ? 'warn'
                              : 'pos'
                        }
                        mono
                      >
                        {data.sentiment.rekomendasi_tindakan}
                      </Badge>
                    </div>
                  </>
                )}

                <div className="flex items-center justify-between gap-2">
                  <span className="text-[#62666D]">Self-Corrector</span>
                  <Badge tone={data.self_correction.passed ? 'pos' : 'warn'} mono dot>
                    {data.self_correction.status} · rev {data.self_correction.revision_count}
                  </Badge>
                </div>

                {data.pii_redacted.length > 0 && (
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[#62666D]">PII Disensor</span>
                    <Badge tone="warn" mono>
                      {data.pii_redacted.join(', ')}
                    </Badge>
                  </div>
                )}

                {data.is_blocked && (
                  <div className="mt-2 flex items-start gap-2 rounded-[6px] bg-[#2B1416] p-2 text-[11px] text-[#F87171]">
                    <ShieldAlert size={13} strokeWidth={1.5} className="mt-0.5 shrink-0" />
                    <span>{data.block_reason || 'Permintaan diblokir oleh guardrail keamanan.'}</span>
                  </div>
                )}
              </div>
            </section>

            {/* Section 2: Rencana Orkestrator */}
            {(data.plan_steps.length > 0 || data.search_query) && (
              <section ref={planRef} className="px-4 py-3.5">
                <div className="mb-2 flex items-center justify-between">
                  <h3 className="text-[11px] font-medium text-[#62666D]">Rencana Orkestrator</h3>
                  {lat && (
                    <span className="num text-[10.5px] text-[#62666D]">
                      {lat.reasoning_ms.toFixed(0)} ms
                    </span>
                  )}
                </div>

                {data.search_query && (
                  <div className="mb-2.5 rounded-[6px] bg-[#15161A] px-2.5 py-2 text-[11.5px] leading-4 text-[#C8CDD5]">
                    <span className="mr-1.5 text-[10.5px] text-[#62666D]">Query:</span>
                    {data.search_query}
                  </div>
                )}

                {data.plan_steps.length > 0 && (
                  <ol className="space-y-2">
                    {data.plan_steps.map((step, idx) => (
                      <li key={idx} className="flex items-start gap-2 text-[12px] leading-[17px]">
                        <span className="num mt-0.5 flex h-4 w-4 shrink-0 items-center justify-center rounded-[4px] bg-[#1E2026] text-[10px] font-medium text-[#C8CDD5]">
                          {idx + 1}
                        </span>
                        <span className="text-[#9BA1A6]">{step}</span>
                      </li>
                    ))}
                  </ol>
                )}
              </section>
            )}

            {/* Section 3: Sumber Rujukan */}
            {(data.rag_chunks.length > 0 || data.memento_hits.length > 0) && (
              <section ref={sourcesRef} className="px-4 py-3.5">
                <div className="mb-2 flex items-center justify-between">
                  <h3 className="text-[11px] font-medium text-[#62666D]">Sumber Rujukan</h3>
                  {lat && (
                    <span className="num text-[10.5px] text-[#62666D]">
                      {lat.retrieval_ms.toFixed(0)} ms
                    </span>
                  )}
                </div>

                <div className="space-y-1.5">
                  {data.rag_chunks.map((chunk) => {
                    const isHighlighted =
                      highlightedCitation !== null &&
                      highlightedCitation.toUpperCase().includes(chunk.doc_id.toUpperCase());
                    return (
                      <div
                        key={`${chunk.doc_id}-${chunk.rank}`}
                        className={`rounded-[6px] border px-2.5 py-2 transition-colors ${
                          isHighlighted
                            ? 'border-white/[0.22] bg-[#1D1F24]'
                            : 'border-white/[0.06] bg-[#141519]'
                        }`}
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className="num flex items-center gap-1.5 text-[11px] font-medium text-[#C8CDD5]">
                            <BookOpen size={11.5} strokeWidth={1.5} className="text-[#2DD4BF]" />
                            {chunk.doc_id}
                          </span>
                          <span className="num text-[11px] font-medium text-[#F7F8F8]">
                            {chunk.score.toFixed(2)}
                          </span>
                        </div>
                        <div className="mt-1 text-[11.5px] leading-4 text-[#9BA1A6]">
                          {chunk.section}
                        </div>
                      </div>
                    );
                  })}

                  {data.memento_hits.map((hit) => {
                    const isHighlighted =
                      highlightedCitation !== null &&
                      highlightedCitation.toUpperCase().includes(hit.case_id.toUpperCase());
                    return (
                      <div
                        key={hit.case_id}
                        className={`rounded-[6px] border px-2.5 py-2 transition-colors ${
                          isHighlighted
                            ? 'border-white/[0.22] bg-[#1D1F24]'
                            : 'border-white/[0.06] bg-[#141519]'
                        }`}
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className="num flex items-center gap-1.5 text-[11px] font-medium text-[#FBBF24]">
                            <BrainCircuit size={11.5} strokeWidth={1.5} />
                            {hit.case_id}
                          </span>
                          <span className="num text-[11px] font-medium text-[#F7F8F8]">
                            sim {hit.similarity.toFixed(3)}
                          </span>
                        </div>
                        <p className="mt-1 text-[11px] leading-4 text-[#9BA1A6]">
                          {hit.lesson_learned}
                        </p>
                      </div>
                    );
                  })}
                </div>
              </section>
            )}

            {/* Section 4: Telemetri */}
            {lat && tok && (
              <section ref={telemetryRef} className="px-4 py-3.5">
                <div className="mb-2 flex items-center justify-between">
                  <h3 className="text-[11px] font-medium text-[#62666D]">Telemetri</h3>
                  <span className="num text-[11.5px] font-semibold text-[#F7F8F8]">
                    {(lat.total_ms / 1000).toFixed(2)} dtk · {tok.total_tokens.toLocaleString('id-ID')} tok
                  </span>
                </div>

                {/* Stacked 6px bar */}
                <div className="flex h-[6px] w-full overflow-hidden rounded-[3px] bg-[#1A1C22]">
                  {pctReasoning > 0 && (
                    <div
                      style={{ width: `${pctReasoning}%`, backgroundColor: '#F7F8F8' }}
                      title={`Reasoning: ${lat.reasoning_ms.toFixed(0)} ms`}
                    />
                  )}
                  {pctRetrieval > 0 && (
                    <div
                      style={{ width: `${pctRetrieval}%`, backgroundColor: '#30A46C' }}
                      title={`Retrieval: ${lat.retrieval_ms.toFixed(0)} ms`}
                    />
                  )}
                  {pctTool > 0 && (
                    <div
                      style={{ width: `${pctTool}%`, backgroundColor: '#E5A00D' }}
                      title={`IndoBERT/Tool: ${lat.tool_execution_ms.toFixed(0)} ms`}
                    />
                  )}
                  {pctCoord > 0 && (
                    <div
                      style={{ width: `${pctCoord}%`, backgroundColor: '#3F424A' }}
                      title={`Koordinasi: ${lat.coordination_ms.toFixed(0)} ms`}
                    />
                  )}
                </div>

                <div className="mt-2.5 space-y-1.5 text-[11.5px]">
                  <div className="flex items-center justify-between">
                    <span className="flex items-center gap-1.5 text-[#9BA1A6]">
                      <span className="h-1.5 w-1.5 rounded-full bg-[#F7F8F8]" />
                      Reasoning ({tok.llm_calls} call)
                    </span>
                    <span className="num text-[#C8CDD5]">{lat.reasoning_ms.toFixed(0)} ms</span>
                  </div>
                  <div className="flex items-center justify-between">
                    <span className="flex items-center gap-1.5 text-[#9BA1A6]">
                      <span className="h-1.5 w-1.5 rounded-full bg-[#30A46C]" />
                      Hybrid RAG + Rerank
                    </span>
                    <span className="num text-[#C8CDD5]">{lat.retrieval_ms.toFixed(0)} ms</span>
                  </div>
                  <div className="flex items-center justify-between">
                    <span className="flex items-center gap-1.5 text-[#9BA1A6]">
                      <span className="h-1.5 w-1.5 rounded-full bg-[#E5A00D]" />
                      IndoBERT-v2 / Tool
                    </span>
                    <span className="num text-[#C8CDD5]">{lat.tool_execution_ms.toFixed(0)} ms</span>
                  </div>
                  <div className="flex items-center justify-between">
                    <span className="flex items-center gap-1.5 text-[#9BA1A6]">
                      <span className="h-1.5 w-1.5 rounded-full bg-[#3F424A]" />
                      Koordinasi Graph
                    </span>
                    <span className="num text-[#C8CDD5]">{lat.coordination_ms.toFixed(0)} ms</span>
                  </div>
                </div>
              </section>
            )}
          </>
        )}

        {/* Institutional 8-SOP Quick Reference Index */}
        <section ref={catalogRef} className="px-4 py-3.5">
          <div className="mb-2 flex items-center justify-between">
            <h3 className="text-[11px] font-medium text-[#62666D]">Basis Pengetahuan SOP (8)</h3>
            <span className="num text-[10.5px] text-[#62666D]">124 chunks</span>
          </div>
          <div className="space-y-1">
            {SOP_CATALOG.map((sop) => (
              <button
                key={sop.code}
                type="button"
                onClick={() => onSelectSopPrompt(sop.samplePrompt)}
                className="group flex w-full items-center justify-between gap-2 rounded-[5px] px-2 py-1.5 text-left transition-colors hover:bg-[#16171B]"
              >
                <div className="min-w-0">
                  <div className="num text-[10.5px] font-medium text-[#C8CDD5] group-hover:text-[#F7F8F8]">
                    {sop.code}
                  </div>
                  <div className="truncate text-[11px] text-[#62666D] group-hover:text-[#9BA1A6]">
                    {sop.title}
                  </div>
                </div>
                <ArrowUpRight
                  size={12}
                  strokeWidth={1.5}
                  className="shrink-0 text-[#62666D] opacity-0 transition-opacity group-hover:opacity-100 group-hover:text-[#F7F8F8]"
                />
              </button>
            ))}
          </div>
        </section>
      </div>
    </aside>
  );
}
