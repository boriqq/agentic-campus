import { useEffect, useRef, useState } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import {
  ChevronRight,
  Download,
  FileSpreadsheet,
  FileText,
  Loader2,
  Upload,
} from 'lucide-react';
import { generatePolicyReport, runAnalyticsBatch } from '../lib/api';
import type {
  AnalyticsBatchResponse,
  GroupBreakdownRow,
  PolicyReportResponse,
} from '../types/api';
import { Badge, type BadgeTone } from '../components/Badge';

interface AnalyticsScreenProps {
  batchData: AnalyticsBatchResponse | null;
  policyReport: PolicyReportResponse | null;
  useMemento: boolean;
  onBatchLoaded: (data: AnalyticsBatchResponse) => void;
  onPolicyLoaded: (report: PolicyReportResponse) => void;
}

type AnalyticsSectionId = 'summary' | 'complaints' | 'policy';

function gradeTone(grade: string): BadgeTone {
  if (grade.startsWith('A') || grade.startsWith('B')) return 'pos';
  return 'warn';
}

function StackedHorizontalBarCard({
  title,
  subtitle,
  rows,
  labelKey,
}: {
  title: string;
  subtitle: string;
  rows: GroupBreakdownRow[];
  labelKey: 'unit_tujuan' | 'dimensi_servqual';
}) {
  const [hovered, setHovered] = useState<{
    label: string;
    positif: number;
    netral: number;
    negatif: number;
    total: number;
  } | null>(null);

  return (
    <div className="rounded-[8px] border border-white/[0.06] bg-[#141519] p-4">
      <div className="mb-3.5 flex items-start justify-between gap-2">
        <div>
          <h2 className="text-[13.5px] font-semibold text-[#F7F8F8]">{title}</h2>
          <p className="mt-0.5 text-[11.5px] text-[#62666D]">{subtitle}</p>
        </div>
        <div className="flex shrink-0 items-center gap-2.5 text-[11px] text-[#9BA1A6]">
          <span className="flex items-center gap-1">
            <span className="h-2 w-2 rounded-[2px] bg-[#30A46C]" />
            Positif
          </span>
          <span className="flex items-center gap-1">
            <span className="h-2 w-2 rounded-[2px] bg-[#D99B26]" />
            Netral
          </span>
          <span className="flex items-center gap-1">
            <span className="h-2 w-2 rounded-[2px] bg-[#DC4C4C]" />
            Negatif
          </span>
        </div>
      </div>

      <div className="relative">
        <div className="space-y-2.5">
          {rows.map((r) => {
            const label = String(r[labelKey] ?? '-');
            const tot = Math.max(r.total, 1);
            const wPos = (r.positif / tot) * 100;
            const wNet = (r.netral / tot) * 100;
            const wNeg = (r.negatif / tot) * 100;

            return (
              <div
                key={label}
                onMouseEnter={() =>
                  setHovered({
                    label,
                    positif: r.positif,
                    netral: r.netral,
                    negatif: r.negatif,
                    total: r.total,
                  })
                }
                onMouseLeave={() => setHovered(null)}
                className="flex items-center gap-3"
              >
                <div
                  className="w-[124px] shrink-0 truncate text-[12px] font-medium text-[#C8CDD5]"
                  title={label}
                >
                  {label}
                </div>
                <div className="relative flex h-4 flex-1 overflow-hidden rounded-[3px] bg-[#1E2026]">
                  {[25, 50, 75].map((pct) => (
                    <span
                      key={pct}
                      style={{ left: `${pct}%` }}
                      className="pointer-events-none absolute top-0 bottom-0 z-10 w-px bg-white/[0.05]"
                    />
                  ))}
                  {wPos > 0 && (
                    <div
                      style={{ width: `${wPos}%`, backgroundColor: '#30A46C' }}
                      className="h-full transition-all"
                      title={`Positif: ${r.positif} (${wPos.toFixed(1)}%)`}
                    />
                  )}
                  {wNet > 0 && (
                    <div
                      style={{ width: `${wNet}%`, backgroundColor: '#D99B26' }}
                      className="h-full transition-all"
                      title={`Netral: ${r.netral} (${wNet.toFixed(1)}%)`}
                    />
                  )}
                  {wNeg > 0 && (
                    <div
                      style={{ width: `${wNeg}%`, backgroundColor: '#DC4C4C' }}
                      className="h-full transition-all"
                      title={`Negatif: ${r.negatif} (${wNeg.toFixed(1)}%)`}
                    />
                  )}
                </div>
                <div className="num w-[46px] shrink-0 text-right text-[11px] text-[#62666D]">
                  n={r.total}
                </div>
              </div>
            );
          })}
        </div>

        <div className="mt-2 flex items-center gap-3">
          <div className="w-[124px] shrink-0" />
          <div className="num flex flex-1 justify-between border-t border-white/[0.05] pt-1 text-[10px] text-[#62666D]">
            <span>0%</span>
            <span>25%</span>
            <span>50%</span>
            <span>75%</span>
            <span>100%</span>
          </div>
          <div className="w-[46px] shrink-0" />
        </div>
      </div>

      <div className="mt-2.5 flex h-5 items-center justify-between border-t border-white/[0.05] pt-2 text-[11px] text-[#62666D]">
        {hovered ? (
          <>
            <span className="font-medium text-[#F7F8F8]">{hovered.label}</span>
            <span className="num text-[#9BA1A6]">
              Pos {hovered.positif} (
              {((hovered.positif / Math.max(hovered.total, 1)) * 100).toFixed(1)}%) · Net{' '}
              {hovered.netral} ({((hovered.netral / Math.max(hovered.total, 1)) * 100).toFixed(1)}
              %) · Neg {hovered.negatif} (
              {((hovered.negatif / Math.max(hovered.total, 1)) * 100).toFixed(1)}%)
            </span>
          </>
        ) : (
          <span>Arahkan kursor pada batang untuk melihat rincian jumlah aktual.</span>
        )}
      </div>
    </div>
  );
}

export function AnalyticsScreen({
  batchData,
  policyReport,
  useMemento,
  onBatchLoaded,
  onPolicyLoaded,
}: AnalyticsScreenProps) {
  const [loadingBatch, setLoadingBatch] = useState(false);
  const [loadingPolicy, setLoadingPolicy] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [activeSection, setActiveSection] = useState<AnalyticsSectionId>('summary');

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const summaryRef = useRef<HTMLDivElement | null>(null);
  const complaintsRef = useRef<HTMLElement | null>(null);
  const policyRef = useRef<HTMLElement | null>(null);

  useEffect(() => {
    if (!batchData) {
      loadDefaultBatch();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  async function loadDefaultBatch() {
    setLoadingBatch(true);
    setErrorMsg(null);
    try {
      const res = await runAnalyticsBatch(null, false);
      onBatchLoaded(res);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Gagal memuat analisis batch.');
    } finally {
      setLoadingBatch(false);
    }
  }

  async function handleFileUpload(file: File) {
    setLoadingBatch(true);
    setErrorMsg(null);
    try {
      const res = await runAnalyticsBatch(file);
      onBatchLoaded(res);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Gagal memproses file CSV unggahan.');
    } finally {
      setLoadingBatch(false);
      if (fileInputRef.current) fileInputRef.current.value = '';
    }
  }

  async function handleGeneratePolicy() {
    setLoadingPolicy(true);
    setErrorMsg(null);
    setActiveSection('policy');
    setTimeout(() => {
      policyRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }, 40);
    try {
      const res = await generatePolicyReport(useMemento);
      onPolicyLoaded(res);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Gagal menyusun laporan kebijakan AI.');
    } finally {
      setLoadingPolicy(false);
    }
  }

  function handleDownloadReport() {
    if (!policyReport) return;
    const blob = new Blob([policyReport.markdown], { type: 'text/markdown;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'laporan_kebijakan_agentic_campus.md';
    a.click();
    URL.revokeObjectURL(url);
  }

  function scrollToSection(id: AnalyticsSectionId) {
    setActiveSection(id);
    const map: Record<AnalyticsSectionId, HTMLElement | null> = {
      summary: summaryRef.current,
      complaints: complaintsRef.current,
      policy: policyRef.current,
    };
    map[id]?.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }

  const kpi = batchData?.kpi;

  return (
    <div className="flex h-full min-h-0 flex-1 flex-col overflow-hidden">
      {/* Top Breadcrumb Bar (h-11) */}
      <header className="flex h-11 shrink-0 items-center justify-between border-b border-white/[0.06] px-5">
        <div className="flex items-center gap-1.5 text-[12.5px]">
          <span className="text-[#62666D]">Analitik</span>
          <ChevronRight size={13} strokeWidth={1.5} className="text-[#62666D]" />
          <span className="num font-medium text-[#F7F8F8]">
            {kpi
              ? `${kpi.source_name} (${kpi.total_reviews} ulasan)`
              : 'Dataset_UIN_clean.csv (510 ulasan)'}
          </span>
        </div>

        {kpi && (
          <span className="num text-[11.5px] text-[#62666D]">
            Inferensi batch {(kpi.latency_ms / 1000).toFixed(2)} dtk
          </span>
        )}
      </header>

      {/* Sub-Header Section Pills + Actions (h-11) */}
      <div className="flex h-11 shrink-0 items-center justify-between border-b border-white/[0.06] px-5">
        <div className="flex items-center gap-1">
          {(
            [
              { id: 'summary', label: 'Ringkasan' },
              { id: 'complaints', label: 'Keluhan Prioritas 10' },
              { id: 'policy', label: 'Laporan Kebijakan' },
            ] as const
          ).map((pill) => {
            const active = activeSection === pill.id;
            return (
              <button
                key={pill.id}
                type="button"
                onClick={() => scrollToSection(pill.id)}
                className={`inline-flex h-7 items-center rounded-full px-3 text-[12px] font-medium transition-colors ${
                  active
                    ? 'bg-[#25272E] text-[#F7F8F8]'
                    : 'text-[#9BA1A6] hover:bg-[#1D1F24] hover:text-[#F7F8F8]'
                }`}
              >
                {pill.label}
              </button>
            );
          })}
        </div>

        <div className="flex items-center gap-2">
          <input
            ref={fileInputRef}
            type="file"
            accept=".csv"
            className="hidden"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) handleFileUpload(f);
            }}
          />
          <button
            type="button"
            disabled={loadingBatch}
            onClick={() => fileInputRef.current?.click()}
            className="inline-flex h-7 items-center gap-1.5 rounded-[6px] border border-white/[0.12] bg-[#16171B] px-2.5 text-[12px] font-medium text-[#C8CDD5] transition-colors hover:bg-[#1D1F24] hover:text-[#F7F8F8] disabled:opacity-40"
          >
            <Upload size={13} strokeWidth={1.5} />
            <span>Unggah CSV</span>
          </button>

          <button
            type="button"
            disabled={loadingPolicy || loadingBatch}
            onClick={handleGeneratePolicy}
            className="inline-flex h-7 items-center gap-1.5 rounded-[6px] bg-[#F7F8F8] px-3 text-[12px] font-medium text-[#08090A] transition-colors hover:bg-white disabled:opacity-40"
          >
            {loadingPolicy ? (
              <Loader2 size={13} strokeWidth={1.75} className="animate-spin" />
            ) : (
              <FileText size={13} strokeWidth={1.75} />
            )}
            <span>Susun Laporan Kebijakan</span>
          </button>
        </div>
      </div>

      <div className="flex-1 overflow-y-auto p-6">
        <div className="mx-auto max-w-[1280px] space-y-5">
          {errorMsg && (
            <div className="rounded-[8px] bg-[#2B1416] px-4 py-2.5 text-[12.5px] text-[#F87171]">
              {errorMsg}
            </div>
          )}

          {loadingBatch && !batchData ? (
            <div className="flex flex-col items-center justify-center rounded-[8px] border border-white/[0.06] bg-[#141519] py-20 text-center">
              <Loader2 size={20} strokeWidth={1.5} className="animate-spin text-[#F7F8F8]" />
              <p className="mt-3 text-[13px] font-medium text-[#F7F8F8]">
                Menjalankan inferensi batch IndoBERT-v2 pada 510 ulasan mahasiswa...
              </p>
              <p className="mt-1 text-[12px] text-[#62666D]">
                Menghitung probabilitas terkalibrasi, dimensi SERVQUAL, dan IKM proksi.
              </p>
            </div>
          ) : batchData && kpi ? (
            <>
              {/* Section 1: Summary KPIs & Stacked Charts */}
              <div ref={summaryRef} className="space-y-4">
                <div className="grid grid-cols-4 gap-3">
                  <div className="rounded-[8px] border border-white/[0.06] bg-[#141519] p-4">
                    <div className="text-[11.5px] font-medium text-[#9BA1A6]">
                      Total Ulasan Dianalisis
                    </div>
                    <div className="num mt-1.5 text-[24px] font-semibold leading-7 text-[#F7F8F8]">
                      {kpi.total_reviews.toLocaleString('id-ID')}
                    </div>
                    <div className="num mt-1.5 text-[11px] text-[#62666D]">
                      IndoBERT-v2 · T=2.1046
                    </div>
                  </div>

                  <div className="rounded-[8px] border border-white/[0.06] bg-[#141519] p-4">
                    <div className="text-[11.5px] font-medium text-[#9BA1A6]">
                      Proporsi Sentimen Negatif
                    </div>
                    <div className="num mt-1.5 text-[24px] font-semibold leading-7 text-[#F87171]">
                      {kpi.negative_pct.toFixed(1)}%
                    </div>
                    <div className="num mt-1.5 text-[11px] text-[#62666D]">
                      {kpi.negative_count} neg · {kpi.neutral_count} net · {kpi.positive_count} pos
                    </div>
                  </div>

                  <div className="rounded-[8px] border border-white/[0.06] bg-[#141519] p-4">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-[11.5px] font-medium text-[#9BA1A6]">
                        Indeks Kepuasan (IKM Proksi)
                      </span>
                      <Badge tone={gradeTone(kpi.ikm_grade)} dot>
                        Mutu {kpi.ikm_grade.split(' ')[0]}
                      </Badge>
                    </div>
                    <div className="num mt-1.5 text-[24px] font-semibold leading-7 text-[#F7F8F8]">
                      {kpi.ikm_proxy.toFixed(2)}
                    </div>
                    <div className="num mt-1.5 text-[11px] text-[#62666D]">
                      Likert {kpi.avg_likert_proxy.toFixed(2)} / 5.00 · Mutu {kpi.ikm_grade}
                    </div>
                  </div>

                  <div className="rounded-[8px] border border-white/[0.06] bg-[#141519] p-4">
                    <div className="text-[11.5px] font-medium text-[#9BA1A6]">
                      Eskalasi / Tinjau Manual
                    </div>
                    <div className="num mt-1.5 text-[24px] font-semibold leading-7 text-[#F7F8F8]">
                      {kpi.escalation_count}
                      <span className="text-[16px] font-normal text-[#62666D]">
                        {' '}
                        / {kpi.manual_review_count}
                      </span>
                    </div>
                    <div className="mt-1.5 text-[11px] text-[#62666D]">
                      PERLU_DITINDAK vs TINJAU_MANUAL (&lt;0.75)
                    </div>
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-3.5">
                  <StackedHorizontalBarCard
                    title="Distribusi Sentimen per Unit Layanan"
                    subtitle="Diurutkan berdasarkan jumlah keluhan negatif terbanyak"
                    rows={batchData.by_unit}
                    labelKey="unit_tujuan"
                  />
                  <StackedHorizontalBarCard
                    title="Pemetaan 5 Dimensi SERVQUAL"
                    subtitle="Proporsi sentimen berdasarkan indikator kualitas layanan"
                    rows={batchData.by_servqual}
                    labelKey="dimensi_servqual"
                  />
                </div>
              </div>

              {/* Section 2: Top-10 Priority Negative Complaints Table */}
              <section
                ref={complaintsRef}
                className="overflow-hidden rounded-[8px] border border-white/[0.06] bg-[#141519]"
              >
                <div className="flex items-center justify-between border-b border-white/[0.06] px-4 py-3">
                  <div className="flex items-center gap-2">
                    <FileSpreadsheet size={15} strokeWidth={1.5} className="text-[#9BA1A6]" />
                    <h2 className="text-[13.5px] font-semibold text-[#F7F8F8]">
                      10 Keluhan Negatif Prioritas Tinggi
                    </h2>
                  </div>
                  <span className="text-[11px] text-[#62666D]">
                    Prioritas darurat &amp; keyakinan terkalibrasi tertinggi
                  </span>
                </div>

                <div className="overflow-x-auto">
                  <table className="w-full border-collapse text-left">
                    <thead>
                      <tr className="h-8 border-b border-white/[0.06] bg-[#15161A] text-[11px] font-semibold uppercase tracking-[0.05em] text-[#62666D]">
                        <th className="w-[44px] px-4">No</th>
                        <th className="w-[152px] px-3">Unit</th>
                        <th className="px-3">Keluhan</th>
                        <th className="w-[120px] px-3">Dimensi</th>
                        <th className="w-[136px] px-3">Keyakinan</th>
                        <th className="w-[76px] px-4 text-right">SLA</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-white/[0.05] text-[12px]">
                      {batchData.top_10_priority_complaints.map((item, idx) => (
                        <tr
                          key={`${item.id}-${idx}`}
                          className="align-top transition-colors hover:bg-[#181A20]"
                        >
                          <td className="num px-4 py-2.5 text-[#62666D]">{idx + 1}</td>
                          <td className="px-3 py-2.5">
                            <div className="font-medium text-[#F7F8F8]">{item.unit_tujuan}</div>
                            <div className="mt-0.5">
                              <Badge
                                tone={item.prioritas === 'HIGH' ? 'neg' : 'warn'}
                                mono
                              >
                                {item.prioritas}
                              </Badge>
                            </div>
                          </td>
                          <td className="px-3 py-2.5 leading-[18px] text-[#D0D6E0]">
                            {item.teks}
                          </td>
                          <td className="px-3 py-2.5 text-[#9BA1A6]">{item.dimensi_servqual}</td>
                          <td className="px-3 py-2.5">
                            <div className="flex items-center gap-2">
                              <div className="h-[3px] w-[40px] overflow-hidden rounded-full bg-[#24262E]">
                                <div
                                  style={{
                                    width: `${Math.min(item.confidence_calibrated * 100, 100)}%`,
                                  }}
                                  className="h-full rounded-full bg-[#E5484D]"
                                />
                              </div>
                              <span className="num text-[11.5px] font-medium text-[#F7F8F8]">
                                {(item.confidence_calibrated * 100).toFixed(1)}%
                              </span>
                            </div>
                          </td>
                          <td className="num px-4 py-2.5 text-right font-medium text-[#C8CDD5] whitespace-nowrap">
                            {item.sla_target_jam} jam
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </section>

              {/* Section 3: Policy Report Preview Card */}
              <section
                ref={policyRef}
                className="overflow-hidden rounded-[8px] border border-white/[0.06] bg-[#141519]"
              >
                <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/[0.06] px-5 py-3.5">
                  <div className="flex items-center gap-2">
                    <FileText size={15} strokeWidth={1.5} className="text-[#9BA1A6]" />
                    <div>
                      <h2 className="text-[13.5px] font-semibold text-[#F7F8F8]">
                        Pratinjau Laporan Kebijakan
                      </h2>
                      <p className="text-[11.5px] text-[#62666D]">
                        Rute ADMIN_ANALYTICS merujuk{' '}
                        <span className="num text-[#C8CDD5]">SOP-07-PENGADUAN-SLA</span> &amp;{' '}
                        <span className="num text-[#C8CDD5]">SOP-08-SERVQUAL-IKM</span>
                      </p>
                    </div>
                  </div>

                  {policyReport && (
                    <div className="flex items-center gap-2.5">
                      <span className="num text-[11px] text-[#62666D]">
                        {(policyReport.latency_ms.total_ms / 1000).toFixed(2)} dtk ·{' '}
                        {policyReport.token_usage.total_tokens} tok
                      </span>
                      <button
                        type="button"
                        onClick={handleDownloadReport}
                        className="inline-flex h-7 items-center gap-1.5 rounded-[6px] border border-white/[0.12] bg-[#16171B] px-2.5 text-[12px] font-medium text-[#C8CDD5] transition-colors hover:bg-[#1D1F24] hover:text-[#F7F8F8]"
                      >
                        <Download size={13} strokeWidth={1.5} />
                        <span>Unduh .md</span>
                      </button>
                    </div>
                  )}
                </div>

                {loadingPolicy ? (
                  <div className="flex items-center justify-center py-14 text-[12.5px] text-[#9BA1A6]">
                    <Loader2 size={15} strokeWidth={1.5} className="mr-2 animate-spin text-[#F7F8F8]" />
                    Menyusun draf laporan kebijakan berbasis SOP-07 &amp; SOP-08...
                  </div>
                ) : policyReport ? (
                  <div className="px-8 py-6">
                    {policyReport.citations.length > 0 && (
                      <div className="mb-5 flex flex-wrap items-center gap-1.5">
                        {policyReport.citations.map((c) => {
                          const [docCode, ...rest] = c.split('|');
                          const sectionTitle = rest.join('|').trim();
                          return (
                            <span
                              key={c}
                              className="inline-flex items-center gap-1.5 rounded-[4px] bg-[#1E2026] px-2 py-0.5 text-[11px] leading-4 text-[#C8CDD5]"
                            >
                              <span className="num font-medium text-[#F7F8F8]">
                                {docCode.trim()}
                              </span>
                              {sectionTitle && (
                                <>
                                  <span className="text-[#62666D]">·</span>
                                  <span className="text-[#9BA1A6]">{sectionTitle}</span>
                                </>
                              )}
                            </span>
                          );
                        })}
                      </div>
                    )}
                    <div className="policy-prose max-w-none">
                      <ReactMarkdown remarkPlugins={[remarkGfm]}>
                        {policyReport.markdown}
                      </ReactMarkdown>
                    </div>
                  </div>
                ) : (
                  <div className="px-8 py-12 text-center">
                    <p className="text-[13px] font-medium text-[#C8CDD5]">
                      Laporan kebijakan belum disusun untuk sesi ini.
                    </p>
                    <p className="mt-1 text-[12px] text-[#62666D]">
                      Klik tombol <strong className="text-[#F7F8F8]">Susun Laporan Kebijakan</strong>{' '}
                      di kanan atas untuk menyintesis rekomendasi perbaikan per unit layanan.
                    </p>
                  </div>
                )}
              </section>
            </>
          ) : null}
        </div>
      </div>
    </div>
  );
}
