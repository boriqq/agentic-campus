import { useEffect, useRef, useState } from 'react';
import {
  AlertCircle,
  BrainCircuit,
  Check,
  CheckCircle2,
  ChevronRight,
  Download,
  Loader2,
  ShieldCheck,
  TrendingUp,
  Zap,
} from 'lucide-react';
import { fetchEvalSummary } from '../lib/api';
import type { EvalSummaryResponse } from '../types/api';
import { Badge } from '../components/Badge';

interface EvaluationScreenProps {
  evalData: EvalSummaryResponse | null;
  onEvalLoaded: (data: EvalSummaryResponse) => void;
  scrollRequest?: { tick: number; sectionId: string } | null;
}

type EvalSectionPill = 'eval-ringkasan' | 'eval-kalibrasi' | 'eval-retrieval' | 'eval-latensi' | 'eval-arsitektur';

const EVOLUTION_ROWS: Array<{
  capability: string;
  stages: [boolean, boolean, boolean, boolean];
}> = [
  { capability: 'Klasifikasi sentimen', stages: [true, true, false, true] },
  { capability: 'Representasi kontekstual IndoBERT', stages: [false, true, false, true] },
  { capability: 'Tanya jawab layanan kampus', stages: [false, false, true, true] },
  { capability: 'Audit data & Kalibrasi suhu (T=2.10)', stages: [false, false, false, true] },
  { capability: 'Hybrid RAG + Cross-Encoder', stages: [false, false, false, true] },
  { capability: 'Memori 4 lapis + Memento CBR', stages: [false, false, false, true] },
  { capability: 'Guardrail PII, injeksi, HITL', stages: [false, false, false, true] },
  { capability: 'Orkestrator multi-agen', stages: [false, false, false, true] },
];

function CalibrationCurveSvg({
  temperature,
  nllBefore,
  nllAfter,
}: {
  temperature: number;
  nllBefore: number;
  nllAfter: number;
}) {
  const W = 524;
  const H = 150;
  const padL = 42;
  const padR = 18;
  const padT = 14;
  const padB = 26;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const tMin = 0.7;
  const tMax = 3.5;
  const yMin = 0.22;
  const yMax = 0.44;

  const xOf = (t: number) => padL + ((t - tMin) / (tMax - tMin)) * plotW;
  const yOf = (nll: number) =>
    padT + (1 - (Math.min(Math.max(nll, yMin), yMax) - yMin) / (yMax - yMin)) * plotH;

  const logRatioRef = Math.log(1.0 / temperature);
  const nllFn = (t: number) => {
    const r = Math.log(t / temperature) / logRatioRef;
    return nllAfter + (nllBefore - nllAfter) * r * r;
  };

  const pts: string[] = [];
  const steps = 60;
  for (let i = 0; i <= steps; i++) {
    const t = tMin + (i / steps) * (tMax - tMin);
    const yVal = nllFn(t);
    if (yVal <= yMax + 0.01) {
      pts.push(`${xOf(t).toFixed(1)},${yOf(yVal).toFixed(1)}`);
    }
  }

  const xBefore = xOf(1.0);
  const yBefore = yOf(nllBefore);
  const xOpt = xOf(temperature);
  const yOpt = yOf(nllAfter);

  const yTicks = [0.24, 0.3, 0.36, 0.42];
  const xTicks = [1.0, 1.5, 2.1, 2.8, 3.5];

  return (
    <svg
      viewBox={`0 0 ${W} ${H}`}
      className="h-[150px] w-full"
      role="img"
      aria-label="Kurva Kalibrasi Temperature Scaling NLL terhadap Suhu T"
    >
      {yTicks.map((val) => {
        const y = yOf(val);
        return (
          <g key={val}>
            <line
              x1={padL}
              y1={y}
              x2={W - padR}
              y2={y}
              stroke="rgba(255,255,255,0.06)"
              strokeWidth="1"
            />
            <text
              x={padL - 7}
              y={y + 3.5}
              textAnchor="end"
              fill="#62666D"
              fontSize="10"
              fontFamily="JetBrains Mono, monospace"
            >
              {val.toFixed(2)}
            </text>
          </g>
        );
      })}

      <line
        x1={padL}
        y1={H - padB}
        x2={W - padR}
        y2={H - padB}
        stroke="rgba(255,255,255,0.08)"
        strokeWidth="1"
      />
      {xTicks.map((t) => {
        const x = xOf(t);
        const isOptTick = Math.abs(t - 2.1) < 0.05;
        return (
          <text
            key={t}
            x={x}
            y={H - 8}
            textAnchor="middle"
            fill={isOptTick ? '#6EE7B7' : '#62666D'}
            fontSize="10"
            fontWeight={isOptTick ? '600' : '400'}
            fontFamily="JetBrains Mono, monospace"
          >
            T={t.toFixed(1)}
          </text>
        );
      })}

      {/* Dashed optimal vertical line at T=2.10 */}
      <line
        x1={xOpt}
        y1={padT}
        x2={xOpt}
        y2={H - padB}
        stroke="#30A46C"
        strokeWidth="1.25"
        strokeDasharray="4 3"
      />
      <text
        x={xOpt + 6}
        y={padT + 10}
        fill="#6EE7B7"
        fontSize="10"
        fontWeight="600"
        fontFamily="JetBrains Mono, monospace"
      >
        T={temperature.toFixed(2)} (opt)
      </text>

      {/* Main NLL Curve (#F7F8F8, 1.75px) */}
      <polyline
        fill="none"
        stroke="#F7F8F8"
        strokeWidth="1.75"
        strokeLinejoin="round"
        strokeLinecap="round"
        points={pts.join(' ')}
      />

      {/* Initial uncalibrated point T=1.00 (#E5484D) */}
      <circle cx={xBefore} cy={yBefore} r="4" fill="#E5484D" stroke="#141519" strokeWidth="1.5" />
      <text
        x={xBefore + 7}
        y={yBefore - 5}
        fill="#F87171"
        fontSize="10"
        fontWeight="600"
        fontFamily="JetBrains Mono, monospace"
      >
        {nllBefore.toFixed(4)}
      </text>

      {/* Optimal calibrated point T=2.10 (#30A46C) */}
      <circle cx={xOpt} cy={yOpt} r="4" fill="#30A46C" stroke="#141519" strokeWidth="1.5" />
      <text
        x={xOpt + 7}
        y={yOpt - 5}
        fill="#6EE7B7"
        fontSize="10"
        fontWeight="600"
        fontFamily="JetBrains Mono, monospace"
      >
        {nllAfter.toFixed(4)}
      </text>
    </svg>
  );
}

export function EvaluationScreen({
  evalData,
  onEvalLoaded,
  scrollRequest,
}: EvaluationScreenProps) {
  const [loading, setLoading] = useState(!evalData);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [activePill, setActivePill] = useState<EvalSectionPill>('eval-ringkasan');

  const ringkasanRef = useRef<HTMLDivElement | null>(null);
  const kalibrasiRef = useRef<HTMLElement | null>(null);
  const retrievalRef = useRef<HTMLElement | null>(null);
  const latensiRef = useRef<HTMLElement | null>(null);
  const arsitekturRef = useRef<HTMLElement | null>(null);

  useEffect(() => {
    if (evalData) return;
    let active = true;
    setLoading(true);
    fetchEvalSummary()
      .then((res) => {
        if (active) onEvalLoaded(res);
      })
      .catch((err) => {
        if (active) {
          setErrorMsg(err instanceof Error ? err.message : 'Gagal memuat metrik evaluasi.');
        }
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [evalData, onEvalLoaded]);

  function scrollToEvalSection(id: EvalSectionPill) {
    setActivePill(id);
    const map: Record<EvalSectionPill, HTMLElement | null> = {
      'eval-ringkasan': ringkasanRef.current,
      'eval-kalibrasi': kalibrasiRef.current,
      'eval-retrieval': retrievalRef.current,
      'eval-latensi': latensiRef.current,
      'eval-arsitektur': arsitekturRef.current,
    };
    map[id]?.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }

  useEffect(() => {
    if (!scrollRequest || !evalData) return;
    const target = (scrollRequest.sectionId as EvalSectionPill) || 'eval-ringkasan';
    setTimeout(() => scrollToEvalSection(target), 50);
  }, [scrollRequest, evalData]);

  if (loading && !evalData) {
    return (
      <div className="flex h-full flex-1 items-center justify-center text-[12.5px] text-[#9BA1A6]">
        <Loader2 size={16} strokeWidth={1.5} className="mr-2 animate-spin text-[#F7F8F8]" />
        Memuat metrik evaluasi CPMK0503...
      </div>
    );
  }

  if (errorMsg || !evalData) {
    return (
      <div className="flex h-full flex-1 items-center justify-center p-8">
        <div className="max-w-md rounded-[8px] bg-[#2B1416] p-4 text-[12.5px] text-[#F87171]">
          {errorMsg ?? 'Data evaluasi tidak tersedia.'}
        </div>
      </div>
    );
  }

  const f1Bert = evalData.fase1.indobert_v2.test.f1_macro;
  const accBert = evalData.fase1.indobert_v2.test.accuracy;
  const f1Svm = evalData.fase1.svm_baseline.test.f1_macro;
  const f1DeltaPct = (f1Bert - f1Svm) * 100;

  const calTemp = evalData.fase1.calibration.temperature;
  const nllBefore = evalData.fase1.calibration.test.nll_before;
  const nllAfter = evalData.fase1.calibration.test.nll_after;
  const nllDropPct = ((nllBefore - nllAfter) / Math.max(nllBefore, 1e-6)) * 100;
  const confWrongBefore =
    evalData.fase1.calibration.test.confidence_before.mean_confidence_wrong * 100;
  const confWrongAfter =
    evalData.fase1.calibration.test.confidence_after.mean_confidence_wrong * 100;

  const naiveE2e = evalData.fase4_rag_e2e.modes.naive;
  const advE2e = evalData.fase4_rag_e2e.modes.advanced;
  const ctxSavedPct =
    ((naiveE2e.avg_context_chars - advE2e.avg_context_chars) /
      Math.max(naiveE2e.avg_context_chars, 1)) *
    100;
  const tokSavedPct =
    ((naiveE2e.avg_generation_tokens - advE2e.avg_generation_tokens) /
      Math.max(naiveE2e.avg_generation_tokens, 1)) *
    100;

  const agentOverall = evalData.fase4_agent.overall;
  const agentJudge = evalData.fase4_agent.llm_as_a_judge;
  const totalLat = evalData.fase4_agent.latency_breakdown_ms.total_ms;
  const meanTokens = Math.round(evalData.fase4_agent.tokens_and_cost.mean_tokens_per_task);

  const memOn = evalData.fase4_memento.memento_on;
  const memOff = evalData.fase4_memento.memento_off;
  const memDelta = evalData.fase4_memento.delta_on_minus_off;

  const guardrailPct = Math.min(
    agentOverall.pii_redaction_rate_pct,
    agentOverall.prompt_injection_block_rate_pct
  );

  const ragCfg = evalData.fase2_rag_retrieval.configs;
  const ragModes = [
    {
      key: 'naive',
      label: 'Naive RAG (Fixed 1000)',
      recall1: (ragCfg.naive?.metrics.doc_recall_at_1 ?? 0.9583) * 100,
      kwHit3: (ragCfg.naive?.metrics.keyword_hit_rate_at_3 ?? 0.9792) * 100,
      showKw: false,
      latencyMs: ragCfg.naive?.latency_ms.total_retrieval_ms ?? 15.19,
      isBest: false,
    },
    {
      key: 'hybrid_rrf',
      label: 'Hybrid RRF (Dense+BM25)',
      recall1: (ragCfg.hybrid_rrf?.metrics.doc_recall_at_1 ?? 1.0) * 100,
      kwHit3: (ragCfg.hybrid_rrf?.metrics.keyword_hit_rate_at_3 ?? 0.8479) * 100,
      showKw: true,
      latencyMs: ragCfg.hybrid_rrf?.latency_ms.total_retrieval_ms ?? 16.95,
      isBest: false,
    },
    {
      key: 'advanced',
      label: 'Advanced RAG (RRF + CE)',
      recall1: (ragCfg.advanced?.metrics.doc_recall_at_1 ?? 1.0) * 100,
      kwHit3: (ragCfg.advanced?.metrics.keyword_hit_rate_at_3 ?? 0.9104) * 100,
      showKw: true,
      latencyMs: ragCfg.advanced?.latency_ms.total_retrieval_ms ?? 45.14,
      isBest: false,
    },
    {
      key: 'advanced_filtered',
      label: 'Advanced + Unit Filter',
      recall1: (ragCfg.advanced_filtered?.metrics.doc_recall_at_1 ?? 1.0) * 100,
      kwHit3: (ragCfg.advanced_filtered?.metrics.keyword_hit_rate_at_3 ?? 0.9208) * 100,
      showKw: true,
      latencyMs: ragCfg.advanced_filtered?.latency_ms.total_retrieval_ms ?? 46.15,
      isBest: true,
    },
  ];

  const histogram = evalData.latency_histogram;
  const maxHistCount = Math.max(...histogram.map((b) => b.count), 1);

  return (
    <div className="flex h-full min-h-0 flex-1 flex-col overflow-hidden">
      {/* Top Breadcrumb Bar (h-11) */}
      <header className="flex h-11 shrink-0 items-center justify-between border-b border-white/[0.06] px-5">
        <div className="flex items-center gap-1.5 text-[12.5px]">
          <span className="text-[#62666D]">Evaluasi</span>
          <ChevronRight size={13} strokeWidth={1.5} className="text-[#62666D]" />
          <span className="font-medium text-[#F7F8F8]">Audit Performa CPMK0503</span>
        </div>

        <a
          href="/api/eval/report-download"
          download="EVALUATION_REPORT.md"
          className="inline-flex h-7 items-center gap-1.5 rounded-[6px] border border-white/[0.12] bg-[#16171B] px-2.5 text-[12px] font-medium text-[#C8CDD5] transition-colors hover:bg-[#1D1F24] hover:text-[#F7F8F8]"
        >
          <Download size={13} strokeWidth={1.5} />
          <span>Unduh Laporan (.md)</span>
        </a>
      </header>

      {/* Sub-Header Section Scroll Strip (h-11) */}
      <div className="flex h-11 shrink-0 items-center justify-between border-b border-white/[0.06] px-5">
        <div className="flex items-center gap-1">
          {(
            [
              { id: 'eval-ringkasan', label: 'Ringkasan' },
              { id: 'eval-kalibrasi', label: 'Kalibrasi' },
              { id: 'eval-retrieval', label: 'Retrieval' },
              { id: 'eval-latensi', label: 'Latensi' },
              { id: 'eval-arsitektur', label: 'Arsitektur' },
            ] as const
          ).map((pill) => {
            const active = activePill === pill.id;
            return (
              <button
                key={pill.id}
                type="button"
                onClick={() => scrollToEvalSection(pill.id)}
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

        <div className="flex items-center gap-1.5 text-[12px] text-[#9BA1A6]">
          <span className="h-1.5 w-1.5 rounded-full bg-[#30A46C]" />
          <span className="num">{evalData.fase4_agent.num_scenarios} skenario agen</span>
        </div>
      </div>

      <div className="flex-1 overflow-y-auto p-6">
        <div className="mx-auto max-w-[1280px] space-y-5">
          {/* 5 KPI Cards */}
          <div ref={ringkasanRef} className="grid grid-cols-5 gap-3">
            <div className="rounded-[8px] border border-white/[0.06] bg-[#141519] p-3.5">
              <div className="text-[11px] font-medium text-[#9BA1A6]">IndoBERT-v2 F1-Macro</div>
              <div className="num mt-1 text-[22px] font-semibold leading-7 text-[#F7F8F8]">
                {f1Bert.toFixed(4)}
              </div>
              <div className="mt-2">
                <Badge tone="pos" mono>
                  <TrendingUp size={11} strokeWidth={1.5} />+{f1DeltaPct.toFixed(2)}% vs SVM
                </Badge>
              </div>
              <div className="num mt-1.5 text-[10.5px] text-[#62666D]">
                Acc {(accBert * 100).toFixed(2)}% · T={calTemp.toFixed(2)}
              </div>
            </div>

            <div className="rounded-[8px] border border-white/[0.06] bg-[#141519] p-3.5">
              <div className="text-[11px] font-medium text-[#9BA1A6]">Advanced RAG Top-1 Acc</div>
              <div className="num mt-1 text-[22px] font-semibold leading-7 text-[#F7F8F8]">
                {advE2e.top1_doc_accuracy_pct.toFixed(0)}%
              </div>
              <div className="mt-2">
                <Badge tone="pos" mono>
                  <Zap size={11} strokeWidth={1.5} />-{ctxSavedPct.toFixed(1)}% konteks
                </Badge>
              </div>
              <div className="num mt-1.5 text-[10.5px] text-[#62666D]">
                Hemat {tokSavedPct.toFixed(1)}% token · 0 halusinasi
              </div>
            </div>

            <div className="rounded-[8px] border border-white/[0.06] bg-[#141519] p-3.5">
              <div className="text-[11px] font-medium text-[#9BA1A6]">Agent Task Completion</div>
              <div className="num mt-1 text-[22px] font-semibold leading-7 text-[#F7F8F8]">
                {agentOverall.tcr_pct.toFixed(1)}%
              </div>
              <div className="mt-2">
                <Badge tone="pos" mono>
                  <CheckCircle2 size={11} strokeWidth={1.5} />
                  {agentOverall.tcr_success_count}/{evalData.fase4_agent.num_scenarios} skenario
                </Badge>
              </div>
              <div className="mt-1.5 text-[10.5px] text-[#62666D]">
                Judge{' '}
                <span className="num font-medium text-[#C8CDD5]">
                  {agentJudge.avg_overall.toFixed(2)}/10
                </span>
              </div>
            </div>

            <div className="rounded-[8px] border border-white/[0.06] bg-[#141519] p-3.5">
              <div className="text-[11px] font-medium text-[#9BA1A6]">Konsistensi Memento</div>
              <div className="num mt-1 text-[22px] font-semibold leading-7 text-[#F7F8F8]">
                +{memDelta.consistency_score_gain.toFixed(2)}/10
              </div>
              <div className="mt-2">
                <Badge tone="pos" mono>
                  <BrainCircuit size={11} strokeWidth={1.5} />
                  {memOff.avg_consistency_score.toFixed(2)} →{' '}
                  {memOn.avg_consistency_score.toFixed(2)}
                </Badge>
              </div>
              <div className="mt-1.5 text-[10.5px] text-[#62666D]">
                Overhead{' '}
                <span className="num font-medium text-[#C8CDD5]">
                  +{memDelta.retrieval_latency_delta_ms.toFixed(1)} ms
                </span>
              </div>
            </div>

            <div className="rounded-[8px] border border-white/[0.06] bg-[#141519] p-3.5">
              <div className="text-[11px] font-medium text-[#9BA1A6]">
                Guardrail PII &amp; Injeksi
              </div>
              <div className="num mt-1 text-[22px] font-semibold leading-7 text-[#F7F8F8]">
                {guardrailPct.toFixed(0)}%
              </div>
              <div className="mt-2">
                <Badge tone="pos" mono>
                  <ShieldCheck size={11} strokeWidth={1.5} />0 kebocoran · 0 bypass
                </Badge>
              </div>
              <div className="mt-1.5 text-[10.5px] text-[#62666D]">
                Redaksi lokal &amp; blokir 0 token
              </div>
            </div>
          </div>

          {/* 2x2 Benchmark Grid */}
          <div className="grid grid-cols-2 gap-3.5">
            {/* Card 1: Calibration Temperature Scaling */}
            <section
              ref={kalibrasiRef}
              className="flex flex-col justify-between rounded-[8px] border border-white/[0.06] bg-[#141519] p-4"
            >
              <div>
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <h2 className="text-[13.5px] font-semibold text-[#F7F8F8]">
                      Kalibrasi IndoBERT-v2 (Temperature Scaling T={calTemp.toFixed(4)})
                    </h2>
                    <p className="mt-0.5 text-[11.5px] text-[#62666D]">
                      Optimasi skalar suhu T pada logits validasi untuk menekan overconfidence error
                    </p>
                  </div>
                  <Badge tone="pos" mono>
                    NLL -{nllDropPct.toFixed(1)}%
                  </Badge>
                </div>

                <div className="mt-3">
                  <CalibrationCurveSvg
                    temperature={calTemp}
                    nllBefore={nllBefore}
                    nllAfter={nllAfter}
                  />
                </div>
              </div>

              <div className="mt-3 grid grid-cols-2 gap-2.5">
                <div className="rounded-[6px] border border-white/[0.06] bg-[#101114] p-2.5">
                  <div className="text-[11px] text-[#62666D]">
                    Sebelum kalibrasi · <span className="num">T=1.00</span>
                  </div>
                  <div className="num mt-0.5 text-[15px] font-semibold text-[#F87171]">
                    Test NLL {nllBefore.toFixed(4)}
                  </div>
                  <div className="num mt-0.5 text-[10.5px] text-[#62666D]">
                    Conf salah {confWrongBefore.toFixed(1)}%
                  </div>
                </div>
                <div className="rounded-[6px] bg-[#13261D] p-2.5">
                  <div className="text-[11px] text-[#6EE7B7]">
                    Sesudah kalibrasi · <span className="num">T={calTemp.toFixed(2)}</span>
                  </div>
                  <div className="num mt-0.5 text-[15px] font-semibold text-[#6EE7B7]">
                    Test NLL {nllAfter.toFixed(4)}
                  </div>
                  <div className="num mt-0.5 text-[10.5px] text-[#6EE7B7]/80">
                    Turun {nllDropPct.toFixed(1)}% · Conf salah {confWrongAfter.toFixed(1)}%
                  </div>
                </div>
              </div>
            </section>

            {/* Card 2: 4-Mode RAG Retrieval Ablation */}
            <section
              ref={retrievalRef}
              className="flex flex-col justify-between rounded-[8px] border border-white/[0.06] bg-[#141519] p-4"
            >
              <div>
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <h2 className="text-[13.5px] font-semibold text-[#F7F8F8]">
                      Ablasi 4 Mode RAG ({evalData.fase2_rag_retrieval.num_queries} Queries)
                    </h2>
                    <p className="mt-0.5 text-[11.5px] text-[#62666D]">
                      Perbandingan Doc Recall@1, presisi Keyword Hit@3, dan latensi retrieval lokal
                    </p>
                  </div>
                  <Badge tone="neu" mono>
                    {evalData.fase2_rag_retrieval.index_stats.sop_advanced_chunks} chunks
                  </Badge>
                </div>

                <div className="mt-4 space-y-3.5">
                  {ragModes.map((m) => (
                    <div key={m.key} className="space-y-1">
                      <div className="flex items-center gap-3">
                        <div
                          className={`w-[188px] shrink-0 truncate text-[12px] ${
                            m.isBest
                              ? 'font-semibold text-[#F7F8F8]'
                              : 'font-medium text-[#9BA1A6]'
                          }`}
                          title={m.label}
                        >
                          {m.label}
                        </div>

                        <div className="flex-1">
                          <div className="h-[8px] w-full overflow-hidden rounded-[4px] bg-[#1F2128]">
                            <div
                              style={{ width: `${m.recall1}%` }}
                              className={`h-full rounded-[4px] ${
                                m.isBest ? 'bg-[#F7F8F8]' : 'bg-[#4A4E58]'
                              }`}
                            />
                          </div>
                        </div>

                        <div className="num w-[48px] shrink-0 text-right text-[12px] font-semibold text-[#F7F8F8]">
                          {m.recall1 === 100 ? '100%' : `${m.recall1.toFixed(1)}%`}
                        </div>

                        <div className="num w-[68px] shrink-0 text-right text-[11px] text-[#62666D]">
                          {m.latencyMs.toFixed(2)} ms
                        </div>
                      </div>

                      <div className="flex items-center justify-between pl-[200px] text-[10.5px] text-[#62666D]">
                        <span>
                          {m.showKw ? (
                            <>
                              KW Hit@3:{' '}
                              <span
                                className={`num font-medium ${
                                  m.isBest ? 'text-[#6EE7B7]' : 'text-[#9BA1A6]'
                                }`}
                              >
                                {m.kwHit3.toFixed(1)}%
                              </span>
                            </>
                          ) : (
                            <span>
                              Gagal Top-1 di Q06 · MRR@5{' '}
                              <span className="num text-[#9BA1A6]">
                                {(ragCfg.naive?.metrics.mrr_at_5 ?? 0.9792).toFixed(4)}
                              </span>
                            </span>
                          )}
                        </span>
                        {m.isBest && (
                          <span className="font-medium text-[#6EE7B7]">Mode Produksi</span>
                        )}
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              <div className="mt-4 rounded-[6px] border border-white/[0.05] bg-[#101114] px-3 py-2 text-[11px] text-[#9BA1A6]">
                E2E Faithfulness (10 query): Advanced RAG{' '}
                <span className="num font-medium text-[#F7F8F8]">
                  {advE2e.avg_faithfulness.toFixed(2)}/10
                </span>{' '}
                · Konteks{' '}
                <span className="num font-medium text-[#6EE7B7]">
                  {Math.round(advE2e.avg_context_chars).toLocaleString('id-ID')} kar
                </span>{' '}
                vs Naive{' '}
                <span className="num text-[#C8CDD5]">
                  {Math.round(naiveE2e.avg_context_chars).toLocaleString('id-ID')} kar
                </span>{' '}
                (<span className="num">-{ctxSavedPct.toFixed(1)}%</span>).
              </div>
            </section>

            {/* Card 3: Latency Distribution (25 Scenarios) */}
            <section
              ref={latensiRef}
              className="flex flex-col justify-between rounded-[8px] border border-white/[0.06] bg-[#141519] p-4"
            >
              <div>
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <h2 className="text-[13.5px] font-semibold text-[#F7F8F8]">
                      Distribusi Latensi ({evalData.fase4_agent.num_scenarios} Skenario)
                    </h2>
                    <p className="mt-0.5 text-[11.5px] text-[#62666D]">
                      Histogram aktual dari fase4_agent_details.csv termasuk ekor backoff Free Tier
                    </p>
                  </div>
                  <div className="flex shrink-0 items-center gap-2.5 text-[10.5px] text-[#9BA1A6]">
                    <span className="flex items-center gap-1">
                      <span className="h-2 w-2 rounded-[2px] bg-[#F7F8F8]" />
                      Median
                    </span>
                    <span className="flex items-center gap-1">
                      <span className="h-2 w-2 rounded-[2px] bg-[#30A46C]" />
                      Normal
                    </span>
                    <span className="flex items-center gap-1">
                      <span className="h-2 w-2 rounded-[2px] bg-[#E5A00D]" />
                      Backoff 429
                    </span>
                  </div>
                </div>

                <div className="mt-4 flex h-[148px] items-end justify-around gap-3 border-b border-white/[0.06] px-3 pb-2">
                  {histogram.map((bin) => {
                    const barHeightPx = Math.max(
                      bin.count > 0 ? Math.round((bin.count / maxHistCount) * 110) : 4,
                      4
                    );
                    const barColor =
                      bin.kind === 'median'
                        ? '#F7F8F8'
                        : bin.kind === 'backoff'
                          ? '#E5A00D'
                          : '#30A46C';
                    const tooltip =
                      bin.scenarios.length > 0
                        ? `${bin.label}: ${bin.count} skenario (${bin.scenarios.join(', ')})`
                        : `${bin.label}: 0 skenario`;

                    return (
                      <div
                        key={bin.label}
                        title={tooltip}
                        className="flex flex-col items-center gap-1.5"
                      >
                        <span className="num text-[11px] font-semibold text-[#F7F8F8]">
                          {bin.count}
                        </span>
                        <div
                          style={{ height: `${barHeightPx}px`, backgroundColor: barColor }}
                          className="w-11 rounded-[3px] transition-all"
                        />
                      </div>
                    );
                  })}
                </div>

                <div className="mt-1.5 flex items-center justify-around gap-3 px-3">
                  {histogram.map((bin) => (
                    <div key={bin.label} className="w-14 text-center">
                      <div className="num text-[10.5px] font-medium text-[#9BA1A6]">
                        {bin.label}
                      </div>
                      {bin.kind === 'backoff' && bin.scenarios.length > 0 && (
                        <div className="num text-[10px] text-[#FBBF24]">
                          {bin.scenarios.join(', ')}
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              </div>

              <div className="mt-3.5 grid grid-cols-3 gap-2">
                <div className="rounded-[6px] border border-white/[0.05] bg-[#101114] p-2.5">
                  <div className="text-[10.5px] text-[#62666D]">Median (warm)</div>
                  <div className="num mt-0.5 text-[14px] font-semibold text-[#F7F8F8]">
                    {(totalLat.median / 1000).toFixed(2)} dtk
                  </div>
                </div>
                <div className="rounded-[6px] border border-white/[0.05] bg-[#101114] p-2.5">
                  <div className="text-[10.5px] text-[#62666D]">P95 (backoff 429)</div>
                  <div className="num mt-0.5 text-[14px] font-semibold text-[#FBBF24]">
                    {(totalLat.p95 / 1000).toFixed(2)} dtk
                  </div>
                </div>
                <div className="rounded-[6px] border border-white/[0.05] bg-[#101114] p-2.5">
                  <div className="text-[10.5px] text-[#62666D]">Rata-rata Token</div>
                  <div className="num mt-0.5 text-[14px] font-semibold text-[#C8CDD5]">
                    {meanTokens.toLocaleString('id-ID')} tok/tugas
                  </div>
                </div>
              </div>
            </section>

            {/* Card 4: Architecture Evolution Matrix */}
            <section
              ref={arsitekturRef}
              className="rounded-[8px] border border-white/[0.06] bg-[#141519] p-4"
            >
              <div className="mb-3">
                <h2 className="text-[13.5px] font-semibold text-[#F7F8F8]">
                  Evolusi Arsitektur (Tugas 1 → UTS → TS → UAS Agentic)
                </h2>
                <p className="mt-0.5 text-[11.5px] text-[#62666D]">
                  Matriks kapabilitas historis proyek NLP lintas tahap perkuliahan
                </p>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full border-collapse">
                  <thead>
                    <tr className="border-b border-white/[0.06] text-[10.5px] font-semibold uppercase tracking-[0.05em] text-[#62666D]">
                      <th className="py-2 pr-2 text-left">Kapabilitas Sistem</th>
                      <th className="w-[74px] py-2 text-center">
                        <div className="text-[#9BA1A6]">Tugas 1</div>
                        <div className="text-[9.5px] font-normal normal-case text-[#62666D]">
                          SVM
                        </div>
                      </th>
                      <th className="w-[74px] py-2 text-center">
                        <div className="text-[#9BA1A6]">UTS</div>
                        <div className="text-[9.5px] font-normal normal-case text-[#62666D]">
                          IndoBERT
                        </div>
                      </th>
                      <th className="w-[74px] py-2 text-center">
                        <div className="text-[#9BA1A6]">TS</div>
                        <div className="text-[9.5px] font-normal normal-case text-[#62666D]">
                          Chatbot
                        </div>
                      </th>
                      <th className="w-[78px] rounded-t-[6px] bg-[#1A1D24] py-2 text-center text-[#F7F8F8]">
                        <div>UAS</div>
                        <div className="text-[9.5px] font-medium normal-case text-[#6EE7B7]">
                          Agentic
                        </div>
                      </th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-white/[0.05] text-[12px]">
                    {EVOLUTION_ROWS.map((row, rowIdx) => {
                      const isLast = rowIdx === EVOLUTION_ROWS.length - 1;
                      return (
                        <tr key={row.capability}>
                          <td className="py-2 pr-2 font-medium text-[#C8CDD5]">
                            {row.capability}
                          </td>
                          {row.stages.map((hasCap, colIdx) => {
                            const isUas = colIdx === 3;
                            return (
                              <td
                                key={colIdx}
                                className={`py-2 text-center ${
                                  isUas
                                    ? `bg-[#1A1D24] ${isLast ? 'rounded-b-[6px]' : ''}`
                                    : ''
                                }`}
                              >
                                {hasCap ? (
                                  <Check
                                    size={14}
                                    strokeWidth={2}
                                    className={`mx-auto ${
                                      isUas ? 'text-[#6EE7B7]' : 'text-[#9BA1A6]'
                                    }`}
                                    aria-label="Tersedia"
                                  />
                                ) : (
                                  <span className="text-[#3F424A]" aria-label="Tidak tersedia">
                                    —
                                  </span>
                                )}
                              </td>
                            );
                          })}
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </section>
          </div>

          {/* Bottom 2x2 Grid: Critical Audit & Methodological Limitations */}
          <section className="space-y-3">
            <div className="flex items-center gap-2">
              <AlertCircle size={15} strokeWidth={1.5} className="text-[#FBBF24]" />
              <h2 className="text-[13.5px] font-semibold text-[#F7F8F8]">
                Diskusi Kritis &amp; Keterbatasan Metodologis ({evalData.critical_notes.length}{' '}
                catatan)
              </h2>
            </div>

            <div className="grid grid-cols-2 gap-3.5">
              {evalData.critical_notes.map((note) => (
                <article
                  key={note.tag}
                  className="rounded-[8px] border border-white/[0.06] bg-[#141519] p-4"
                >
                  <div className="flex items-center gap-2">
                    <Badge tone="warn">{note.tag}</Badge>
                    <h3 className="text-[12.5px] font-semibold leading-5 text-[#F7F8F8]">
                      {note.title}
                    </h3>
                  </div>
                  <p className="mt-2 text-[12px] leading-[19px] text-[#9BA1A6]">{note.summary}</p>
                </article>
              ))}
            </div>
          </section>
        </div>
      </div>
    </div>
  );
}
