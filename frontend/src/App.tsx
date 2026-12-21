import { useCallback, useEffect, useState } from 'react';
import {
  Sidebar,
  type ComposerPrefillRequest,
  type InspectorFocusRequest,
} from './components/Sidebar';
import { StudentServiceScreen } from './screens/StudentServiceScreen';
import { TicketsMemoryScreen } from './screens/TicketsMemoryScreen';
import { AnalyticsScreen } from './screens/AnalyticsScreen';
import { EvaluationScreen } from './screens/EvaluationScreen';
import { fetchHealth, resetDemoDatabase, sendChatMessage } from './lib/api';
import type {
  AnalyticsBatchResponse,
  ChatTurn,
  EvalSummaryResponse,
  HealthResponse,
  NavTab,
  PolicyReportResponse,
} from './types/api';

function makeSessionId(seq: number) {
  return `uin-2026-${String(seq).padStart(2, '0')}`;
}

export function App() {
  const [activeTab, setActiveTab] = useState<NavTab>('student');
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [useMemento, setUseMemento] = useState<boolean>(true);
  const [sessionSeq, setSessionSeq] = useState<number>(1);
  const [turns, setTurns] = useState<ChatTurn[]>([]);
  const [isSending, setIsSending] = useState<boolean>(false);
  const [selectedTicketId, setSelectedTicketId] = useState<string | null>(null);

  const [composerPrefill, setComposerPrefill] = useState<ComposerPrefillRequest | null>(null);
  const [inspectorFocus, setInspectorFocus] = useState<InspectorFocusRequest | null>(null);
  const [ticketExternalQuery, setTicketExternalQuery] = useState<string>('');
  const [ticketSearchFocusTick, setTicketSearchFocusTick] = useState<number>(0);
  const [ticketMementoScrollTick, setTicketMementoScrollTick] = useState<number>(0);
  const [evalSectionScrollReq, setEvalSectionScrollReq] = useState<{
    tick: number;
    sectionId: string;
  } | null>(null);

  // Cached screen data across tab switches
  const [analyticsBatch, setAnalyticsBatch] = useState<AnalyticsBatchResponse | null>(null);
  const [policyReport, setPolicyReport] = useState<PolicyReportResponse | null>(null);
  const [evalData, setEvalData] = useState<EvalSummaryResponse | null>(null);

  const sessionId = makeSessionId(sessionSeq);

  const refreshHealth = useCallback(async () => {
    try {
      const data = await fetchHealth();
      setHealth(data);
    } catch {
      // Keep last known health if transient error occurs
    }
  }, []);

  useEffect(() => {
    refreshHealth();
  }, [refreshHealth]);

  const handleSendMessage = useCallback(
    async (message: string) => {
      const turnId = `turn-${Date.now()}`;
      const pendingTurn: ChatTurn = {
        id: turnId,
        userRaw: message,
        userRedacted: message,
        piiRedacted: [],
        timestamp: new Date().toISOString(),
        assistant: null,
      };
      setTurns((prev) => [...prev, pendingTurn]);
      setIsSending(true);

      try {
        const resp = await sendChatMessage({
          message,
          session_id: sessionId,
          use_memento: useMemento,
        });
        setTurns((prev) =>
          prev.map((t) =>
            t.id === turnId
              ? {
                  ...t,
                  userRedacted: resp.redacted_input || t.userRaw,
                  piiRedacted: resp.pii_redacted || [],
                  assistant: resp,
                }
              : t
          )
        );
        await refreshHealth();
      } catch (err) {
        const msg = err instanceof Error ? err.message : 'Terjadi kesalahan saat memproses pesan.';
        setTurns((prev) =>
          prev.map((t) => (t.id === turnId ? { ...t, error: msg } : t))
        );
      } finally {
        setIsSending(false);
      }
    },
    [sessionId, useMemento, refreshHealth]
  );

  const handleResetSession = useCallback(() => {
    setSessionSeq((n) => n + 1);
    setTurns([]);
  }, []);

  const handleNewChatSession = useCallback(() => {
    setSessionSeq((n) => n + 1);
    setTurns([]);
    setActiveTab('student');
  }, []);

  const handleResetDemoDb = useCallback(async () => {
    await resetDemoDatabase();
    setSessionSeq((n) => n + 1);
    setTurns([]);
    setSelectedTicketId(null);
    setTicketExternalQuery('');
    await refreshHealth();
  }, [refreshHealth]);

  const handleNavigateToTicket = useCallback((ticketId?: string) => {
    if (ticketId) {
      setSelectedTicketId(ticketId);
    }
    setTicketExternalQuery('');
    setActiveTab('tickets');
  }, []);

  const handleTriggerShortcut = useCallback((mode: 'sop' | 'complaint', prompt: string) => {
    setActiveTab('student');
    setComposerPrefill({
      tick: Date.now(),
      mode,
      prompt,
    });
  }, []);

  const handleOpenSopWorkspace = useCallback(() => {
    setActiveTab('student');
    setInspectorFocus({
      tick: Date.now(),
      section: 'sop-catalog',
    });
  }, []);

  const handleOpenMementoWorkspace = useCallback(() => {
    setActiveTab('tickets');
    setTicketMementoScrollTick(Date.now());
  }, []);

  const handleOpenGuardrailWorkspace = useCallback(() => {
    setActiveTab('evaluation');
    setEvalSectionScrollReq({
      tick: Date.now(),
      sectionId: 'eval-ringkasan',
    });
  }, []);

  const handleFilterUnitTickets = useCallback((unitQuery: string) => {
    setTicketExternalQuery(unitQuery);
    setActiveTab('tickets');
  }, []);

  const handleQuickSearchTickets = useCallback(() => {
    setActiveTab('tickets');
    setTicketSearchFocusTick(Date.now());
  }, []);

  return (
    <div className="flex h-screen w-screen overflow-hidden bg-[#08090A] text-[#F7F8F8]">
      <Sidebar
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        health={health}
        useMemento={useMemento}
        onToggleMemento={setUseMemento}
        sessionId={sessionId}
        onNewChatSession={handleNewChatSession}
        onResetSession={handleResetSession}
        onResetDemoDb={handleResetDemoDb}
        onTriggerShortcut={handleTriggerShortcut}
        onOpenSopWorkspace={handleOpenSopWorkspace}
        onOpenMementoWorkspace={handleOpenMementoWorkspace}
        onOpenGuardrailWorkspace={handleOpenGuardrailWorkspace}
        onFilterUnitTickets={handleFilterUnitTickets}
        onQuickSearchTickets={handleQuickSearchTickets}
        activeUnitFilter={ticketExternalQuery}
      />

      {/* Inset Rounded Main Canvas */}
      <main className="m-2 ml-0 flex min-w-0 flex-1 flex-col overflow-hidden rounded-[10px] border border-[#222327] bg-[#111215]">
        {activeTab === 'student' && (
          <StudentServiceScreen
            turns={turns}
            isSending={isSending}
            useMemento={useMemento}
            onToggleMemento={setUseMemento}
            sessionId={sessionId}
            pendingTicketsCount={health?.pending_tickets ?? 0}
            onSendMessage={handleSendMessage}
            onNavigateToTicket={handleNavigateToTicket}
            onNewSession={handleResetSession}
            composerPrefill={composerPrefill}
            inspectorFocus={inspectorFocus}
          />
        )}

        {activeTab === 'tickets' && (
          <TicketsMemoryScreen
            initialSelectedTicketId={selectedTicketId}
            externalSearchQuery={ticketExternalQuery}
            onExternalSearchChange={setTicketExternalQuery}
            searchFocusTick={ticketSearchFocusTick}
            mementoScrollTick={ticketMementoScrollTick}
            onDataMutated={refreshHealth}
          />
        )}

        {activeTab === 'analytics' && (
          <AnalyticsScreen
            batchData={analyticsBatch}
            policyReport={policyReport}
            useMemento={useMemento}
            onBatchLoaded={setAnalyticsBatch}
            onPolicyLoaded={setPolicyReport}
          />
        )}

        {activeTab === 'evaluation' && (
          <EvaluationScreen
            evalData={evalData}
            onEvalLoaded={setEvalData}
            scrollRequest={evalSectionScrollReq}
          />
        )}
      </main>
    </div>
  );
}

export default App;
