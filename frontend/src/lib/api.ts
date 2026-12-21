import type {
  AnalyticsBatchResponse,
  ChatResponse,
  EvalSummaryResponse,
  HealthResponse,
  MementoListResponse,
  PolicyReportResponse,
  TicketsListResponse,
} from '../types/api';

async function handleJson<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const errBody = await res.json();
      if (errBody?.detail) detail = String(errBody.detail);
    } catch {
      // ignore parse failure
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch('/api/health');
  return handleJson<HealthResponse>(res);
}

export async function sendChatMessage(payload: {
  message: string;
  session_id: string;
  use_memento: boolean;
}): Promise<ChatResponse> {
  const res = await fetch('/api/chat', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  return handleJson<ChatResponse>(res);
}

export async function fetchTickets(params?: {
  status?: string;
  q?: string;
}): Promise<TicketsListResponse> {
  const qs = new URLSearchParams();
  if (params?.status && params.status !== 'ALL') qs.set('status', params.status);
  if (params?.q && params.q.trim()) qs.set('q', params.q.trim());
  const suffix = qs.toString() ? `?${qs.toString()}` : '';
  const res = await fetch(`/api/tickets${suffix}`);
  return handleJson<TicketsListResponse>(res);
}

export async function approveTicketApi(ticketId: string, reviewerNote: string) {
  const res = await fetch(`/api/tickets/${encodeURIComponent(ticketId)}/approve`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ reviewer_note: reviewerNote }),
  });
  return handleJson<{
    ticket: Record<string, unknown>;
    memento_case_id: string;
    memento_cases: number;
    memento_chroma: number;
  }>(res);
}

export async function rejectTicketApi(ticketId: string, reason: string) {
  const res = await fetch(`/api/tickets/${encodeURIComponent(ticketId)}/reject`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ reason }),
  });
  return handleJson<{ ticket: Record<string, unknown> }>(res);
}

export async function fetchMementoCases(): Promise<MementoListResponse> {
  const res = await fetch('/api/memento');
  return handleJson<MementoListResponse>(res);
}

export async function resetDemoDatabase(): Promise<{
  status: string;
  deleted_tickets: number;
  deleted_non_seed_cases: number;
  sqlite_cases: number;
  chroma_cases: number;
}> {
  const res = await fetch('/api/demo/reset', { method: 'POST' });
  return handleJson(res);
}

export async function runAnalyticsBatch(
  file?: File | null,
  refresh = false
): Promise<AnalyticsBatchResponse> {
  if (file) {
    const form = new FormData();
    form.append('file', file);
    const res = await fetch('/api/analytics/batch', {
      method: 'POST',
      body: form,
    });
    return handleJson<AnalyticsBatchResponse>(res);
  }
  const suffix = refresh ? '?refresh=true' : '';
  const res = await fetch(`/api/analytics/batch${suffix}`, { method: 'POST' });
  return handleJson<AnalyticsBatchResponse>(res);
}

export async function generatePolicyReport(
  useMemento = true
): Promise<PolicyReportResponse> {
  const res = await fetch('/api/analytics/policy-report', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ use_memento: useMemento }),
  });
  return handleJson<PolicyReportResponse>(res);
}

export async function fetchEvalSummary(): Promise<EvalSummaryResponse> {
  const res = await fetch('/api/eval/summary');
  return handleJson<EvalSummaryResponse>(res);
}
