const KEY = "ragferret_api_key";

export function getApiKey(): string {
  return sessionStorage.getItem(KEY) ?? "";
}

export function setApiKey(key: string): void {
  if (key) sessionStorage.setItem(KEY, key);
  else sessionStorage.removeItem(KEY);
}

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

async function parseError(res: Response): Promise<string> {
  try {
    const body = await res.json();
    if (typeof body?.detail === "string") return body.detail;
    if (Array.isArray(body?.detail)) return body.detail.map((d: { msg?: string }) => d.msg).join("; ");
    return JSON.stringify(body);
  } catch {
    return res.statusText || `HTTP ${res.status}`;
  }
}

export async function api<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  const key = getApiKey();
  if (key) headers.set("Authorization", `Bearer ${key}`);
  if (init.body && !(init.body instanceof FormData) && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  const res = await fetch(path, { ...init, headers });
  if (!res.ok) throw new ApiError(res.status, await parseError(res));
  if (res.status === 204) return undefined as T;
  return res.json() as Promise<T>;
}

export type Health = {
  status: string;
  database: string;
  embedder: string;
  provider: string;
  model: string;
  reranker: string;
  reranker_model: string | null;
};

export type Collection = {
  name: string;
  embedding_model: string;
  embedding_dim: number;
  fts_language: string;
  document_count: number;
  chunk_count: number;
  created_at: string | null;
};

export type Document = {
  id: string;
  filename: string;
  content_type: string | null;
  size_bytes: number;
  chunk_count: number;
  title: string | null;
  created_at: string | null;
};

export type SearchHit = {
  chunk_id: number;
  document_id: string;
  filename: string;
  section: string | null;
  page: number | null;
  text: string;
  score: number;
  ranks: Record<string, number>;
};

export type SearchResponse = {
  collection: string;
  query: string;
  mode: string;
  hits: SearchHit[];
  timings_ms: Record<string, number | null>;
};

export type SettingsOut = {
  tunable: Record<string, unknown>;
  readonly: Record<string, unknown>;
  presets: Array<Record<string, unknown> & { id: string; label: string }>;
  chunk_strategy: string;
};

export type BenchmarkRun = {
  id: string;
  run_name: string;
  status: string;
  progress: number;
  total: number;
  message: string;
  top_k: number;
  hybrid: boolean | null;
  collection: string;
  started_at: string | null;
  finished_at: string | null;
  summary: {
    questions?: number;
    graded?: number;
    retrieval_ok_rate?: number | null;
    doc_hit_rate?: number | null;
    passage_hit_rate?: number | null;
    recall_at_k?: number | null;
    precision_at_k?: number | null;
    mrr?: number | null;
    passage_recall_at_k?: number | null;
    passage_precision_at_k?: number | null;
    passage_mrr?: number | null;
    latency_ms_median?: number | null;
    latency_ms_p95?: number | null;
    sheets?: Array<Record<string, unknown>>;
  } | null;
  error: string | null;
  artifacts: Record<string, string> | null;
};
