// frontend/src/services/api.ts
import axios, { AxiosError } from "axios";

const BASE =  "http://localhost:8000";

const api = axios.create({
  baseURL: BASE,
  timeout: 20000,
  headers: {
    "Content-Type": "application/json",
  },
});

//
// Types
//
export type Assertion =
  | { type: "status_code"; value: number }
  | { type: "json_path_equals"; path: string; value: any }
  | { type: "header_present"; header: string }
  | Record<string, any>;

export type TestCase = {
  test_name: string;
  method: "GET" | "POST" | "PUT" | "PATCH" | "DELETE" | string;
  path: string;
  payload?: Record<string, any> | null;
  assertions: Assertion[];
  [k: string]: any;
};

export type GenerateRequest = {
  openapi_spec?: Record<string, any> | null;
  endpoint?: string | null;
};

export type GenerateResponse = {
  test_id: number;
  test: TestCase;
};

export type RunRequest = {
  test?: TestCase;
  test_id?: number;
};

export type RunResponse = {
  run_id?: number;
  result: Record<string, any>;
};

export type HealRequest = {
  test_id?: number;
  test?: TestCase;
  result?: Record<string, any>;
  context?: string;
};

export type HealResponse = {
  status: string;
  accepted_index?: number | null;
  accepted_candidate?: TestCase | null;
  accepted_result?: Record<string, any> | null;
  candidates?: any[];
  report_saved?: boolean;
};

export type TestSummary = {
  id: number;
  name: string;
  json: TestCase;
  created_at: string;
};

export type RunSummary = {
  id: number;
  test_id: number;
  result: Record<string, any>;
  created_at: string;
};

export type RepairSummary = {
  id: number;
  test_id: number;
  report: Record<string, any>;
  accepted_candidate?: TestCase | null;
  created_at: string;
};

export type RLJobStatus = {
  job_id: string;
  status: string;
  result?: Record<string, any> | null;
};

//
// Error helper
//
function extractError(e: unknown): string {
  if (!e) return "Unknown error";

  if ((e as any).isAxiosError) {
    const ae = e as any;
    const msg =
      ae.response?.data?.detail ??
      ae.response?.data ??
      ae.message ??
      String(ae);

    return typeof msg === "string" ? msg : JSON.stringify(msg);
  }

  if (e instanceof Error) return e.message;

  return String(e);
}


//
// API helpers
//
export async function generateTest(req: GenerateRequest): Promise<GenerateResponse> {
  try {
    const resp = await api.post<GenerateResponse>("/v1/generate_test", req);
    return resp.data;
  } catch (e) {
    throw new Error("generateTest: " + extractError(e));
  }
}

export async function runTest(req: RunRequest): Promise<RunResponse> {
  try {
    const resp = await api.post<RunResponse>("/v1/run_test", req);
    return resp.data;
  } catch (e) {
    throw new Error("runTest: " + extractError(e));
  }
}

export async function healTest(req: HealRequest): Promise<HealResponse> {
  try {
    const resp = await api.post<HealResponse>("/v1/heal", req);
    return resp.data;
  } catch (e) {
    throw new Error("healTest: " + extractError(e));
  }
}

export async function listTests(limit = 100): Promise<{ tests: TestSummary[] }> {
  try {
    const resp = await api.get<{ tests: TestSummary[] }>("/v1/tests", { params: { limit } });
    return resp.data;
  } catch (e) {
    throw new Error("listTests: " + extractError(e));
  }
}

export async function listRunsForTest(test_id: number, limit = 100): Promise<{ runs: RunSummary[] }> {
  try {
    const resp = await api.get<{ runs: RunSummary[] }>(`/v1/tests/${test_id}/runs`, { params: { limit } });
    return resp.data;
  } catch (e) {
    throw new Error("listRunsForTest: " + extractError(e));
  }
}

export async function listRepairs(limit = 100): Promise<{ repairs: RepairSummary[] }> {
  try {
    const resp = await api.get<{ repairs: RepairSummary[] }>("/v1/repairs", { params: { limit } });
    return resp.data;
  } catch (e) {
    throw new Error("listRepairs: " + extractError(e));
  }
}

/**
 * Start RL training.
 * If background=true the server returns a job id, else the request blocks and returns stats.
 */
export async function trainRL(background = false, timesteps = 1000, api_spec?: Record<string, any>): Promise<RLJobStatus> {
  try {
    const resp = await api.post<RLJobStatus>(`/v1/rl/train?background=${background}&timesteps=${timesteps}`, api_spec || {});
    return resp.data;
  } catch (e) {
    throw new Error("trainRL: " + extractError(e));
  }
}

//
// Default export
//
export default api;
