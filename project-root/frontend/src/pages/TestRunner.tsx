// frontend/src/pages/TestRunner.tsx
import React, { useState } from "react";
import api from "../services/api";

type TestJSON = Record<string, any>;
type RunResult = Record<string, any>;
type HealReport = Record<string, any>;

export default function TestRunner(): JSX.Element {
  const [endpoint, setEndpoint] = useState<string>("/users");
  const [generatedTest, setGeneratedTest] = useState<TestJSON | null>(null);
  const [generatedTestId, setGeneratedTestId] = useState<number | null>(null);
  const [runResult, setRunResult] = useState<RunResult | null>(null);
  const [runId, setRunId] = useState<number | null>(null);
  const [healReport, setHealReport] = useState<HealReport | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [context, setContext] = useState<string>("");

  const pretty = (obj: any) => (obj ? JSON.stringify(obj, null, 2) : "");

  async function handleGenerate() {
    setError(null);
    setGeneratedTest(null);
    setGeneratedTestId(null);
    setRunResult(null);
    setHealReport(null);
    setLoading(true);
    try {
      const payload = { endpoint };
      const resp = await api.post("/v1/generate_test", payload);
      const data = resp.data;
      setGeneratedTest(data.test ?? null);
      setGeneratedTestId(data.test_id ?? null);
    } catch (e: any) {
      console.error(e);
      setError(e?.response?.data?.detail ?? e.message ?? String(e));
    } finally {
      setLoading(false);
    }
  }

  async function handleRun(useSavedTest = true) {
    setError(null);
    setRunResult(null);
    setRunId(null);
    setHealReport(null);
    setLoading(true);
    try {
      let payload: any = {};
      if (useSavedTest && generatedTestId) {
        payload = { test_id: generatedTestId };
      } else if (generatedTest) {
        payload = { test: generatedTest };
      } else {
        throw new Error("No test to run. Generate one or provide inline test JSON.");
      }
      const resp = await api.post("/v1/run_test", payload);
      setRunResult(resp.data.result ?? null);
      setRunId(resp.data.run_id ?? null);
    } catch (e: any) {
      console.error(e);
      setError(e?.response?.data?.detail ?? e.message ?? String(e));
    } finally {
      setLoading(false);
    }
  }

  async function handleHeal() {
    setError(null);
    setHealReport(null);
    setLoading(true);
    try {
      let payload: any = {};
      // prefer to refer to saved test_id (traceable)
      if (generatedTestId) {
        payload.test_id = generatedTestId;
      } else if (generatedTest) {
        payload.test = generatedTest;
      } else {
        throw new Error("No test available to heal.");
      }
      if (runResult) payload.result = runResult;
      if (context && context.trim().length > 0) payload.context = context;

      const resp = await api.post("/v1/heal", payload);
      setHealReport(resp.data ?? null);

      // if the backend saved repair to DB, it will be included in resp.report_saved (boolean)
    } catch (e: any) {
      console.error(e);
      setError(e?.response?.data?.detail ?? e.message ?? String(e));
    } finally {
      setLoading(false);
    }
  }

  function copyToClipboard(text: string) {
    navigator.clipboard?.writeText(text).catch(() => {
      // ignore
    });
  }

  return (
    <div style={{ padding: 20, maxWidth: 1100, margin: "0 auto", fontFamily: "Inter, system-ui, Arial" }}>
      <h2>API Test Runner (Generate → Run → Heal)</h2>

      <section style={{ marginBottom: 16 }}>
        <label style={{ display: "block", marginBottom: 8 }}>
          API Endpoint (for generation context):
        </label>
        <input
          value={endpoint}
          onChange={(e) => setEndpoint(e.target.value)}
          style={{ width: 360, padding: 8, marginRight: 8 }}
        />
        <button onClick={handleGenerate} disabled={loading} style={{ padding: "8px 12px" }}>
          {loading ? "Generating..." : "Generate Test"}
        </button>
        <div style={{ color: "#666", marginTop: 8 }}>Generated test will be persisted server-side and returned with test_id.</div>
      </section>

      <section style={{ display: "flex", gap: 16, marginBottom: 16 }}>
        <div style={{ flex: 1 }}>
          <h3>Generated Test {generatedTestId ? `(#${generatedTestId})` : ""}</h3>
          <div style={{ display: "flex", gap: 8, marginBottom: 8 }}>
            <button onClick={() => handleRun(true)} disabled={loading || !generatedTestId}>
              Run Saved Test
            </button>
            <button onClick={() => handleRun(false)} disabled={loading || !generatedTest}>
              Run Inline Test
            </button>
            <button
              onClick={() => {
                if (generatedTest) {
                  copyToClipboard(pretty(generatedTest));
                }
              }}
              disabled={!generatedTest}
            >
              Copy JSON
            </button>
          </div>
          <pre style={{ background: "#f6f8fa", padding: 12, borderRadius: 6, minHeight: 120, whiteSpace: "pre-wrap" }}>
            {pretty(generatedTest)}
          </pre>
        </div>

        <div style={{ flex: 1 }}>
          <h3>Last Run {runId ? `(#${runId})` : ""}</h3>
          <div style={{ display: "flex", gap: 8, marginBottom: 8 }}>
            <button onClick={() => { if (runResult) copyToClipboard(pretty(runResult)); }} disabled={!runResult}>
              Copy Result
            </button>
            <button onClick={() => { setRunResult(null); setRunId(null); setHealReport(null); }} disabled={loading}>
              Clear
            </button>
          </div>
          <pre style={{ background: "#f6f8fa", padding: 12, borderRadius: 6, minHeight: 120, whiteSpace: "pre-wrap" }}>
            {pretty(runResult)}
          </pre>
        </div>
      </section>

      <section style={{ marginBottom: 16 }}>
        <h3>Self-heal</h3>
        <div style={{ marginBottom: 8 }}>
          <label>Optional context / notes (help LLM repair):</label>
          <br />
          <textarea
            value={context}
            onChange={(e) => setContext(e.target.value)}
            rows={3}
            style={{ width: "100%", padding: 8, borderRadius: 6, marginTop: 8 }}
            placeholder="e.g. API requires valid email / unique usernames / auth token required"
          />
        </div>

        <div style={{ display: "flex", gap: 8 }}>
          <button onClick={handleHeal} disabled={loading || (!generatedTest && !generatedTestId)}>
            Attempt Self-heal
          </button>
          <button
            onClick={() => {
              setHealReport(null);
              setError(null);
            }}
          >
            Clear
          </button>
        </div>

        <div style={{ marginTop: 12 }}>
          <h4>Heal report</h4>
          <pre style={{ background: "#f6f8fa", padding: 12, borderRadius: 6, minHeight: 140, whiteSpace: "pre-wrap" }}>
            {pretty(healReport)}
          </pre>
        </div>
      </section>

      <section style={{ marginTop: 8 }}>
        <h4>Debug / Logs</h4>
        {error && <div style={{ color: "crimson", marginBottom: 8 }}>{error}</div>}
        <div style={{ color: "#666" }}>
          Backend base: <code>{api.defaults.baseURL}</code>
        </div>
      </section>
    </div>
  );
}
