import React, { useEffect, useState } from "react";
import api from "../services/api";

export default function Dashboard() {
  const [message, setMessage] = useState("idle");
  useEffect(() => {
    // quick health check
    api.get("/health").then(r => setMessage(JSON.stringify(r.data))).catch(e => setMessage("backend not running"));
  }, []);
  return (
    <div>
      <h2>Health</h2>
      <pre>{message}</pre>
      <p>Use the backend endpoints to generate/run/heal tests.</p>
    </div>
  );
}
