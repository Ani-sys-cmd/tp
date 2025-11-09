import React from "react";
import Dashboard from "./pages/Dashboard";
import TestRunner from "./pages/TestRunner";
export default function App() {
  return (
    <div style={{ padding: 20, fontFamily: "Arial, sans-serif" }}>
      <header style={{ padding: 16, borderBottom: "1px solid #eee" }}>
        <h1>API Tester Dashboard</h1>
      </header>
      <main style={{ padding: 16 }}>
        <TestRunner />
      </main>
    </div>
  );
}
