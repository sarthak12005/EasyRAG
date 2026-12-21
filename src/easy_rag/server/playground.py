"""Self-contained HTML/JS Playground UI served by the EasyRAG REST API server."""

PLAYGROUND_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>EasyRAG Playground</title>
  <style>
    :root { --bg: #0f172a; --card: #1e293b; --text: #f1f5f9; --muted: #94a3b8; --accent: #38bdf8; --border: #334155; }
    * { box-sizing: border-box; font-family: system-ui, -apple-system, sans-serif; }
    body { margin: 0; padding: 24px; background: var(--bg); color: var(--text); }
    .container { max-width: 960px; margin: 0 auto; display: grid; gap: 20px; }
    h1 { margin: 0 0 4px; font-size: 1.6rem; }
    p.sub { margin: 0; color: var(--muted); font-size: 0.95rem; }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 18px; }
    .row { display: flex; gap: 10px; flex-wrap: wrap; align-items: center; }
    input, textarea, select {
      background: #0f172a; color: var(--text); border: 1px solid var(--border);
      border-radius: 6px; padding: 9px 12px; font-size: 0.95rem;
    }
    input[type="text"], textarea { width: 100%; }
    button {
      background: var(--accent); color: #0f172a; border: none; border-radius: 6px;
      padding: 9px 16px; font-weight: 600; cursor: pointer;
    }
    button:hover { opacity: 0.92; }
    .result { border-top: 1px solid var(--border); padding: 12px 0; }
    .result:first-child { border-top: none; }
    .meta { color: var(--muted); font-size: 0.82rem; margin-top: 6px; }
    .score { color: var(--accent); font-weight: 600; }
    #status { font-size: 0.88rem; color: var(--muted); margin-top: 8px; }
  </style>
</head>
<body>
  <div class="container">
    <div>
      <h1>EasyRAG Playground</h1>
      <p class="sub">Ingest text snippets and inspect dense, keyword (BM25), or hybrid search results.</p>
    </div>

    <div class="card">
      <div class="row">
        <input id="apiKey" type="text" placeholder="Optional Bearer API key (EASY_RAG_API_KEY)" style="flex:1" />
        <button onclick="checkHealth()">Health Check</button>
      </div>
      <div id="status"></div>
    </div>

    <div class="card">
      <h3 style="margin-top:0">1. Add Document Text</h3>
      <textarea id="docText" rows="4" placeholder="Paste document text to index..."></textarea>
      <div class="row" style="margin-top:10px">
        <input id="docId" type="text" placeholder="Optional document ID (e.g. policy_v1)" style="flex:1" />
        <button onclick="ingestDoc()">Index Text</button>
      </div>
    </div>

    <div class="card">
      <h3 style="margin-top:0">2. Search Knowledge Base</h3>
      <div class="row">
        <input id="query" type="text" placeholder="Ask a question or enter keywords..." style="flex:2" />
        <select id="mode">
          <option value="hybrid">hybrid (BM25 + Dense)</option>
          <option value="dense">dense</option>
          <option value="keyword">keyword (BM25)</option>
        </select>
        <input id="topK" type="number" value="5" min="1" max="50" style="width:76px" />
        <button onclick="runSearch()">Search</button>
      </div>
      <div id="results" style="margin-top:14px"></div>
    </div>
  </div>

  <script>
    function authHeaders() {
      const headers = { "Content-Type": "application/json" };
      const key = document.getElementById("apiKey").value.trim();
      if (key) headers["Authorization"] = "Bearer " + key;
      return headers;
    }
    async function checkHealth() {
      const el = document.getElementById("status");
      try {
        const res = await fetch("/v1/health");
        const data = await res.json();
        el.textContent = "Status: " + data.status + " | Docs: " + data.document_count + " | Store: " + data.vector_store.type;
      } catch (e) { el.textContent = "Error: " + e; }
    }
    async function ingestDoc() {
      const text = document.getElementById("docText").value.trim();
      const docId = document.getElementById("docId").value.trim();
      if (!text) return;
      const body = { texts: [text] };
      if (docId) body.document_ids = [docId];
      const res = await fetch("/v1/documents", { method: "POST", headers: authHeaders(), body: JSON.stringify(body) });
      const data = await res.json();
      document.getElementById("status").textContent = res.ok ? JSON.stringify(data) : ("Error: " + (data.detail || res.status));
    }
    async function runSearch() {
      const query = document.getElementById("query").value.trim();
      const mode = document.getElementById("mode").value;
      const top_k = parseInt(document.getElementById("topK").value || "5", 10);
      if (!query) return;
      const res = await fetch("/v1/search", { method: "POST", headers: authHeaders(), body: JSON.stringify({ query, mode, top_k }) });
      const data = await res.json();
      const box = document.getElementById("results");
      box.innerHTML = "";
      if (!res.ok) { box.textContent = "Error: " + (data.detail || res.status); return; }
      (data.results || []).forEach(r => {
        const div = document.createElement("div");
        div.className = "result";
        const score = document.createElement("span");
        score.className = "score";
        score.textContent = "[" + Number(r.score).toFixed(4) + "] ";
        const txt = document.createElement("span");
        txt.textContent = r.text;
        const meta = document.createElement("div");
        meta.className = "meta";
        meta.textContent = "doc=" + r.document_id + " | " + JSON.stringify(r.metadata);
        div.appendChild(score);
        div.appendChild(txt);
        div.appendChild(meta);
        box.appendChild(div);
      });
      if ((data.results || []).length === 0) box.textContent = "No matching chunks found.";
    }
  </script>
</body>
</html>
"""
