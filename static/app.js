// Frontend logic for Corrective RAG (CRAG) Framework

let benchmarkQuestions = [];

document.addEventListener("DOMContentLoaded", () => {
    checkHealth();
    loadDatasetQuestions();
    loadCachedBenchmark();
    loadCachedRagas();
    loadKnowledgeBase();
});

// Check System Status
async function checkHealth() {
    try {
        const res = await fetch("/health");
        const data = await res.json();
        const badge = document.getElementById("backend-status");
        if (data.status === "healthy") {
            badge.innerText = `● ${data.openrouter_model.split("/").pop()} (${data.openrouter_configured ? "Live API" : "Sim"})`;
            badge.className = "pill status-pill";
        }
    } catch (err) {
        const badge = document.getElementById("backend-status");
        badge.innerText = "● Backend Disconnected";
        badge.className = "pill status-pill danger-text";
    }
}

// Tab Switcher
function switchTab(tabId) {
    document.querySelectorAll(".tab-pane").forEach(pane => pane.classList.remove("active"));
    document.querySelectorAll(".tab-btn").forEach(btn => btn.classList.remove("active"));
    
    document.getElementById(`tab-${tabId}`).classList.add("active");
    event.currentTarget.classList.add("active");
}

// Load Preset Questions into select
async function loadDatasetQuestions() {
    try {
        const res = await fetch("/dataset");
        const data = await res.json();
        benchmarkQuestions = data.dataset || [];

        const select = document.getElementById("preset-select");
        select.innerHTML = '<option value="">-- Choose a benchmark question --</option>';

        benchmarkQuestions.forEach((q, idx) => {
            const opt = document.createElement("option");
            opt.value = q.id;
            opt.textContent = `[${q.category.toUpperCase()}] ${q.question.substring(0, 75)}...`;
            select.appendChild(opt);
        });
    } catch (err) {
        console.error("Failed to load dataset questions:", err);
    }
}

function loadPresetQuestion() {
    const select = document.getElementById("preset-select");
    const selectedId = select.value;
    const qObj = benchmarkQuestions.find(q => q.id === selectedId);

    if (qObj) {
        document.getElementById("query-input").value = qObj.question;
        document.getElementById("truth-input").value = qObj.ground_truth;
    }
}

// Run Side-by-Side Comparison
async function runComparison() {
    const query = document.getElementById("query-input").value.trim();
    const groundTruth = document.getElementById("truth-input").value.trim();
    const btn = document.getElementById("compare-btn");

    if (!query) {
        alert("Please enter a clinical question or select a preset.");
        return;
    }

    btn.disabled = true;
    btn.innerText = "⏳ Evaluating across 3 architectures...";

    const resultsGrid = document.getElementById("comparison-results");
    resultsGrid.style.display = "grid";

    // Set waiting states
    document.getElementById("base-answer").innerText = "Synthesizing baseline response...";
    document.getElementById("naive-answer").innerText = "Executing naive retrieval...";
    document.getElementById("crag-answer").innerText = "Executing LangGraph Corrective Workflow...";

    try {
        const res = await fetch("/query/compare", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ query, ground_truth: groundTruth })
        });
        const data = await res.json();
        const comp = data.comparison;

        // 1. BASELINE
        const b = comp.standalone_llm;
        document.getElementById("base-answer").innerText = b.answer;
        document.getElementById("base-faith").innerText = (b.faithfulness_score * 100).toFixed(0) + "%";
        document.getElementById("base-halluc").innerText = (b.hallucination_score * 100).toFixed(0) + "%";
        document.getElementById("base-reasoning").innerText = b.reasoning || "";
        const bBadge = document.getElementById("base-badge");
        bBadge.innerText = b.is_hallucinated ? "⚠️ Hallucinated" : "✓ Faithful";
        bBadge.className = `badge ${b.is_hallucinated ? "danger" : "success"}`;

        // 2. NAIVE RAG
        const n = comp.naive_rag;
        document.getElementById("naive-answer").innerText = n.answer;
        document.getElementById("naive-faith").innerText = (n.faithfulness_score * 100).toFixed(0) + "%";
        document.getElementById("naive-halluc").innerText = (n.hallucination_score * 100).toFixed(0) + "%";
        document.getElementById("naive-reasoning").innerText = n.reasoning || "";
        const nBadge = document.getElementById("naive-badge");
        nBadge.innerText = n.is_hallucinated ? "⚠️ Hallucinated" : "✓ Faithful";
        nBadge.className = `badge ${n.is_hallucinated ? "danger" : "success"}`;

        // 3. ADVANCED CRAG
        const c = comp.advanced_crag;
        document.getElementById("crag-answer").innerText = c.answer;
        document.getElementById("crag-faith").innerText = (c.faithfulness_score * 100).toFixed(0) + "%";
        document.getElementById("crag-halluc").innerText = (c.hallucination_score * 100).toFixed(0) + "%";
        document.getElementById("crag-action").innerText = `Action: ${c.retrieval_action} (${(c.retrieval_confidence * 100).toFixed(0)}%)`;
        document.getElementById("crag-web").innerText = `Web Search: ${c.web_search_used ? "Triggered" : "Not Needed"}`;
        document.getElementById("crag-latency").innerText = `Latency: ${c.latency_seconds}s`;
        document.getElementById("crag-reasoning").innerText = c.reasoning || "";

        const cBadge = document.getElementById("crag-badge");
        cBadge.innerText = c.is_hallucinated ? "⚠️ Hallucinated" : "✓ Verified Faithful";
        cBadge.className = `badge ${c.is_hallucinated ? "danger" : "success"}`;

        // Populate LangGraph Trace
        const traceBox = document.getElementById("crag-trace");
        traceBox.innerHTML = "";
        (c.trace || []).forEach(step => {
            const div = document.createElement("div");
            div.innerText = step;
            traceBox.appendChild(div);
        });

    } catch (err) {
        alert("Error executing comparison: " + err);
    } finally {
        btn.disabled = false;
        btn.innerText = "⚡ Run Side-by-Side Comparison";
    }
}

// Run CRAG Only
async function runCRAGOnly() {
    const query = document.getElementById("query-input").value.trim();
    const groundTruth = document.getElementById("truth-input").value.trim();
    if (!query) {
        alert("Please enter a question.");
        return;
    }

    const resultsGrid = document.getElementById("comparison-results");
    resultsGrid.style.display = "grid";

    try {
        const res = await fetch("/query/crag", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ query, ground_truth: groundTruth })
        });
        const c = await res.json();

        document.getElementById("crag-answer").innerText = c.answer;
        document.getElementById("crag-faith").innerText = (c.faithfulness_score * 100).toFixed(0) + "%";
        document.getElementById("crag-halluc").innerText = (c.hallucination_score * 100).toFixed(0) + "%";
        document.getElementById("crag-action").innerText = `Action: ${c.retrieval_action} (${(c.retrieval_confidence * 100).toFixed(0)}%)`;
        document.getElementById("crag-web").innerText = `Web Search: ${c.web_search_used ? "Triggered" : "Not Needed"}`;
        document.getElementById("crag-latency").innerText = `Latency: ${c.latency_seconds}s`;
        document.getElementById("crag-reasoning").innerText = c.hallucination_reasoning || "";

        const traceBox = document.getElementById("crag-trace");
        traceBox.innerHTML = "";
        (c.trace || []).forEach(step => {
            const div = document.createElement("div");
            div.innerText = step;
            traceBox.appendChild(div);
        });
    } catch (err) {
        alert("Error executing CRAG: " + err);
    }
}

// Benchmark Functions
async function loadCachedBenchmark() {
    try {
        const res = await fetch("/benchmark/results");
        const data = await res.json();
        renderBenchmarkData(data);
    } catch (err) {
        console.log("No cached benchmark found yet.");
    }
}

async function triggerBenchmark() {
    const btn = document.getElementById("run-bench-btn");
    btn.disabled = true;
    btn.innerText = "⏳ Running benchmark over 10 test cases...";

    try {
        const res = await fetch("/benchmark/run", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({})
        });
        const data = await res.json();
        renderBenchmarkData(data);
        alert("Benchmark completed successfully!");
    } catch (err) {
        alert("Failed to run benchmark: " + err);
    } finally {
        btn.disabled = false;
        btn.innerText = "▶ Run Full Benchmark";
    }
}

function renderBenchmarkData(data) {
    if (!data || !data.executive_summary) return;
    const sum = data.executive_summary;

    document.getElementById("kpi-reduction-baseline").innerText = `${sum.crag_hallucination_reduction_vs_baseline_pct}%`;
    document.getElementById("kpi-reduction-naive").innerText = `${sum.crag_hallucination_reduction_vs_naive_pct}%`;
    document.getElementById("kpi-crag-rate").innerText = `${sum.crag_hallucination_rate_pct}%`;
    document.getElementById("kpi-crag-faith").innerText = (sum.crag_faithfulness_score * 100).toFixed(1) + "%";
    document.getElementById("kpi-naive-rate").innerText = `${sum.naive_rag_hallucination_rate_pct}%`;
    document.getElementById("kpi-naive-faith").innerText = (sum.naive_rag_faithfulness_score * 100).toFixed(1) + "%";
    document.getElementById("kpi-base-rate").innerText = `${sum.baseline_hallucination_rate_pct}%`;
    document.getElementById("kpi-base-faith").innerText = (sum.baseline_faithfulness_score * 100).toFixed(1) + "%";

    // Populate Table
    const tbody = document.getElementById("benchmark-tbody");
    tbody.innerHTML = "";

    const cragList = data.detailed_question_results.advanced_crag || [];
    const naiveList = data.detailed_question_results.naive_rag || [];
    const baseList = data.detailed_question_results.standalone_llm || [];

    cragList.forEach((cItem, i) => {
        const nItem = naiveList[i] || {};
        const bItem = baseList[i] || {};

        const tr = document.createElement("tr");
        tr.innerHTML = `
            <td><code>${cItem.id}</code></td>
            <td>
                <strong>${cItem.question}</strong><br>
                <small style="color: #60a5fa;">Category: ${cItem.category}</small>
            </td>
            <td>
                <span class="badge ${bItem.is_hallucinated ? 'danger' : 'success'}">
                    ${bItem.is_hallucinated ? 'Hallucinated' : 'Faithful'}
                </span>
                <br><small>Faith: ${(bItem.faithfulness_score * 100).toFixed(0)}%</small>
            </td>
            <td>
                <span class="badge ${nItem.is_hallucinated ? 'danger' : 'success'}">
                    ${nItem.is_hallucinated ? 'Hallucinated' : 'Faithful'}
                </span>
                <br><small>Faith: ${(nItem.faithfulness_score * 100).toFixed(0)}%</small>
            </td>
            <td>
                <span class="badge ${cItem.is_hallucinated ? 'danger' : 'success'}">
                    ${cItem.is_hallucinated ? 'Hallucinated' : 'Faithful'}
                </span>
                <br><small>Faith: ${(cItem.faithfulness_score * 100).toFixed(0)}%</small>
            </td>
            <td>
                <span class="action-pill">${cItem.retrieval_action || 'EVAL'}</span>
                ${cItem.web_search_used ? '<br><small style="color: #f59e0b;">+ Web Search</small>' : ''}
            </td>
        `;
        tbody.appendChild(tr);
    });
}

// Ragas & TruLens Functions
async function loadCachedRagas() {
    try {
        const res = await fetch("/benchmark/ragas");
        const data = await res.json();
        renderRagasData(data);
    } catch (err) {
        console.log("No cached RAGAS benchmark found yet.");
    }
}

async function triggerRagasBenchmark() {
    const btn = document.getElementById("run-ragas-btn");
    btn.disabled = true;
    btn.innerText = "⏳ Running RAGAS & TruLens evaluation...";

    try {
        const res = await fetch("/benchmark/ragas/run", { method: "POST" });
        const data = await res.json();
        renderRagasData(data);
        alert("RAGAS & TruLens evaluation completed successfully!");
    } catch (err) {
        alert("Failed to run RAGAS benchmark: " + err);
    } finally {
        btn.disabled = false;
        btn.innerText = "⚡ Run Ragas/TruLens Suite";
    }
}

function renderRagasData(data) {
    if (!data || !data.summary) return;
    const s = data.summary;
    const c = s.advanced_crag;
    const b = s.standalone_llm;
    const n = s.naive_rag;

    if (document.getElementById("rt-crag-triad")) {
        document.getElementById("rt-crag-triad").innerText = c.mean_truelens_rag_triad_score.toFixed(3);
        document.getElementById("rt-crag-faith").innerText = c.mean_ragas_faithfulness.toFixed(3);
        document.getElementById("rt-crag-context").innerText = c.mean_truelens_context_relevance.toFixed(3);
        document.getElementById("rt-drop-base").innerText = `${s.hallucination_reduction_vs_baseline_pct}%`;
        document.getElementById("rt-drop-naive").innerText = `${s.hallucination_reduction_vs_naive_pct}%`;
    }
}

// Load Medical Knowledge Base Docs
async function loadKnowledgeBase() {
    try {
        const res = await fetch("/documents");
        const data = await res.json();
        const container = document.getElementById("docs-grid");
        container.innerHTML = "";

        (data.documents || []).forEach(doc => {
            const card = document.createElement("div");
            card.className = "doc-card";
            card.innerHTML = `
                <div class="doc-topic">${doc.topic} &bull; ${doc.subtopic}</div>
                <div class="doc-title">${doc.title}</div>
                <div class="doc-preview">${doc.content_preview}</div>
            `;
            container.appendChild(card);
        });
    } catch (err) {
        console.error("Failed to load knowledge base:", err);
    }
}
