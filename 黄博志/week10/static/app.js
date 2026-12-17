/* Fieldnotes 10 — Web RAG front end */
(() => {
  "use strict";

  const RECENT_KEY = "fieldnotes10.recent.v1";
  const REQUEST_TIMEOUT_MS = 180000;
  const STAGE_LABELS = {
    plan: "查询规划",
    search: "并行搜索",
    fetch: "抓取网页",
    chunk: "段落切块",
    retrieve: "BM25 检索",
    context: "证据装帧",
    answer: "生成答案",
  };
  const STATUS_LABELS = {
    answered: "已回答",
    retrieved: "仅检索证据",
    no_evidence: "证据不足",
    error: "出错",
    running: "检索中",
  };
  const PROVIDER_LABELS = {
    bing: "Bing",
    eastmoney: "东方财富",
    auto: "Auto",
    tavily: "Tavily",
  };

  const $ = (selector) => document.querySelector(selector);
  const els = {
    form: $("#ask-form"),
    question: $("#question"),
    submit: $("#submit-btn"),
    submitText: $("#submit-btn .ink-button__text"),
    provider: $("#provider"),
    retrieveOnly: $("#retrieve-only"),
    rewrite: $("#rewrite"),
    fetchTop: $("#fetch-top"),
    topK: $("#top-k"),
    maxSources: $("#max-sources"),
    workspace: $("#workspace"),
    status: $("#result-status"),
    notice: $("#notice"),
    answerCard: $("#answer-card"),
    answerBody: $("#answer-body"),
    answerMeta: $("#answer-meta"),
    copyBtn: $("#copy-btn"),
    sourcesSection: $("#sources-section"),
    sourcesList: $("#sources-list"),
    sourcesCount: $("#sources-count"),
    evidenceDetails: $("#evidence-details"),
    evidenceContext: $("#evidence-context"),
    evidenceCount: $("#evidence-count"),
    rawDetails: $("#raw-details"),
    rawJson: $("#raw-json"),
    traceList: $("#trace-list"),
    traceTotal: $("#trace-total"),
    recentList: $("#recent-list"),
    clearRecent: $("#clear-recent"),
    healthDot: $("#health-dot"),
    healthText: $("#health-text"),
    healthDetail: $("#health-detail"),
    toast: $("#toast"),
    year: $("#year"),
  };

  const state = {
    loading: false,
    lastResult: null,
    controller: null,
    toastTimer: null,
    loadingCard: null,
  };

  // ------------------------------------------------------------------ helpers

  function escapeHtml(value) {
    return String(value ?? "").replace(/[&<>"']/g, (character) => ({
      "&": "&amp;",
      "<": "&lt;",
      ">": "&gt;",
      '"': "&quot;",
      "'": "&#39;",
    })[character]);
  }

  function safeUrl(url) {
    if (!url) return "";
    try {
      const parsed = new URL(url, window.location.origin);
      if (parsed.protocol === "http:" || parsed.protocol === "https:") {
        return parsed.href;
      }
    } catch (_error) {
      return "";
    }
    return "";
  }

  function shortUrl(url) {
    const safe = safeUrl(url);
    if (!safe) return "";
    try {
      const parsed = new URL(safe);
      const path = parsed.pathname === "/" ? "" : parsed.pathname;
      const text = parsed.hostname.replace(/^www\./, "") + path;
      return text.length > 48 ? `${text.slice(0, 46)}…` : text;
    } catch (_error) {
      return "";
    }
  }

  function numberOr(value, fallback, min, max) {
    const number = Number.parseInt(value, 10);
    if (!Number.isFinite(number)) return fallback;
    return Math.min(max, Math.max(min, number));
  }

  function showToast(message) {
    if (!els.toast) return;
    els.toast.textContent = message;
    els.toast.classList.add("toast--show");
    window.clearTimeout(state.toastTimer);
    state.toastTimer = window.setTimeout(() => {
      els.toast.classList.remove("toast--show");
    }, 2200);
  }

  function setHealth(kind, text, detail) {
    els.healthDot.className = `dot dot--${kind}`;
    els.healthText.textContent = text;
    els.healthDetail.textContent = detail || "";
    els.healthDetail.title = detail || "";
  }

  function statusTone(result) {
    if (result && result.status === "answered") return "ok";
    if (result && result.status === "retrieved") return "ok";
    if (result && result.status === "no_evidence") return "warn";
    if (result && result.status === "error") return "error";
    return result && result.ok ? "ok" : "error";
  }

  function errorMessage(detail, fallback) {
    if (!detail) return fallback;
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail)) {
      return detail.map((item) => item?.msg || JSON.stringify(item)).join("；");
    }
    return JSON.stringify(detail);
  }

  // -------------------------------------------------------------------- health

  async function loadHealth() {
    try {
      const response = await fetch("/api/health", { cache: "no-store" });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const data = await response.json();
      const llm = data.llm || {};
      const search = data.search || {};
      const providerName = PROVIDER_LABELS[search.default_provider] || search.default_provider || "搜索";
      if (llm.configured) {
        const auth = llm.auth_mode === "dsh_account" ? "DSH 账号" : "API Key";
        setHealth(
          "ok",
          `模型在线 · ${llm.model || "已配置"}`,
          `搜索：${providerName} · 凭据：${auth}`,
        );
      } else {
        setHealth(
          "warn",
          "模型未连接 · 可仅检索",
          llm.error || "请设置模型凭据，或勾选“只检索证据”。",
        );
      }
    } catch (error) {
      setHealth("bad", "服务不可达", error instanceof Error ? error.message : String(error));
    }
  }

  // -------------------------------------------------------------------- recent

  function readRecent() {
    try {
      const raw = window.localStorage.getItem(RECENT_KEY);
      const parsed = raw ? JSON.parse(raw) : [];
      return Array.isArray(parsed) ? parsed.filter((item) => typeof item === "string" && item.trim()).slice(0, 5) : [];
    } catch (_error) {
      return [];
    }
  }

  function writeRecent(list) {
    try {
      window.localStorage.setItem(RECENT_KEY, JSON.stringify(list));
    } catch (_error) {
      // Private mode or storage disabled: recent questions are a convenience only.
    }
  }

  function pushRecent(question) {
    const normalized = question.trim();
    if (!normalized) return;
    const list = [normalized, ...readRecent().filter((item) => item !== normalized)].slice(0, 5);
    writeRecent(list);
    renderRecent(list);
  }

  function renderRecent(list = readRecent()) {
    if (!els.recentList) return;
    if (!list.length) {
      els.recentList.innerHTML = '<p class="recent-empty">还没有查询记录。</p>';
      els.clearRecent.hidden = true;
      return;
    }
    els.clearRecent.hidden = false;
    els.recentList.innerHTML = list
      .map((question) => {
        const display = question.length > 48 ? `${question.slice(0, 46)}…` : question;
        return `<button type="button" class="recent-item" data-question="${escapeHtml(question)}" title="${escapeHtml(question)}">${escapeHtml(display)}</button>`;
      })
      .join("");
  }

  // ------------------------------------------------------------ loading/status

  function showLoading(question) {
    state.loading = true;
    state.lastResult = null;
    if (els.submit) els.submit.disabled = true;
    if (els.submitText) els.submitText.textContent = "检索中";
    els.form.setAttribute("aria-busy", "true");
    els.workspace.hidden = false;
    els.status.innerHTML =
      '<span class="status-badge status-badge--warn">正在联网检索</span>' +
      '<span>正在规划查询、搜索网页、抓取正文并排序证据…</span>';
    els.notice.hidden = true;
    els.answerCard.hidden = true;
    els.sourcesSection.hidden = true;
    els.evidenceDetails.hidden = true;
    els.rawDetails.hidden = true;
    els.traceTotal.textContent = "…";
    els.traceList.innerHTML =
      '<li class="trace-empty">正在执行查询规划 → 搜索 → 抓取 → 切块 → 检索 → 作答。</li>';

    if (!state.loadingCard) {
      const card = document.createElement("div");
      card.id = "loading-card";
      card.className = "loading-card";
      card.innerHTML =
        '<div class="loading-title">检索台正在工作</div>' +
        '<div class="loading-lines" aria-hidden="true"><span></span><span></span><span></span></div>';
      els.workspace.insertBefore(card, els.answerCard);
      state.loadingCard = card;
    }
  }

  function hideLoading() {
    state.loading = false;
    if (els.submit) els.submit.disabled = false;
    if (els.submitText) els.submitText.textContent = "开始检索";
    els.form.removeAttribute("aria-busy");
    if (state.loadingCard) {
      state.loadingCard.remove();
      state.loadingCard = null;
    }
  }

  // ------------------------------------------------------------------- render

  function renderNotice(result) {
    const show = (kind, title, message) => {
      els.notice.className = "notice";
      els.notice.hidden = false;
      els.notice.innerHTML =
        `<div class="notice-card notice-card--${kind}">` +
        `<h3>${escapeHtml(title)}</h3><p>${escapeHtml(message)}</p>` +
        "</div>";
    };

    if (result.answer) {
      els.notice.hidden = true;
      els.notice.innerHTML = "";
      return;
    }
    if (result.error) {
      const kind = result.status === "no_evidence" ? "warn" : "error";
      const title = result.status === "no_evidence" ? "没有找到足够的证据" : "这次检索没有完成";
      show(kind, title, result.error);
      return;
    }
    if (result.status === "retrieved") {
      show(
        "warn",
        "仅检索模式",
        "证据已经检索并编号完成，但本次没有调用模型生成答案。展开下方“编号证据”即可查看，或取消勾选后重新提问。",
      );
      return;
    }
    els.notice.hidden = true;
    els.notice.innerHTML = "";
  }

  function renderAnswer(result) {
    if (!result.answer) {
      els.answerCard.hidden = true;
      els.copyBtn.hidden = true;
      return;
    }
    const escaped = escapeHtml(result.answer);
    els.answerBody.innerHTML = escaped.replace(
      /\[(\d+)\]/g,
      '<a class="cite" href="#source-$1" aria-label="查看来源 $1">[$1]</a>',
    );

    const quality = result.quality || {};
    const invalid = result.citations?.invalid_citations || quality.invalid_citations || [];
    const bits = [];
    if (quality.has_citations) {
      bits.push(`引用 ${quality.cited_sources ?? 0} / ${quality.used_sources ?? 0} 个来源`);
    } else {
      bits.push("答案中未检测到引用编号");
    }
    if (Array.isArray(invalid) && invalid.length) {
      bits.push(`丢弃越界编号：${invalid.join(", ")}`);
    }
    if (result.meta?.model) {
      bits.push(`模型：${result.meta.model}`);
    }
    if (result.usage?.total) {
      bits.push(`${result.usage.total} tokens`);
    }
    els.answerMeta.innerHTML = bits.map((bit) => `<span>${escapeHtml(bit)}</span>`).join("");

    const warnings = [];
    if (Array.isArray(invalid) && invalid.length) {
      warnings.push(`模型引用了不存在的来源编号 ${invalid.join(", ")}，这些编号已被自动删除。`);
    }
    if (!quality.has_citations) {
      warnings.push("答案没有可核对的来源编号，请谨慎采用。");
    }
    let warningHtml = "";
    if (warnings.length) {
      warningHtml = `<div class="answer-warning">${warnings.map(escapeHtml).join(" ")}</div>`;
    }
    const existingWarning = els.answerCard.querySelector(".answer-warning");
    if (existingWarning) existingWarning.remove();
    els.answerMeta.insertAdjacentHTML("beforebegin", warningHtml);

    els.copyBtn.hidden = false;
    els.answerCard.hidden = false;
  }

  function renderSources(result) {
    const sources = Array.isArray(result.sources) ? result.sources : [];
    if (!sources.length) {
      els.sourcesSection.hidden = true;
      return;
    }
    const hitById = new Map(
      (result.retrieval?.used_hits || [])
        .filter((hit) => hit && hit.chunk_id)
        .map((hit) => [hit.chunk_id, hit]),
    );

    els.sourcesCount.textContent = `${sources.length} 个来源`;
    els.sourcesList.innerHTML = sources
      .map((source) => {
        const safe = safeUrl(source.url);
        const displayUrl = shortUrl(source.url) || safe || "（无 URL）";
        const excerpts = (source.chunk_ids || [])
          .map((chunkId) => hitById.get(chunkId)?.text || "")
          .filter(Boolean)
          .join(" ")
          .replace(/\s+/g, " ")
          .trim();
        const excerpt = excerpts.length > 230 ? `${excerpts.slice(0, 228)}…` : excerpts;
        const badges = [];
        if (source.cited) badges.push('<span class="source-badge source-badge--cited">已引用</span>');
        if (source.from_snippet) badges.push('<span class="source-badge">仅摘要</span>');
        const date = source.published ? `<span>${escapeHtml(source.published)}</span>` : "";
        const site = source.site ? `<span>${escapeHtml(source.site)}</span>` : "";
        const titleInner = safe
          ? `<a href="${escapeHtml(safe)}" target="_blank" rel="noopener noreferrer">${escapeHtml(source.title || "未命名网页")}</a>`
          : escapeHtml(source.title || "未命名网页");
        const link = safe
          ? `<a class="source-card__link" href="${escapeHtml(safe)}" target="_blank" rel="noopener noreferrer">${escapeHtml(displayUrl)} ↗</a>`
          : `<span class="source-card__link">${escapeHtml(displayUrl)}</span>`;
        return (
          `<article class="source-card${source.cited ? " source-card--cited" : ""}" id="source-${escapeHtml(source.id)}">` +
          '<div class="source-card__top">' +
          `<span class="source-num">${escapeHtml(source.id)}</span>` +
          badges.join("") +
          "</div>" +
          `<h3 class="source-card__title">${titleInner}</h3>` +
          `<div class="source-card__meta">${site}${date}</div>` +
          (excerpt ? `<p class="source-card__excerpt">${escapeHtml(excerpt)}</p>` : "") +
          link +
          "</article>"
        );
      })
      .join("");
    els.sourcesSection.hidden = false;
  }

  function renderEvidence(result) {
    const context = result.context || "";
    if (!context) {
      els.evidenceDetails.hidden = true;
      return;
    }
    els.evidenceCount.textContent = `${result.context_chars || context.length} 字符 · ${(result.sources || []).length} 个来源`;
    els.evidenceContext.textContent = context;
    els.evidenceDetails.open = false;
    els.evidenceDetails.hidden = false;
  }

  function renderTrace(result) {
    const timeline = Array.isArray(result.timeline) ? result.timeline : [];
    const planQueries = Array.isArray(result.plan?.queries) ? result.plan.queries : [];
    const items = timeline
      .map((stage) => {
        const label = STAGE_LABELS[stage.stage] || stage.stage || "阶段";
        const queryChips =
          stage.stage === "plan" && planQueries.length
            ? `<div class="trace-queries">${planQueries
                .map((query) => `<span class="trace-query">${escapeHtml(query)}</span>`)
                .join("")}</div>`
            : "";
        const summary = stage.summary ? `<p class="trace-item__summary">${escapeHtml(stage.summary)}</p>` : "";
        return (
          '<li class="trace-item trace-item--done">' +
          '<div class="trace-item__head">' +
          `<span class="trace-item__stage">${String(timeline.indexOf(stage) + 1).padStart(2, "0")} · ${escapeHtml(label)}</span>` +
          `<span class="trace-item__ms">${Number(stage.elapsed_ms || 0)} ms</span>` +
          "</div>" +
          summary +
          queryChips +
          "</li>"
        );
      })
      .join("");

    const failed = result.status === "error";
    const errorItem = failed
      ? '<li class="trace-item trace-item--error">' +
        '<div class="trace-item__head"><span class="trace-item__stage">中断</span></div>' +
        `<p class="trace-item__summary">${escapeHtml(result.error || "流程在中途失败")}</p></li>`
      : "";

    if (!timeline.length && !errorItem) {
      els.traceList.innerHTML = '<li class="trace-empty">这次没有返回阶段轨迹。</li>';
    } else {
      els.traceList.innerHTML = items + errorItem;
    }
    els.traceTotal.textContent = Number.isFinite(Number(result.elapsed_ms))
      ? `${Number(result.elapsed_ms)} ms`
      : "";
  }

  function renderResult(result) {
    state.lastResult = result;
    els.workspace.hidden = false;

    const tone = statusTone(result);
    const statusLabel = STATUS_LABELS[result.status] || result.status || "完成";
    const metaBits = [];
    if (Number.isFinite(Number(result.elapsed_ms))) metaBits.push(`${Number(result.elapsed_ms)} ms`);
    if (result.usage?.total) metaBits.push(`${result.usage.total} tokens`);
    if (result.meta?.search_provider) {
      const provider = PROVIDER_LABELS[result.meta.search_provider] || result.meta.search_provider;
      metaBits.push(`搜索 ${provider}`);
    }
    if (result.meta?.request?.retrieve_only) metaBits.push("仅检索");
    els.status.innerHTML =
      `<span class="status-badge status-badge--${tone}">${escapeHtml(statusLabel)}</span>` +
      `<span>${escapeHtml(metaBits.join(" · "))}</span>` +
      (result.question ? `<span class="status-meta">${escapeHtml(result.question)}</span>` : "");

    renderNotice(result);
    renderAnswer(result);
    renderSources(result);
    renderEvidence(result);
    renderTrace(result);

    els.rawJson.textContent = JSON.stringify(result, null, 2);
    els.rawDetails.open = false;
    els.rawDetails.hidden = false;
  }

  function renderFatal(message) {
    state.lastResult = null;
    els.workspace.hidden = false;
    els.status.innerHTML = '<span class="status-badge status-badge--error">请求失败</span>';
    els.notice.className = "notice";
    els.notice.hidden = false;
    els.notice.innerHTML =
      '<div class="notice-card notice-card--error">' +
      "<h3>这次请求没有完成</h3>" +
      `<p>${escapeHtml(message)}</p>` +
      "</div>";
    els.answerCard.hidden = true;
    els.sourcesSection.hidden = true;
    els.evidenceDetails.hidden = true;
    els.rawDetails.hidden = true;
    els.traceList.innerHTML = '<li class="trace-empty">没有可显示的阶段轨迹。</li>';
    els.traceTotal.textContent = "";
  }

  // --------------------------------------------------------------------- flow

  function requestPayload(question) {
    const retrieveOnly = Boolean(els.retrieveOnly.checked);
    return {
      question,
      retrieve_only: retrieveOnly,
      provider: els.provider.value,
      fetch_top: numberOr(els.fetchTop.value, 5, 1, 8),
      top_k: numberOr(els.topK.value, 6, 1, 12),
      max_sources: numberOr(els.maxSources.value, 5, 1, 10),
      rewrite: retrieveOnly ? false : Boolean(els.rewrite.checked),
    };
  }

  async function handleSubmit(event) {
    event.preventDefault();
    if (state.loading) return;

    const question = els.question.value.trim();
    if (!question) {
      showToast("先写下你想查的问题");
      els.question.focus();
      return;
    }

    showLoading(question);
    const workspaceTop = els.workspace.getBoundingClientRect().top + window.scrollY - 18;
    window.scrollTo({
      top: workspaceTop,
      behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth",
    });

    const controller = new AbortController();
    state.controller = controller;
    const timer = window.setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);

    try {
      const response = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(requestPayload(question)),
        signal: controller.signal,
      });
      const text = await response.text();
      let data = null;
      try {
        data = text ? JSON.parse(text) : null;
      } catch (_error) {
        throw new Error(`服务返回了非 JSON 响应（HTTP ${response.status}）`);
      }
      if (!response.ok) {
        throw new Error(errorMessage(data?.detail, `服务返回 HTTP ${response.status}`));
      }
      if (!data || typeof data !== "object") throw new Error("服务返回了空结果");
      renderResult(data);
      pushRecent(question);
    } catch (error) {
      if (error && error.name === "AbortError") {
        renderFatal(`请求超过 ${Math.round(REQUEST_TIMEOUT_MS / 1000)} 秒仍未完成，已中止。可以缩小检索规模后重试。`);
      } else {
        renderFatal(error instanceof Error ? error.message : String(error));
      }
    } finally {
      window.clearTimeout(timer);
      hideLoading();
      if (state.controller === controller) state.controller = null;
    }
  }

  async function copyAnswer() {
    const answer = state.lastResult?.answer;
    if (!answer) return;
    try {
      await navigator.clipboard.writeText(answer);
      showToast("答案已复制");
    } catch (_error) {
      const area = document.createElement("textarea");
      area.value = answer;
      area.setAttribute("readonly", "");
      area.style.position = "fixed";
      area.style.opacity = "0";
      document.body.appendChild(area);
      area.select();
      try {
        document.execCommand("copy");
        showToast("答案已复制");
      } catch (_copyError) {
        showToast("复制失败，请手动选择文本");
      }
      area.remove();
    }
  }

  function init() {
    if (els.year) els.year.textContent = String(new Date().getFullYear());
    renderRecent();
    loadHealth();

    els.form.addEventListener("submit", handleSubmit);
    els.copyBtn.addEventListener("click", copyAnswer);

    document.querySelectorAll(".example").forEach((button) => {
      button.addEventListener("click", () => {
        els.question.value = button.dataset.q || "";
        els.question.focus();
        els.question.setSelectionRange(els.question.value.length, els.question.value.length);
      });
    });

    els.question.addEventListener("keydown", (event) => {
      if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
        event.preventDefault();
        els.form.requestSubmit();
      }
    });

    els.recentList.addEventListener("click", (event) => {
      const button = event.target.closest(".recent-item");
      if (!button) return;
      els.question.value = button.dataset.question || "";
      els.question.focus();
      window.scrollTo({
        top: els.form.getBoundingClientRect().top + window.scrollY - 24,
        behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth",
      });
    });

    els.clearRecent.addEventListener("click", () => {
      writeRecent([]);
      renderRecent([]);
      showToast("已清空最近问题");
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
