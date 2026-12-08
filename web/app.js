(() => {
  "use strict";

  /* ------------------------------------------------------------------ setup */
  const API_BASE = location.protocol === "file:" ? "http://127.0.0.1:8000" : "";
  const THEME_KEY = "svu-theme";
  const MODE_KEY = "svu-mode";
  const MODEL_KEY = "svu-model";
  const CONVERSATION_KEY = "svu-conversation";

  const $ = (id) => document.getElementById(id);

  const sidebar = $("sidebar");
  const sidebarOverlay = $("sidebar-overlay");
  const menuBtn = $("menu-btn");
  const historyList = $("history-list");
  const refreshHistoryBtn = $("refresh-history-btn");
  const newChatBtn = $("new-chat-btn");
  const statusDot = $("status-dot");
  const statusText = $("status-text");
  const themeToggle = $("theme-toggle");
  const themeToggleMobile = $("theme-toggle-mobile");
  const themeIcon = $("theme-icon");
  const themeLabel = $("theme-label");
  const chatTitle = $("chat-title");
  const chatSubtitle = $("chat-subtitle");
  const messagesEl = $("messages");
  const welcomeEl = $("welcome");
  const composer = $("composer");
  const questionInput = $("question");
  const sendBtn = $("send-btn");
  const modeHint = $("mode-hint");
  const modeButtons = Array.from(document.querySelectorAll(".mode-btn"));
  const modelPicker = $("model-picker");
  const modelTrigger = $("model-trigger");
  const modelLabel = $("model-label");
  const modelMenu = $("model-menu");

  let useAi = true;
  try {
    useAi = localStorage.getItem(MODE_KEY) !== "noai";
  } catch (error) {
    useAi = true;
  }

  let availableModels = [];
  let selectedModel = "";
  let lastConversationId = "";
  try {
    lastConversationId = localStorage.getItem(CONVERSATION_KEY) || "";
  } catch (error) {
    lastConversationId = "";
  }
  try {
    selectedModel = localStorage.getItem(MODEL_KEY) || "";
  } catch (error) {
    selectedModel = "";
  }

  let currentConversationId = null;
  let conversations = [];
  let isSending = false;

  /* ------------------------------------------------------------------- api */
  async function api(path, options = {}) {
    const response = await fetch(`${API_BASE}${path}`, options);
    const raw = await response.text();
    let data = null;
    try {
      data = raw ? JSON.parse(raw) : null;
    } catch (error) {
      data = raw;
    }
    if (!response.ok) {
      let detail = data;
      if (data && typeof data === "object") {
        detail = data.detail || data.message || JSON.stringify(data);
      }
      throw new Error(typeof detail === "string" ? detail : `HTTP ${response.status}`);
    }
    return data;
  }

  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

  /* -------------------------------------------------------- safe markdown */
  function escapeHtml(value) {
    return String(value).replace(/[&<>"']/g, (char) => ({
      "&": "&amp;",
      "<": "&lt;",
      ">": "&gt;",
      '"': "&quot;",
      "'": "&#39;",
    }[char]));
  }

  function inlineFormat(raw) {
    let text = escapeHtml(raw);

    const codeSpans = [];
    text = text.replace(/`([^`\n]+)`/g, (match, code) => {
      codeSpans.push(code);
      return `\u0000C${codeSpans.length - 1}\u0000`;
    });

    text = text.replace(
      /\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,
      (match, label, url) => `<a href="${url}" target="_blank" rel="noopener noreferrer">${label}</a>`
    );

    text = text.replace(
      /(^|[\s(])(https?:\/\/[^\s<)]+)/g,
      (match, prefix, url) => `${prefix}<a href="${url}" target="_blank" rel="noopener noreferrer">${url}</a>`
    );

    text = text.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
    text = text.replace(/__([^_\n]+)__/g, "<strong>$1</strong>");
    text = text.replace(/(^|[\s(])\*([^*\n]+)\*/g, "$1<em>$2</em>");
    text = text.replace(/(^|[\s(])_([^_\n]+)_/g, "$1<em>$2</em>");

    text = text.replace(/\u0000C(\d+)\u0000/g, (match, index) => `<code>${codeSpans[Number(index)]}</code>`);
    return text;
  }

  function renderMarkdown(markdown) {
    const lines = String(markdown || "").replace(/\r\n?/g, "\n").split("\n");
    const out = [];
    let paragraph = [];
    let listType = null;
    let listItems = [];

    const flushParagraph = () => {
      if (paragraph.length) {
        out.push(`<p>${paragraph.map(inlineFormat).join("<br>")}</p>`);
        paragraph = [];
      }
    };

    const flushList = () => {
      if (listType && listItems.length) {
        const items = listItems.map((item) => `<li>${inlineFormat(item)}</li>`).join("");
        out.push(`<${listType}>${items}</${listType}>`);
      }
      listType = null;
      listItems = [];
    };

    let index = 0;
    while (index < lines.length) {
      const line = lines[index];

      if (!line.trim()) {
        flushParagraph();
        flushList();
        index += 1;
        continue;
      }

      const fence = line.match(/^\s*```([\w+-]*)\s*$/);
      if (fence) {
        flushParagraph();
        flushList();
        const language = fence[1];
        const code = [];
        index += 1;
        while (index < lines.length && !/^\s*```\s*$/.test(lines[index])) {
          code.push(lines[index]);
          index += 1;
        }
        index += 1;
        const langClass = language ? ` class="language-${escapeHtml(language)}"` : "";
        out.push(`<pre><code${langClass}>${escapeHtml(code.join("\n"))}</code></pre>`);
        continue;
      }

      const heading = line.match(/^\s*(#{1,6})\s+(.*)$/);
      if (heading) {
        flushParagraph();
        flushList();
        const level = heading[1].length;
        out.push(`<h${level}>${inlineFormat(heading[2].trim())}</h${level}>`);
        index += 1;
        continue;
      }

      if (/^\s*(?:---+|\*\*\*+|___+)\s*$/.test(line)) {
        flushParagraph();
        flushList();
        out.push("<hr>");
        index += 1;
        continue;
      }

      if (/^\s*>\s?/.test(line)) {
        flushParagraph();
        flushList();
        const quote = [];
        while (index < lines.length && /^\s*>\s?/.test(lines[index])) {
          quote.push(lines[index].replace(/^\s*>\s?/, ""));
          index += 1;
        }
        out.push(`<blockquote>${quote.map(inlineFormat).join("<br>")}</blockquote>`);
        continue;
      }

      const unordered = line.match(/^\s*[-*+]\s+(.*)$/);
      if (unordered) {
        flushParagraph();
        if (listType !== "ul") {
          flushList();
          listType = "ul";
        }
        listItems.push(unordered[1]);
        index += 1;
        continue;
      }

      const ordered = line.match(/^\s*\d+[.)]\s+(.*)$/);
      if (ordered) {
        flushParagraph();
        if (listType !== "ol") {
          flushList();
          listType = "ol";
        }
        listItems.push(ordered[1]);
        index += 1;
        continue;
      }

      flushList();
      paragraph.push(line.trim());
      index += 1;
    }

    flushParagraph();
    flushList();
    return out.join("\n");
  }

  /* --------------------------------------------------------------- messages */
  function scrollToBottom() {
    messagesEl.scrollTop = messagesEl.scrollHeight;
  }

  function removeWelcome() {
    if (welcomeEl && welcomeEl.parentNode) {
      welcomeEl.remove();
    }
  }

  function showWelcome() {
    messagesEl.replaceChildren(welcomeEl);
  }

  function rememberConversation(id) {
    lastConversationId = id || "";
    try {
      if (lastConversationId) {
        localStorage.setItem(CONVERSATION_KEY, lastConversationId);
      } else {
        localStorage.removeItem(CONVERSATION_KEY);
      }
    } catch (error) {
      /* storage can be unavailable */
    }
  }

  function appendUserMessage(text) {
    removeWelcome();
    const article = document.createElement("article");
    article.className = "message user";
    const bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.dir = "auto";
    bubble.textContent = text;
    article.appendChild(bubble);
    messagesEl.appendChild(article);
    scrollToBottom();
  }

  function makeChip(text, tone = "") {
    const chip = document.createElement("span");
    chip.className = `chip${tone ? ` ${tone}` : ""}`;
    chip.textContent = text;
    return chip;
  }

  function buildSources(sources) {
    const details = document.createElement("details");
    details.className = "sources";

    const summary = document.createElement("summary");
    summary.textContent = `المصادر المسترجعة (${sources.length})`;
    details.appendChild(summary);

    sources.forEach((source, index) => {
      const item = document.createElement("div");
      item.className = "source-item";

      const tags = document.createElement("div");
      tags.className = "source-tags";

      const indexTag = document.createElement("span");
      indexTag.className = "tag is-accent";
      indexTag.textContent = `#${index + 1}`;
      tags.appendChild(indexTag);

      [source.college, source.university_type, source.student_type, source.source_file]
        .filter(Boolean)
        .forEach((value) => {
          const tag = document.createElement("span");
          tag.className = "tag";
          tag.textContent = String(value);
          tags.appendChild(tag);
        });

      if (typeof source.similarity === "number") {
        const similarityTag = document.createElement("span");
        similarityTag.className = "tag";
        similarityTag.textContent = `تشابه ${source.similarity.toFixed(3)}`;
        tags.appendChild(similarityTag);
      }

      item.appendChild(tags);

      const text = document.createElement("p");
      text.className = "source-text";
      text.dir = "auto";
      text.textContent = source.text || "";
      item.appendChild(text);

      details.appendChild(item);
    });

    return details;
  }

  function appendAssistantMessage(data) {
    removeWelcome();

    const article = document.createElement("article");
    article.className = "message assistant";

    const avatar = document.createElement("div");
    avatar.className = "avatar";
    avatar.setAttribute("aria-hidden", "true");
    avatar.textContent = "SV";

    const body = document.createElement("div");
    body.className = "assistant-body";

    const markdown = document.createElement("div");
    markdown.className = "markdown";
    markdown.dir = "auto";
    markdown.innerHTML = renderMarkdown(data.answer || "");
    body.appendChild(markdown);

    const chips = [];
    chips.push(makeChip(data.mode === "no_ai" ? "بدون AI" : "AI", data.mode === "no_ai" ? "" : "is-accent"));
    if (data.cached) {
      chips.push(makeChip("⚡ من الكاش", "is-accent"));
    } else if (data.retrieval_cached) {
      chips.push(makeChip("استرجاع مخزّن"));
    }
    if (data.language) {
      chips.push(makeChip(data.language === "ar" ? "عربي" : "English"));
    }
    if (data.grounded === false) {
      chips.push(makeChip("لا توجد إجابة مؤكدة", "is-warn"));
    }

    const meta = document.createElement("div");
    meta.className = "message-meta";
    chips.forEach((chip) => meta.appendChild(chip));
    body.appendChild(meta);

    if (Array.isArray(data.sources) && data.sources.length) {
      body.appendChild(buildSources(data.sources));
    }

    article.append(avatar, body);
    messagesEl.appendChild(article);
    scrollToBottom();
  }

  function appendTyping() {
    removeWelcome();
    const article = document.createElement("article");
    article.className = "message assistant";
    article.innerHTML =
      '<div class="avatar" aria-hidden="true">SV</div>' +
      '<div class="typing" aria-label="جارٍ التفكير">' +
      "<span></span><span></span><span></span></div>";
    messagesEl.appendChild(article);
    scrollToBottom();
    return article;
  }

  function appendError(message) {
    removeWelcome();
    const article = document.createElement("article");
    article.className = "message assistant";

    const avatar = document.createElement("div");
    avatar.className = "avatar";
    avatar.setAttribute("aria-hidden", "true");
    avatar.textContent = "SV";

    const body = document.createElement("div");
    body.className = "assistant-body";

    const box = document.createElement("div");
    box.className = "error-box";
    box.textContent = message;

    body.appendChild(box);
    article.append(avatar, body);
    messagesEl.appendChild(article);
    scrollToBottom();
  }

  /* ------------------------------------------------------------------ theme */
  function activeTheme() {
    return document.documentElement.dataset.theme === "dark" ? "dark" : "light";
  }

  function setTheme(theme) {
    document.documentElement.dataset.theme = theme;
    try {
      localStorage.setItem(THEME_KEY, theme);
    } catch (error) {
      /* storage can be unavailable */
    }
    const isDark = theme === "dark";
    themeIcon.textContent = isDark ? "☀" : "☾";
    themeLabel.textContent = isDark ? "الوضع الفاتح" : "الوضع الداكن";
    themeToggleMobile.textContent = isDark ? "☀" : "☾";
    themeToggleMobile.setAttribute(
      "aria-label",
      isDark ? "التبديل إلى الوضع الفاتح" : "التبديل إلى الوضع الداكن"
    );
  }

  function toggleTheme() {
    setTheme(activeTheme() === "dark" ? "light" : "dark");
  }

  /* ------------------------------------------------------------- AI toggle */
  function setMode(mode) {
    useAi = mode === "ai";
    try {
      localStorage.setItem(MODE_KEY, useAi ? "ai" : "noai");
    } catch (error) {
      /* storage can be unavailable */
    }
    modeButtons.forEach((button) => {
      const active = button.dataset.mode === mode;
      button.classList.toggle("is-active", active);
      button.setAttribute("aria-pressed", String(active));
    });
    modeHint.textContent = useAi ? "الوضع الحالي: مع AI" : "الوضع الحالي: بدون AI (قالب منسق)";
    modelPicker.hidden = !useAi;
  }

  /* ------------------------------------------------------------ model list */
  async function loadModels() {
    try {
      const data = await api("/models");
      availableModels = Array.isArray(data && data.models) ? data.models : [];
      const fallback = (data && data.default) || "";

      if (selectedModel && availableModels.some((model) => model.id === selectedModel)) {
        /* keep the saved choice */
      } else if (fallback && availableModels.some((model) => model.id === fallback)) {
        selectedModel = fallback;
      } else if (availableModels.length) {
        selectedModel = availableModels[0].id;
      } else {
        selectedModel = "";
      }

      modelLabel.textContent = selectedModel || "الموديل الافتراضي";
      modelTrigger.disabled = availableModels.length === 0;
      renderModelMenu();
    } catch (error) {
      availableModels = [];
      selectedModel = "";
      modelLabel.textContent = "الموديل الافتراضي";
      modelTrigger.disabled = true;
      renderModelMenu();
    }
  }

  function renderModelMenu() {
    modelMenu.replaceChildren();
    availableModels.forEach((model) => {
      const option = document.createElement("button");
      option.type = "button";
      option.className = `model-option${model.id === selectedModel ? " is-selected" : ""}`;
      option.setAttribute("role", "option");
      option.setAttribute("aria-selected", String(model.id === selectedModel));

      const id = document.createElement("span");
      id.className = "model-option-id";
      id.textContent = model.id;
      option.appendChild(id);

      if (model.display_name && model.display_name !== model.id) {
        const name = document.createElement("span");
        name.className = "model-option-name";
        name.textContent = model.display_name;
        option.appendChild(name);
      }

      option.addEventListener("click", () => selectModel(model.id));
      modelMenu.appendChild(option);
    });
  }

  function selectModel(modelId) {
    selectedModel = modelId;
    modelLabel.textContent = selectedModel || "الموديل الافتراضي";
    try {
      localStorage.setItem(MODEL_KEY, selectedModel);
    } catch (error) {
      /* storage can be unavailable */
    }
    renderModelMenu();
    closeModelMenu();
    modelTrigger.focus();
  }

  function openModelMenu() {
    if (modelTrigger.disabled) return;
    modelMenu.hidden = false;
    modelTrigger.setAttribute("aria-expanded", "true");
  }

  function closeModelMenu() {
    modelMenu.hidden = true;
    modelTrigger.setAttribute("aria-expanded", "false");
  }

  /* ----------------------------------------------------------------- health */
  async function checkHealth(attempts = 3) {
    for (let attempt = 0; attempt < attempts; attempt += 1) {
      try {
        const health = await api("/health");
        statusDot.className = "status-dot is-ok";
        statusText.textContent = `${health.gemini_model || "Gemini"} · ${health.indexed_chunks ?? 0} مقطع`;
        return;
      } catch (error) {
        if (attempt < attempts - 1) {
          await sleep(700);
        }
      }
    }
    statusDot.className = "status-dot is-err";
    statusText.textContent = "تعذر الاتصال بالسيرفر";
  }

  /* ---------------------------------------------------------------- history */
  function formatWhen(iso) {
    if (!iso) return "";
    const date = new Date(iso);
    if (Number.isNaN(date.getTime())) return "";
    const now = new Date();
    if (date.toDateString() === now.toDateString()) {
      return date.toLocaleTimeString("ar-EG", { hour: "2-digit", minute: "2-digit" });
    }
    return date.toLocaleDateString("ar-EG", { day: "numeric", month: "short" });
  }

  function setActiveHistory(id) {
    historyList.querySelectorAll(".history-item").forEach((item) => {
      item.classList.toggle("is-active", item.dataset.id === id);
    });
  }

  function renderHistory() {
    historyList.replaceChildren();

    if (!conversations.length) {
      const empty = document.createElement("p");
      empty.className = "history-empty";
      empty.textContent = "لا توجد محادثات محفوظة بعد.";
      historyList.appendChild(empty);
      return;
    }

    conversations.forEach((conversation) => {
      const item = document.createElement("div");
      item.className = `history-item${conversation.id === currentConversationId ? " is-active" : ""}`;
      item.dataset.id = conversation.id;

      const open = document.createElement("button");
      open.type = "button";
      open.className = "history-open";
      open.title = conversation.title || "محادثة";

      const title = document.createElement("span");
      title.className = "history-title";
      title.textContent = conversation.title || "محادثة";

      const meta = document.createElement("span");
      meta.className = "history-meta";
      meta.textContent = `${conversation.message_count || 0} رسالة · ${formatWhen(conversation.updated_at)}`;

      open.append(title, meta);
      open.addEventListener("click", () => openConversation(conversation.id));

      const remove = document.createElement("button");
      remove.type = "button";
      remove.className = "history-delete";
      remove.title = "حذف المحادثة";
      remove.setAttribute("aria-label", `حذف ${conversation.title || "المحادثة"}`);
      remove.textContent = "✕";
      remove.addEventListener("click", (event) => {
        event.stopPropagation();
        deleteConversation(conversation.id);
      });

      item.append(open, remove);
      historyList.appendChild(item);
    });
  }

  async function loadHistory() {
    try {
      const data = await api("/history");
      conversations = Array.isArray(data && data.conversations) ? data.conversations : [];
      renderHistory();
    } catch (error) {
      conversations = [];
      historyList.replaceChildren();
      const message = document.createElement("p");
      message.className = "history-empty";
      message.textContent = "تعذر تحميل المحادثات.";
      historyList.appendChild(message);
    }
  }

  async function restoreLastConversation() {
    await loadHistory();
    if (!conversations.length) return;
    const target =
      conversations.find((conversation) => conversation.id === lastConversationId) ||
      conversations[0];
    await openConversation(target.id);
  }

  async function openConversation(id) {
    if (isSending) return;
    try {
      const conversation = await api(`/history/${encodeURIComponent(id)}`);
      currentConversationId = conversation.id;
      rememberConversation(currentConversationId);
      chatTitle.textContent = conversation.title || "محادثة";
      chatSubtitle.textContent = `${conversation.messages.length} رسالة محفوظة · تُفتح بدون استهلاك Tokens`;

      messagesEl.replaceChildren();
      if (!conversation.messages.length) {
        showWelcome();
      } else {
        conversation.messages.forEach((message) => {
          if (message.role === "user") {
            appendUserMessage(message.content);
          } else {
            appendAssistantMessage({
              answer: message.content,
              mode: message.mode,
              cached: message.cached,
              grounded: message.grounded,
              language: message.language,
              sources: message.sources || [],
            });
          }
        });
      }

      setActiveHistory(id);
      closeSidebar();
      scrollToBottom();
    } catch (error) {
      appendError(`تعذر فتح المحادثة: ${error.message}`);
    }
  }

  async function deleteConversation(id) {
    if (!window.confirm("حذف هذه المحادثة نهائياً؟")) return;
    try {
      await api(`/history/${encodeURIComponent(id)}`, { method: "DELETE" });
      conversations = conversations.filter((conversation) => conversation.id !== id);
      if (currentConversationId === id) {
        newChat();
      }
      renderHistory();
    } catch (error) {
      window.alert(`تعذر حذف المحادثة: ${error.message}`);
    }
  }

  function newChat() {
    if (isSending) return;
    currentConversationId = null;
    rememberConversation(null);
    chatTitle.textContent = "محادثة جديدة";
    chatSubtitle.textContent = "اسأل عن التقديم، الشروط، الأوراق، أو المصاريف";
    showWelcome();
    setActiveHistory(null);
    closeSidebar();
    questionInput.focus();
  }

  /* --------------------------------------------------------------- sending */
  function autoGrow() {
    questionInput.style.height = "auto";
    questionInput.style.height = `${Math.min(questionInput.scrollHeight, 180)}px`;
  }

  function updateSendState() {
    sendBtn.disabled = isSending || !questionInput.value.trim();
  }

  async function sendMessage() {
    const question = questionInput.value.trim();
    if (!question || isSending) return;

    isSending = true;
    questionInput.value = "";
    autoGrow();
    updateSendState();

    appendUserMessage(question);
    const typing = appendTyping();

    try {
      const payload = { question, use_ai: useAi };
      if (useAi && selectedModel) {
        payload.model = selectedModel;
      }
      if (currentConversationId) {
        payload.conversation_id = currentConversationId;
      }

      const result = await api("/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      typing.remove();
      if (result.conversation_id) {
        currentConversationId = result.conversation_id;
        rememberConversation(currentConversationId);
      }
      appendAssistantMessage(result);

      await loadHistory();
      setActiveHistory(currentConversationId);

      const current = conversations.find((conversation) => conversation.id === currentConversationId);
      if (current) {
        chatTitle.textContent = current.title;
        chatSubtitle.textContent = `${current.message_count} رسالة محفوظة · تُفتح لاحقاً بدون استهلاك Tokens`;
      }
    } catch (error) {
      typing.remove();
      appendError(error.message || "تعذر إرسال السؤال.");
    } finally {
      isSending = false;
      updateSendState();
      questionInput.focus();
    }
  }

  /* ---------------------------------------------------------------- sidebar */
  function openSidebar() {
    sidebar.classList.add("is-open");
    sidebarOverlay.hidden = false;
    menuBtn.setAttribute("aria-expanded", "true");
  }

  function closeSidebar() {
    sidebar.classList.remove("is-open");
    sidebarOverlay.hidden = true;
    menuBtn.setAttribute("aria-expanded", "false");
  }

  /* ----------------------------------------------------------------- events */
  modeButtons.forEach((button) => {
    button.addEventListener("click", () => setMode(button.dataset.mode));
  });

  modelTrigger.addEventListener("click", () => {
    if (modelMenu.hidden) {
      openModelMenu();
    } else {
      closeModelMenu();
    }
  });

  modelTrigger.addEventListener("keydown", (event) => {
    if (event.key === "ArrowDown") {
      event.preventDefault();
      openModelMenu();
      const first = modelMenu.querySelector(".model-option");
      if (first) first.focus();
    }
  });

  modelMenu.addEventListener("keydown", (event) => {
    const options = Array.from(modelMenu.querySelectorAll(".model-option"));
    const index = options.indexOf(document.activeElement);
    if (event.key === "ArrowDown") {
      event.preventDefault();
      options[Math.min(index + 1, options.length - 1)]?.focus();
    } else if (event.key === "ArrowUp") {
      event.preventDefault();
      options[Math.max(index - 1, 0)]?.focus();
    } else if (event.key === "Escape") {
      closeModelMenu();
      modelTrigger.focus();
    }
  });

  document.addEventListener("click", (event) => {
    if (!modelPicker.contains(event.target)) closeModelMenu();
  });

  themeToggle.addEventListener("click", toggleTheme);
  themeToggleMobile.addEventListener("click", toggleTheme);

  newChatBtn.addEventListener("click", newChat);
  refreshHistoryBtn.addEventListener("click", () => {
    loadHistory();
    checkHealth(1);
  });

  menuBtn.addEventListener("click", () => {
    if (sidebar.classList.contains("is-open")) {
      closeSidebar();
    } else {
      openSidebar();
    }
  });
  sidebarOverlay.addEventListener("click", closeSidebar);
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      closeSidebar();
      closeModelMenu();
    }
  });

  composer.addEventListener("submit", (event) => {
    event.preventDefault();
    sendMessage();
  });

  questionInput.addEventListener("input", () => {
    autoGrow();
    updateSendState();
  });

  questionInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      composer.requestSubmit();
    }
  });

  messagesEl.addEventListener("click", (event) => {
    const suggestion = event.target.closest("[data-question]");
    if (!suggestion) return;
    questionInput.value = suggestion.dataset.question || "";
    autoGrow();
    updateSendState();
    questionInput.focus();
  });

  /* ------------------------------------------------------------------- init */
  setTheme(activeTheme());
  setMode(useAi ? "ai" : "noai");
  updateSendState();
  restoreLastConversation();
  loadModels();
  checkHealth();
  questionInput.focus();
})();
