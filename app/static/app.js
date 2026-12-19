"use strict";

(() => {
  const $ = (id) => document.getElementById(id);
  const STORAGE_KEY = "prompt_optimizer_state_v2";
  const PLACEHOLDER_RE = /\{\{\s*([A-Z0-9_]{1,64})\s*\}\}/g;

  const PROFILE_META = {
    involves_math: [
      "math",
      "The task involves arithmetic or numeric computation — feeds judge #04 (use code for math).",
    ],
    involves_char_level: [
      "char-level",
      "Spelling, counting, or character-level work — feeds judge #05 (use code for perception tasks).",
    ],
    factual_recall_risk: [
      "recall risk",
      "Depends on facts the model would recall from its weights — feeds judge #06 (ground it + allow 'I don't know').",
    ],
    source_text_available: [
      "source available",
      "The user has (or could paste) source text — feeds judge #01 (paste the source).",
    ],
    pattern_teachable: [
      "pattern teachable",
      "Output format or style can be taught with input→output examples — feeds judge #07 (few-shot the pattern).",
    ],
    reasoning_heavy: [
      "reasoning-heavy",
      "Needs multi-step reasoning — feeds judges #02 (tokens to think) and #03 (answer last, not first).",
    ],
    refusal_matters: [
      "refusal matters",
      "A confident wrong answer is costly — makes the 'I don't know' refusal demo mandatory in #07.",
    ],
  };

  const BADGE_TIPS = {
    approved:
      "The Critic verified that every applied technique is actually realized in the current prompt text.",
    notApproved:
      "The Critic found unrealized techniques — inspect the Critic report tab before using.",
    revised:
      "An earlier draft failed the Critic's checks; the Writer revised it and the Critic re-checked.",
    applied:
      "How many of the eight techniques are active for this prompt. Skipping is deliberate — see the Techniques tab.",
    model: "The Gemini model that generated this result.",
    taskType: "Task type detected by the use-case analyzer (stage 1).",
    editedInChat:
      "This prompt was modified in follow-up chat and automatically re-checked by the Critic.",
    highStakes:
      "High-stakes mode: enforces refusal demonstration (#07) and human-verification guidance (#08).",
  };

  const PRESETS = [
    {
      title: "Earnings Q&A + YoY growth",
      desc: "Extract revenue figures from pasted quarterly reports and compute exact growth rates.",
      useCase:
        "Answer analyst questions about figures in quarterly earnings reports that users paste in, including computing quarter-over-quarter and year-over-year percentage growth. Wrong numbers or fabricated figures are costly.",
      existingPrompt: "Read this earnings report and answer the user's question concisely.",
      stakes: "high",
      tags: ["high-stakes", "math"],
    },
    {
      title: "Support ticket JSON triage",
      desc: "Classify inbound tickets into priority, category, and escalation JSON for an API.",
      useCase:
        "Classify incoming customer support tickets into category (billing, outage, feature, account, undetermined) and priority (P1-P4) for an automated routing API. When the ticket lacks enough detail, classify as undetermined instead of guessing.",
      existingPrompt: "Classify this support ticket and return only a JSON object with category and priority.",
      stakes: "standard",
      tags: ["json", "few-shot", "api"],
    },
    {
      title: "Contract risk review",
      desc: "Audit pasted vendor contracts against a compliance policy with explicit citations.",
      useCase:
        "Review pasted vendor SaaS contracts against our internal security and legal policy, flagging missing DPA clauses, uncapped liability, or auto-renewal traps. Every finding must quote exact clauses from the contract and say when a clause is not present.",
      existingPrompt: "",
      stakes: "high",
      tags: ["high-stakes", "grounding"],
    },
  ];

  const CHAT_STARTERS = [
    "Show Python google-genai SDK code to call this prompt",
    "Explain why skipped techniques were left out",
    "Make the prompt tighter without weakening any applied technique",
    "Add stricter refusal rules for ambiguous inputs",
  ];

  /* ---------------- State ---------------- */
  let timer = null;
  let activeRunController = null;
  let activeTestController = null;
  const prog = { done: 0, planned: 11 };

  let currentResult = null;
  let promptVersions = []; // [{ label, prompt, critic, source }]
  let activeVersionIdx = -1;
  let viewMode = "raw"; // "raw" | "formatted" | "diff"
  let chatHistory = [];
  let editedInChat = false;
  let pendingClarifyQuestions = [];
  let lastTestOutputText = "";

  /* ---------------- Utilities ---------------- */
  function announce(msg) {
    const el = $("live-announcer");
    el.textContent = "";
    requestAnimationFrame(() => {
      el.textContent = msg;
    });
  }

  function countStats(text) {
    const trimmed = (text || "").trim();
    if (!trimmed) return { words: 0, tokens: 0 };
    const words = trimmed.split(/\s+/).length;
    const tokens = Math.max(1, Math.round(trimmed.length / 4));
    return { words, tokens };
  }

  function extractPlaceholders(promptText) {
    const seen = new Set();
    const list = [];
    const re = new RegExp(PLACEHOLDER_RE.source, "g");
    let m;
    while ((m = re.exec(promptText || "")) !== null) {
      const name = m[1];
      if (!seen.has(name)) {
        seen.add(name);
        list.push(name);
      }
    }
    return list;
  }

  async function copyText(text, btn, idleLabel) {
    try {
      await navigator.clipboard.writeText(text);
      btn.textContent = "Copied ✓";
      announce("Copied to clipboard");
      setTimeout(() => {
        btn.textContent = idleLabel;
      }, 1500);
    } catch {
      btn.textContent = "Copy failed";
      setTimeout(() => {
        btn.textContent = idleLabel;
      }, 1500);
    }
  }

  /* ---------------- Accessible Tooltip ---------------- */
  const tooltipEl = $("info-tooltip");
  let activeTipTrigger = null;

  function showTooltip(trigger, text) {
    if (!text) return;
    activeTipTrigger = trigger;
    tooltipEl.textContent = text;
    tooltipEl.hidden = false;
    const rect = trigger.getBoundingClientRect();
    const tipRect = tooltipEl.getBoundingClientRect();
    let top = rect.top - tipRect.height - 8;
    if (top < 8) top = rect.bottom + 8;
    let left = rect.left + rect.width / 2 - tipRect.width / 2;
    left = Math.max(8, Math.min(left, window.innerWidth - tipRect.width - 8));
    tooltipEl.style.top = `${top}px`;
    tooltipEl.style.left = `${left}px`;
  }

  function hideTooltip() {
    tooltipEl.hidden = true;
    activeTipTrigger = null;
  }

  function wireInfoButton(btn, tipText) {
    btn.setAttribute("aria-description", tipText);
    btn.addEventListener("mouseenter", () => showTooltip(btn, tipText));
    btn.addEventListener("mouseleave", () => {
      if (activeTipTrigger === btn) hideTooltip();
    });
    btn.addEventListener("focus", () => showTooltip(btn, tipText));
    btn.addEventListener("blur", () => {
      if (activeTipTrigger === btn) hideTooltip();
    });
    btn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      if (!tooltipEl.hidden && activeTipTrigger === btn) hideTooltip();
      else showTooltip(btn, tipText);
    });
  }

  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape" && !tooltipEl.hidden) hideTooltip();
  });
  document.addEventListener("click", (ev) => {
    if (!tooltipEl.hidden && activeTipTrigger && !activeTipTrigger.contains(ev.target)) {
      hideTooltip();
    }
  });
  window.addEventListener("scroll", hideTooltip, true);

  /* ---------------- Safe DOM Markdown Renderer ---------------- */
  function appendInlineMarkdown(parent, line) {
    // Supports **bold** and `inline code` purely with DOM nodes.
    const tokenRe = /(\*\*[^*]+\*\*|`[^`]+`)/g;
    let last = 0;
    let m;
    while ((m = tokenRe.exec(line)) !== null) {
      if (m.index > last) {
        parent.appendChild(document.createTextNode(line.slice(last, m.index)));
      }
      const tok = m[0];
      if (tok.startsWith("**") && tok.endsWith("**")) {
        const strong = document.createElement("strong");
        strong.textContent = tok.slice(2, -2);
        parent.appendChild(strong);
      } else if (tok.startsWith("`") && tok.endsWith("`")) {
        const code = document.createElement("code");
        code.className = "inline-code";
        code.textContent = tok.slice(1, -1);
        parent.appendChild(code);
      }
      last = tokenRe.lastIndex;
    }
    if (last < line.length) {
      parent.appendChild(document.createTextNode(line.slice(last)));
    }
  }

  function appendProseBlock(container, text) {
    const cleaned = text.replace(/^\n+|\n+$/g, "");
    if (!cleaned) return;
    const lines = cleaned.split("\n");
    let ul = null;
    lines.forEach((line, idx) => {
      const bullet = line.match(/^\s*[-*]\s+(.*)$/);
      if (bullet) {
        if (!ul) {
          ul = document.createElement("ul");
          ul.className = "md-list";
          container.appendChild(ul);
        }
        const li = document.createElement("li");
        appendInlineMarkdown(li, bullet[1]);
        ul.appendChild(li);
      } else {
        ul = null;
        if (idx > 0 && lines[idx - 1] !== undefined && !lines[idx - 1].match(/^\s*[-*]\s+/)) {
          container.appendChild(document.createTextNode("\n"));
        }
        appendInlineMarkdown(container, line);
      }
    });
  }

  function renderRichText(el, text) {
    el.replaceChildren();
    const fence = /```([\w-]*)\n?([\s\S]*?)```/g;
    let last = 0;
    let m;
    while ((m = fence.exec(text || "")) !== null) {
      appendProseBlock(el, text.slice(last, m.index));
      const lang = (m[1] || "code").trim();
      const codeBody = m[2].trim();

      const wrap = document.createElement("div");
      wrap.className = "code-block-wrap";

      const head = document.createElement("div");
      head.className = "code-block-head";
      const langSpan = document.createElement("span");
      langSpan.textContent = lang;
      const copyBtn = document.createElement("button");
      copyBtn.type = "button";
      copyBtn.className = "code-block-copy";
      copyBtn.textContent = "Copy";
      copyBtn.addEventListener("click", () => copyText(codeBody, copyBtn, "Copy"));
      head.append(langSpan, copyBtn);

      const pre = document.createElement("pre");
      pre.className = "chat-code";
      pre.textContent = codeBody;

      wrap.append(head, pre);
      el.appendChild(wrap);
      last = fence.lastIndex;
    }
    appendProseBlock(el, (text || "").slice(last));
  }

  /* ---------------- Prompt Pretty-Printer, Raw & Line Diff ---------------- */
  function normalizeCollapsedBlob(seg) {
    // Only runs when a model returned a collapsed single-line blob without \n.
    let s = (seg || "").replace(/\r\n?/g, "\n");
    s = s.replace(/[ \t]*(={3,}[ \t]*[^=\n]{1,100}?[ \t]*={3,})[ \t]*/g, "\n\n$1\n");
    s = s.replace(/([.!?])[ \t]+(#{1,4}[ \t]+[A-Z0-9])/g, "$1\n\n$2");
    // Only split <tag> when it follows sentence-ending punctuation or '>'
    // and is not followed by inline punctuation like ',' or ';'.
    const closingTags = new Set();
    for (const m of s.matchAll(/<\/([a-zA-Z][a-zA-Z0-9_-]{1,32})>/g)) {
      closingTags.add(m[1].toLowerCase());
    }
    s = s.replace(
      /([.!?:>])[ \t]+(<([a-zA-Z][a-zA-Z0-9_-]{1,32})>)(?![ \t]*[,;])/g,
      (full, punct, tag, name) => {
        if (!closingTags.has(name.toLowerCase())) return full;
        return `${punct}\n\n${tag}\n`;
      }
    );
    s = s.replace(/[ \t]*(<\/[a-zA-Z][a-zA-Z0-9_-]{1,32}>)[ \t]*/g, "\n$1\n\n");
    s = s.replace(/([.:;!?])[ \t]+(\d{1,2}\.[ \t]+[A-Z])/g, "$1\n$2");
    s = s.replace(/([.:;!?])[ \t]+(Step[ \t]+\d{1,2}[\s:(])/g, "$1\n$2");
    s = s.replace(
      /([.!?])[ \t]+((?:Example[ \t]+\d+|Input|Output|Final[ \t]+Answer)[ \t]*:)/g,
      "$1\n\n$2"
    );
    return s.replace(/\n{3,}/g, "\n\n").trim();
  }

  function normalizePromptLines(raw) {
    const clean = (raw || "").replace(/\r\n?/g, "\n").trim();
    // Trust real line breaks whenever the prompt is already multi-line.
    const lineCount = clean.split("\n").length;
    if (lineCount >= 4 || clean.length < 200) {
      return clean;
    }
    const fence = /```[\w-]*\n?[\s\S]*?```/g;
    let out = "";
    let last = 0;
    let m;
    while ((m = fence.exec(clean)) !== null) {
      const before = normalizeCollapsedBlob(clean.slice(last, m.index));
      if (before) out += (out ? "\n\n" : "") + before;
      out += (out ? "\n\n" : "") + m[0].trim();
      last = fence.lastIndex;
    }
    const tail = normalizeCollapsedBlob(clean.slice(last));
    if (tail) out += (out ? "\n\n" : "") + tail;
    return out;
  }

  function appendPromptInline(parent, text) {
    // Highlight {{PLACEHOLDER}}, **bold**, `inline code`, and inline <tag> mentions.
    const tokRe = /(\{\{\s*[A-Z0-9_]{1,64}\s*\}\}|\*\*[^*]+\*\*|`[^`]+`|<\/?[a-zA-Z][a-zA-Z0-9_-]{1,32}>)/g;
    let last = 0;
    let m;
    while ((m = tokRe.exec(text)) !== null) {
      if (m.index > last) {
        parent.appendChild(document.createTextNode(text.slice(last, m.index)));
      }
      const tok = m[0];
      if (tok.startsWith("{{")) {
        const span = document.createElement("span");
        span.className = "ph-token";
        span.textContent = tok;
        parent.appendChild(span);
      } else if (tok.startsWith("**") && tok.endsWith("**")) {
        const strong = document.createElement("strong");
        strong.textContent = tok.slice(2, -2);
        parent.appendChild(strong);
      } else if (tok.startsWith("`") && tok.endsWith("`")) {
        const code = document.createElement("code");
        code.className = "inline-code";
        code.textContent = tok.slice(1, -1);
        parent.appendChild(code);
      } else {
        const code = document.createElement("code");
        code.className = "inline-code";
        code.textContent = tok;
        parent.appendChild(code);
      }
      last = tokRe.lastIndex;
    }
    if (last < text.length) {
      parent.appendChild(document.createTextNode(text.slice(last)));
    }
  }

  function renderFormattedLines(container, lines) {
    let i = 0;
    let activeList = null;

    const flushList = () => {
      activeList = null;
    };

    while (i < lines.length) {
      const line = lines[i].trim();
      if (!line) {
        flushList();
        i++;
        continue;
      }

      // Fenced code block
      if (line.startsWith("```")) {
        flushList();
        const lang = line.slice(3).trim() || "code";
        const codeLines = [];
        i++;
        while (i < lines.length && !lines[i].trim().startsWith("```")) {
          codeLines.push(lines[i]);
          i++;
        }
        if (i < lines.length) i++;
        const codeBody = codeLines.join("\n").trim();

        const wrap = document.createElement("div");
        wrap.className = "code-block-wrap";
        const head = document.createElement("div");
        head.className = "code-block-head";
        const langSpan = document.createElement("span");
        langSpan.textContent = lang;
        const copyBtn = document.createElement("button");
        copyBtn.type = "button";
        copyBtn.className = "code-block-copy";
        copyBtn.textContent = "Copy";
        copyBtn.addEventListener("click", () => copyText(codeBody, copyBtn, "Copy"));
        head.append(langSpan, copyBtn);
        const pre = document.createElement("pre");
        pre.className = "chat-code";
        pre.textContent = codeBody;
        wrap.append(head, pre);
        container.appendChild(wrap);
        continue;
      }

      // Section banner: === TITLE === or ## Title
      const bannerMatch = line.match(/^={3,}\s*(.+?)\s*={3,}$/);
      const mdHeadMatch = line.match(/^#{1,4}\s+(.+)$/);
      if (bannerMatch || mdHeadMatch) {
        flushList();
        const h = document.createElement("div");
        h.className = "fp-section-head";
        h.textContent = (bannerMatch ? bannerMatch[1] : mdHeadMatch[1]).trim();
        container.appendChild(h);
        i++;
        continue;
      }

      // Standalone XML block tag <tag> ... </tag> within the same section
      const openTag = line.match(/^<([a-zA-Z][a-zA-Z0-9_-]{1,32})>$/);
      if (openTag) {
        const tagName = openTag[1];
        const openMarker = `<${tagName}>`.toLowerCase();
        const closeMarker = `</${tagName}>`.toLowerCase();
        let closeIdx = -1;
        for (let j = i + 1; j < lines.length; j++) {
          const candidate = lines[j].trim();
          const low = candidate.toLowerCase();
          // Never span across a major === SECTION === boundary or duplicate opener
          if (/^={3,}\s*.+?\s*={3,}$/.test(candidate) || low === openMarker) {
            break;
          }
          if (low === closeMarker) {
            closeIdx = j;
            break;
          }
        }
        if (closeIdx !== -1) {
          flushList();
          const block = document.createElement("div");
          block.className = "fp-tag-block";
          const lbl = document.createElement("div");
          lbl.className = "fp-tag-label";
          lbl.textContent = `<${tagName}>`;
          block.appendChild(lbl);
          renderFormattedLines(block, lines.slice(i + 1, closeIdx));
          container.appendChild(block);
          i = closeIdx + 1;
          continue;
        }
      }

      // Bullet list item
      const bulletMatch = line.match(/^[-*•]\s+(.*)$/);
      if (bulletMatch) {
        if (!activeList) {
          activeList = document.createElement("ul");
          activeList.className = "fp-list";
          container.appendChild(activeList);
        }
        const li = document.createElement("li");
        appendPromptInline(li, bulletMatch[1]);
        activeList.appendChild(li);
        i++;
        continue;
      }

      flushList();

      // Numbered / Step item with bold lead-in label
      const leadMatch = line.match(
        /^((?:\d{1,2}\.\s+[^:]{1,60}|Step\s+\d{1,2}(?:\s*\([^)]+\))?|Example\s+\d+|Input|Output|Final\s+Answer):)\s*(.*)$/
      );
      if (leadMatch) {
        const p = document.createElement("p");
        p.className = "fp-item";
        const strong = document.createElement("strong");
        strong.textContent = leadMatch[1] + " ";
        p.appendChild(strong);
        appendPromptInline(p, leadMatch[2]);
        container.appendChild(p);
        i++;
        continue;
      }

      const p = document.createElement("p");
      p.className = "fp-para";
      appendPromptInline(p, line);
      container.appendChild(p);
      i++;
    }
  }

  function renderFormattedPrompt(container, rawText) {
    container.replaceChildren();
    const normalized = normalizePromptLines(rawText || "");
    renderFormattedLines(container, normalized.split("\n"));
  }

  function computeLineDiff(beforeText, afterText) {
    const a = (beforeText || "").split("\n");
    const b = (afterText || "").split("\n");
    const m = a.length;
    const n = b.length;
    // Guard memory for huge texts
    if (m * n > 250000) {
      return [
        ...a.map((line) => ({ type: "del", line })),
        ...b.map((line) => ({ type: "add", line })),
      ];
    }
    const dp = Array.from({ length: m + 1 }, () => new Uint16Array(n + 1));
    for (let i = m - 1; i >= 0; i--) {
      for (let j = n - 1; j >= 0; j--) {
        dp[i][j] =
          a[i] === b[j]
            ? dp[i + 1][j + 1] + 1
            : Math.max(dp[i + 1][j], dp[i][j + 1]);
      }
    }
    const ops = [];
    let i = 0;
    let j = 0;
    while (i < m && j < n) {
      if (a[i] === b[j]) {
        ops.push({ type: "ctx", line: a[i] });
        i++;
        j++;
      } else if (dp[i + 1][j] >= dp[i][j + 1]) {
        ops.push({ type: "del", line: a[i] });
        i++;
      } else {
        ops.push({ type: "add", line: b[j] });
        j++;
      }
    }
    while (i < m) ops.push({ type: "del", line: a[i++] });
    while (j < n) ops.push({ type: "add", line: b[j++] });
    return ops;
  }

  function renderDiff(container, beforeText, afterText, headerText) {
    container.replaceChildren();
    const header = document.createElement("span");
    header.className = "diff-line ctx";
    header.textContent = headerText;
    container.appendChild(header);

    const ops = computeLineDiff(beforeText, afterText);
    for (const op of ops) {
      const span = document.createElement("span");
      span.className = `diff-line ${op.type}`;
      const prefix = op.type === "add" ? "+ " : op.type === "del" ? "- " : "  ";
      span.textContent = prefix + op.line;
      container.appendChild(span);
    }
  }

  /* ---------------- Theme Toggle ---------------- */
  const themeBtn = $("theme-toggle");
  function syncThemeBtn() {
    themeBtn.textContent =
      document.documentElement.dataset.theme === "light" ? "☾ Dark" : "☀ Light";
  }
  themeBtn.addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "light" ? "dark" : "light";
    document.documentElement.dataset.theme = next;
    localStorage.setItem("theme", next);
    syncThemeBtn();
  });
  syncThemeBtn();

  fetch("/health")
    .then((r) => r.json())
    .then((h) => {
      $("model-badge").textContent = h.model || "";
    })
    .catch(() => {});

  /* ---------------- Stakes Toggles ---------------- */
  function readStakes() {
    return $("stakes-high").getAttribute("aria-pressed") === "true" ? "high" : "standard";
  }

  function setStakes(stakes) {
    const high = stakes === "high";
    $("stakes-standard").setAttribute("aria-pressed", String(!high));
    $("stakes-high").setAttribute("aria-pressed", String(high));
  }

  $("stakes-standard").addEventListener("click", () => {
    setStakes("standard");
    saveSession();
  });
  $("stakes-high").addEventListener("click", () => {
    setStakes("high");
    saveSession();
  });

  /* ---------------- Presets ---------------- */
  function renderPresets() {
    const grid = $("preset-grid");
    grid.replaceChildren();
    for (const preset of PRESETS) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "preset-card";

      const title = document.createElement("strong");
      title.textContent = preset.title;
      const desc = document.createElement("span");
      desc.textContent = preset.desc;

      const tags = document.createElement("div");
      tags.className = "preset-tags";
      for (const t of preset.tags) {
        const tag = document.createElement("span");
        tag.className = "preset-tag";
        tag.textContent = t;
        tags.appendChild(tag);
      }

      btn.append(title, desc, tags);
      btn.addEventListener("click", () => {
        $("use-case").value = preset.useCase;
        $("existing-prompt").value = preset.existingPrompt;
        setStakes(preset.stakes);
        hideClarifyBox();
        saveSession();
        $("use-case").focus();
        announce(`Loaded example: ${preset.title}`);
      });
      grid.appendChild(btn);
    }
  }
  renderPresets();

  /* ---------------- Accessible Tabs ---------------- */
  const tabButtons = Array.from(document.querySelectorAll('[role="tab"]'));
  const tabPanels = Array.from(document.querySelectorAll('[role="tabpanel"]'));

  function selectTab(panelId, { focusTab = false } = {}) {
    for (const btn of tabButtons) {
      const selected = btn.dataset.tab === panelId;
      btn.setAttribute("aria-selected", String(selected));
      btn.tabIndex = selected ? 0 : -1;
      if (selected) {
        btn.scrollIntoView({ block: "nearest", inline: "nearest" });
        if (focusTab) btn.focus();
      }
    }
    for (const panel of tabPanels) {
      const active = panel.id === panelId;
      if (active) {
        panel.removeAttribute("hidden");
      } else {
        panel.hidden = "until-found";
      }
    }
  }

  tabButtons.forEach((btn, idx) => {
    btn.addEventListener("click", () => selectTab(btn.dataset.tab));
    btn.addEventListener("keydown", (ev) => {
      let next = null;
      if (ev.key === "ArrowRight") next = (idx + 1) % tabButtons.length;
      else if (ev.key === "ArrowLeft") next = (idx - 1 + tabButtons.length) % tabButtons.length;
      else if (ev.key === "Home") next = 0;
      else if (ev.key === "End") next = tabButtons.length - 1;
      if (next !== null) {
        ev.preventDefault();
        selectTab(tabButtons[next].dataset.tab, { focusTab: true });
      }
    });
  });

  // Sync tab selection if browser Find-in-Page reveals a hidden="until-found" panel
  tabPanels.forEach((panel) => {
    panel.addEventListener("beforematch", () => selectTab(panel.id));
  });

  /* ---------------- Session Persistence ---------------- */
  function saveSession() {
    try {
      const payload = {
        useCase: $("use-case").value,
        existingPrompt: $("existing-prompt").value,
        stakes: readStakes(),
        askClarify: $("ask-clarify").checked,
        currentResult,
        promptVersions,
        activeVersionIdx,
        chatHistory,
        editedInChat,
      };
      sessionStorage.setItem(STORAGE_KEY, JSON.stringify(payload));
    } catch {
      // Ignore storage quota errors
    }
  }

  function restoreSession() {
    try {
      const raw = sessionStorage.getItem(STORAGE_KEY);
      if (!raw) return;
      const saved = JSON.parse(raw);
      if (typeof saved.useCase === "string") $("use-case").value = saved.useCase;
      if (typeof saved.existingPrompt === "string") $("existing-prompt").value = saved.existingPrompt;
      if (saved.stakes) setStakes(saved.stakes);
      if (typeof saved.askClarify === "boolean") $("ask-clarify").checked = saved.askClarify;

      if (saved.currentResult) {
        editedInChat = Boolean(saved.editedInChat);
        promptVersions = Array.isArray(saved.promptVersions) ? saved.promptVersions : [];
        activeVersionIdx =
          typeof saved.activeVersionIdx === "number"
            ? saved.activeVersionIdx
            : promptVersions.length - 1;
        chatHistory = Array.isArray(saved.chatHistory) ? saved.chatHistory : [];
        renderResult(saved.currentResult, { fromRestore: true });
      }
    } catch {
      // Ignore corrupt sessionStorage
    }
  }

  $("use-case").addEventListener("input", saveSession);
  $("existing-prompt").addEventListener("input", saveSession);
  $("ask-clarify").addEventListener("change", saveSession);

  /* ---------------- Layout Helpers ---------------- */
  function layoutChatColumn() {
    const col = document.querySelector(".left-col");
    if (!col.classList.contains("chat-mode")) return;
    if (window.innerWidth <= 960) {
      col.style.top = "";
      col.style.height = "";
      return;
    }
    const headerH = document.querySelector("header").offsetHeight;
    col.style.top = `${headerH + 16}px`;
    col.style.height = `calc(100vh - ${headerH + 16 + 24}px)`;
  }
  window.addEventListener("resize", layoutChatColumn);

  $("toggle-form").addEventListener("click", () => {
    const hidden = $("form").hidden;
    $("form").hidden = !hidden;
    $("toggle-form").setAttribute("aria-expanded", String(hidden));
    $("rs-chevron").classList.toggle("open", hidden);
  });

  $("start-over").addEventListener("click", () => {
    if ($("go").disabled) return;
    currentResult = null;
    promptVersions = [];
    activeVersionIdx = -1;
    chatHistory = [];
    editedInChat = false;
    hideClarifyBox();
    $("chat-messages").replaceChildren();
    $("chat-panel").classList.remove("on");
    $("chat-input").value = "";
    $("chat-send").disabled = true;
    $("run-summary").classList.remove("on");
    $("form").hidden = false;
    $("toggle-form").setAttribute("aria-expanded", "true");
    $("use-case").value = "";
    $("existing-prompt").value = "";
    setStakes("standard");
    $("error").hidden = true;
    $("test-output-wrap").hidden = true;
    $("test-error").hidden = true;
    const col = document.querySelector(".left-col");
    col.classList.remove("chat-mode");
    col.style.top = "";
    col.style.height = "";
    document.querySelector("main").classList.remove("chat-active");
    $("results").classList.remove("on");
    $("placeholder").hidden = false;
    sessionStorage.removeItem(STORAGE_KEY);
    $("use-case").focus();
  });

  /* ---------------- Pre-flight Clarification ---------------- */
  function hideClarifyBox() {
    pendingClarifyQuestions = [];
    $("clarify-fields").replaceChildren();
    $("clarify-box").hidden = true;
  }

  function showClarifyBox(data) {
    pendingClarifyQuestions = data.questions || [];
    $("clarify-reason").textContent = data.reasoning || "Answering these helps tailor the prompt.";
    const container = $("clarify-fields");
    container.replaceChildren();
    pendingClarifyQuestions.forEach((q, idx) => {
      const wrap = document.createElement("div");
      wrap.className = "clarify-item";
      const lbl = document.createElement("label");
      const inputId = `clarify-q-${idx}`;
      lbl.htmlFor = inputId;
      lbl.textContent = q.question;
      const inp = document.createElement("input");
      inp.type = "text";
      inp.id = inputId;
      inp.placeholder = q.placeholder || "Optional answer...";
      inp.addEventListener("keydown", (ev) => {
        if ((ev.metaKey || ev.ctrlKey) && ev.key === "Enter") {
          ev.preventDefault();
          runOptimizeWithClarifications(readClarificationAnswers());
        }
      });
      wrap.append(lbl, inp);
      container.appendChild(wrap);
    });
    $("clarify-box").hidden = false;
    const firstInput = container.querySelector("input");
    if (firstInput) firstInput.focus();
  }

  function readClarificationAnswers() {
    return pendingClarifyQuestions
      .map((q, idx) => {
        const el = $(`clarify-q-${idx}`);
        return { question: q.question, answer: el ? el.value.trim() : "" };
      })
      .filter((item) => item.answer.length > 0);
  }

  $("clarify-submit").addEventListener("click", () => {
    const answers = readClarificationAnswers();
    hideClarifyBox();
    runOptimizeWithClarifications(answers);
  });

  $("clarify-skip").addEventListener("click", () => {
    hideClarifyBox();
    runOptimizeWithClarifications([]);
  });

  /* ---------------- Optimization Stream ---------------- */
  function resetProgress() {
    prog.done = 0;
    prog.planned = 11;
    $("pbar-fill").style.width = "0%";
    $("pbar").setAttribute("aria-valuenow", "0");
    $("stage-log").replaceChildren();
    $("status-stage").textContent = "Starting";
    $("status-elapsed").textContent = "0s";
    const dots = $("judge-dots");
    dots.hidden = true;
    dots.replaceChildren();
    for (const id of ["01", "02", "03", "04", "05", "06", "07", "08"]) {
      const span = document.createElement("span");
      span.className = "jdot";
      span.id = `jdot-${id}`;
      span.textContent = id;
      dots.appendChild(span);
    }
  }

  function bumpProgress() {
    prog.done += 1;
    const pct = Math.min(100, Math.round((100 * prog.done) / prog.planned));
    $("pbar-fill").style.width = `${pct}%`;
    $("pbar").setAttribute("aria-valuenow", String(pct));
  }

  function logStage(text, cls) {
    const li = document.createElement("li");
    if (cls) li.className = cls;
    li.textContent = text;
    $("stage-log").appendChild(li);
  }

  function handleStreamEvent(evt) {
    if (evt.event === "judge_done") {
      bumpProgress();
      const dot = $(`jdot-${evt.technique_id}`);
      if (dot) {
        dot.classList.add(evt.relevant ? "applied" : "skipped");
        dot.setAttribute(
          "aria-label",
          `Technique ${evt.technique_id} ${evt.name}: ${evt.relevant ? `applied P${evt.priority}` : "skipped"}`
        );
      }
      $("status-stage").textContent = `Technique judges — ${evt.done}/${evt.total} verdicts in`;
      return;
    }
    if (evt.event !== "stage") return;
    const running = evt.status === "running";
    if (evt.stage === "analyzer") {
      if (running) {
        $("status-stage").textContent = "Analyzer — classifying the use case";
      } else {
        bumpProgress();
        logStage(`✓ Analyzer: ${evt.task_type}`);
      }
    } else if (evt.stage === "judges") {
      if (running) {
        $("judge-dots").hidden = false;
        $("status-stage").textContent = `Technique judges — 0/${evt.total} verdicts in`;
      } else {
        logStage(`✓ Judges: ${evt.applied}/8 techniques deemed relevant`);
      }
    } else if (evt.stage === "writer") {
      if (running) {
        $("status-stage").textContent =
          evt.draft > 1
            ? `Writer — revising (draft ${evt.draft})`
            : "Writer — weaving techniques into one prompt";
      } else {
        bumpProgress();
        logStage(`✓ Writer: draft ${evt.draft} complete`);
      }
    } else if (evt.stage === "critic") {
      if (running) {
        $("status-stage").textContent =
          evt.round > 1
            ? `Critic — re-checking revised draft ${evt.round}`
            : "Critic — verifying every technique is realized";
      } else {
        bumpProgress();
        if (evt.approved) {
          logStage(`✓ Critic: draft ${evt.round} approved`, "ok");
        } else {
          prog.planned += 2;
          logStage(`✗ Critic: draft ${evt.round} rejected — revising`, "rej");
        }
      }
    }
  }

  function setRunBusy(busy) {
    $("go").disabled = busy;
    $("cancel-run").hidden = !busy;
  }

  $("cancel-run").addEventListener("click", () => {
    if (activeRunController) {
      activeRunController.abort();
      activeRunController = null;
      announce("Optimization canceled");
    }
  });

  async function extractErrorMessage(res) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      if (body && body.detail !== undefined) detail = body.detail;
    } catch {
      // Keep statusText
    }
    return `HTTP ${res.status}: ${typeof detail === "string" ? detail : JSON.stringify(detail)}`;
  }

  async function runOptimizeWithClarifications(clarifications) {
    const useCase = $("use-case").value.trim();
    if (!useCase) return;
    const existing = $("existing-prompt").value.trim();
    const stakes = readStakes();

    activeRunController = new AbortController();
    setRunBusy(true);
    $("error").hidden = true;
    resetProgress();
    $("status").hidden = false;

    const t0 = Date.now();
    timer = setInterval(() => {
      $("status-elapsed").textContent = `${Math.round((Date.now() - t0) / 1000)}s`;
    }, 250);

    try {
      const res = await fetch("/optimize/stream", {
        method: "POST",
        headers: { "content-type": "application/json" },
        signal: activeRunController.signal,
        body: JSON.stringify({
          use_case: useCase,
          existing_prompt: existing || null,
          stakes,
          clarifications,
        }),
      });
      if (!res.ok) throw new Error(await extractErrorMessage(res));

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buf = "";
      let finalData = null;
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        let nl;
        while ((nl = buf.indexOf("\n")) >= 0) {
          const line = buf.slice(0, nl).trim();
          buf = buf.slice(nl + 1);
          if (!line) continue;
          const evt = JSON.parse(line);
          if (evt.event === "result") finalData = evt.data;
          else if (evt.event === "error") throw new Error(evt.detail);
          else handleStreamEvent(evt);
        }
      }
      if (!finalData) throw new Error("Stream ended without a result");
      $("pbar-fill").style.width = "100%";
      $("pbar").setAttribute("aria-valuenow", "100");
      renderResult(finalData);
      announce("Optimization complete");
    } catch (e) {
      if (e.name !== "AbortError") {
        $("error").textContent = e.message || String(e);
        $("error").hidden = false;
      }
    } finally {
      clearInterval(timer);
      $("status").hidden = true;
      setRunBusy(false);
      activeRunController = null;
    }
  }

  $("form").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const useCase = $("use-case").value.trim();
    if (!useCase) {
      $("error").textContent = "Please describe your use case first.";
      $("error").hidden = false;
      $("use-case").focus();
      return;
    }

    // If clarification box is open, submit with its answers.
    if (!$("clarify-box").hidden) {
      const answers = readClarificationAnswers();
      hideClarifyBox();
      await runOptimizeWithClarifications(answers);
      return;
    }

    if ($("ask-clarify").checked) {
      activeRunController = new AbortController();
      setRunBusy(true);
      $("error").hidden = true;
      resetProgress();
      $("status-stage").textContent = "Checking if clarifying questions would help";
      $("status").hidden = false;
      try {
        const res = await fetch("/clarify", {
          method: "POST",
          headers: { "content-type": "application/json" },
          signal: activeRunController.signal,
          body: JSON.stringify({
            use_case: useCase,
            existing_prompt: $("existing-prompt").value.trim() || null,
            stakes: readStakes(),
          }),
        });
        if (!res.ok) throw new Error(await extractErrorMessage(res));
        const clarifyData = await res.json();
        $("status").hidden = true;
        setRunBusy(false);
        activeRunController = null;
        if (clarifyData.needs_clarification && clarifyData.questions && clarifyData.questions.length > 0) {
          showClarifyBox(clarifyData);
          announce("Clarifying questions available");
          return;
        }
      } catch (e) {
        $("status").hidden = true;
        setRunBusy(false);
        activeRunController = null;
        if (e.name === "AbortError") return;
        // If clarify fails non-fatally, show error so user isn't surprised
        $("error").textContent = e.message || String(e);
        $("error").hidden = false;
        return;
      }
    }

    await runOptimizeWithClarifications([]);
  });

  // Cmd/Ctrl + Enter submits the main form
  for (const id of ["use-case", "existing-prompt"]) {
    $(id).addEventListener("keydown", (ev) => {
      if ((ev.metaKey || ev.ctrlKey) && ev.key === "Enter" && !$("go").disabled) {
        ev.preventDefault();
        $("form").requestSubmit();
      }
    });
  }

  /* ---------------- Rendering Results, Versions & Diff ---------------- */
  function renderBadges() {
    const badgesEl = $("badges");
    badgesEl.replaceChildren();
    if (!currentResult) return;

    const addBadge = (text, cls, tip) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `badge ${cls}`;
      btn.textContent = text;
      wireInfoButton(btn, tip);
      badgesEl.appendChild(btn);
    };

    const critic = currentResult.critic;
    if (critic && critic.approved) {
      addBadge("critic approved", "good", BADGE_TIPS.approved);
    } else {
      addBadge("critic not satisfied", "warn", BADGE_TIPS.notApproved);
    }
    if (currentResult.revised) {
      addBadge("revised after critique", "caution", BADGE_TIPS.revised);
    }
    const appliedCount = (currentResult.techniques || []).filter((t) => t.relevant).length;
    addBadge(`${appliedCount}/8 techniques applied`, "neutral", BADGE_TIPS.applied);
    if (currentResult.stakes === "high") {
      addBadge("high-stakes", "caution", BADGE_TIPS.highStakes);
    }
    if (editedInChat) {
      addBadge("edited in chat", "neutral", BADGE_TIPS.editedInChat);
    }
    if (currentResult.model) {
      addBadge(currentResult.model, "neutral", BADGE_TIPS.model);
    }

    $("tab-btn-techniques").textContent = `Techniques ${appliedCount}/8`;
    $("tab-btn-critic").textContent = `Critic report ${critic && critic.approved ? "✓" : "✗"}`;
  }

  function renderProfile() {
    const p = (currentResult && currentResult.use_case_profile) || {};
    $("profile-summary").textContent = p.summary || "";
    const chipsEl = $("profile-chips");
    chipsEl.replaceChildren();

    const typeBtn = document.createElement("button");
    typeBtn.type = "button";
    typeBtn.className = "chip hot";
    typeBtn.textContent = p.task_type || "?";
    wireInfoButton(typeBtn, BADGE_TIPS.taskType);
    chipsEl.appendChild(typeBtn);

    for (const [key, [label, tip]] of Object.entries(PROFILE_META)) {
      if (p[key]) {
        const chip = document.createElement("button");
        chip.type = "button";
        chip.className = "chip";
        chip.textContent = label;
        wireInfoButton(chip, tip);
        chipsEl.appendChild(chip);
      }
    }
  }

  function criticPreviewText(note) {
    const cleaned = (note || "")
      .replace(/^(?:Realized|Not realized|Missing|Pass|Fail)[.:—–-]\s*/i, "")
      .trim();
    const first = cleaned.split(/(?<=[.!?])\s+/)[0] || cleaned;
    return first.length > 150 ? `${first.slice(0, 147)}…` : first;
  }

  function syncCriticToggleLabel() {
    const cards = Array.from($("critic-checks").querySelectorAll("details.critic-card"));
    if (!cards.length) return;
    const allOpen = cards.every((d) => d.open);
    $("critic-toggle-all").textContent = allOpen ? "Collapse all" : "Expand all";
  }

  $("critic-toggle-all").addEventListener("click", () => {
    const cards = Array.from($("critic-checks").querySelectorAll("details.critic-card"));
    if (!cards.length) return;
    const shouldOpen = !cards.every((d) => d.open);
    for (const d of cards) d.open = shouldOpen;
    syncCriticToggleLabel();
  });

  function renderCritic() {
    const container = $("critic-checks");
    container.replaceChildren();
    const rawChecks = (currentResult && currentResult.critic && currentResult.critic.checks) || [];
    const nameById = new Map(
      ((currentResult && currentResult.techniques) || []).map((t) => [t.technique_id, t.name])
    );

    const summaryBar = $("critic-summary-bar");
    if (!rawChecks.length) {
      summaryBar.hidden = true;
      const p = document.createElement("p");
      p.className = "hint";
      p.textContent = "No checks reported.";
      container.appendChild(p);
    } else {
      const passedCount = rawChecks.filter((c) => c.realized).length;
      const failedCount = rawChecks.length - passedCount;
      summaryBar.className = `critic-summary-bar ${failedCount === 0 ? "ok" : "bad"}`;
      $("critic-summary-text").textContent =
        failedCount === 0
          ? `✓ ${passedCount}/${rawChecks.length} checks passed`
          : `✗ ${passedCount}/${rawChecks.length} passed · ${failedCount} failed`;
      summaryBar.hidden = false;

      // Failed checks first, then sorted by technique_id (#01..#08)
      const sorted = [...rawChecks].sort((a, b) => {
        if (a.realized !== b.realized) return a.realized ? 1 : -1;
        return String(a.technique_id).localeCompare(String(b.technique_id));
      });

      for (const c of sorted) {
        const card = document.createElement("details");
        card.className = `critic-card ${c.realized ? "pass" : "fail"}`;
        card.open = !c.realized;
        card.addEventListener("toggle", syncCriticToggleLabel);

        const summary = document.createElement("summary");

        const head = document.createElement("div");
        head.className = "cc-head";

        const idSpan = document.createElement("span");
        idSpan.className = "cc-id";
        idSpan.textContent = `#${c.technique_id}`;

        const nameSpan = document.createElement("span");
        nameSpan.className = "cc-name";
        nameSpan.textContent = nameById.get(c.technique_id) || `Technique #${c.technique_id}`;

        const pill = document.createElement("span");
        pill.className = `cc-pill ${c.realized ? "pass" : "fail"}`;
        pill.textContent = c.realized ? "PASS" : "FAIL";

        const chev = document.createElement("span");
        chev.className = "cc-chev";
        chev.setAttribute("aria-hidden", "true");
        chev.textContent = "▾";

        head.append(idSpan, nameSpan, pill, chev);

        const preview = document.createElement("div");
        preview.className = "cc-preview";
        preview.textContent = criticPreviewText(c.note);

        summary.append(head, preview);

        const body = document.createElement("div");
        body.className = "cc-body";
        appendPromptInline(body, c.note || "");

        card.append(summary, body);
        container.appendChild(card);
      }
      syncCriticToggleLabel();
    }

    const fb = currentResult && currentResult.critic && currentResult.critic.feedback;
    const fbEl = $("critic-feedback");
    if (fb && !(currentResult.critic && currentResult.critic.approved)) {
      fbEl.textContent = `Critic feedback: ${fb}`;
      fbEl.hidden = false;
    } else {
      fbEl.hidden = true;
    }

    $("design-notes").textContent = (currentResult && currentResult.design_notes) || "—";
  }

  function renderPromptView() {
    if (!currentResult || activeVersionIdx < 0 || !promptVersions[activeVersionIdx]) return;
    const entry = promptVersions[activeVersionIdx];
    const promptText = entry.prompt;
    const { words, tokens } = countStats(promptText);
    $("prompt-stats").textContent = `~${tokens} tokens · ${words} words`;

    // Version selector
    const sel = $("version-select");
    sel.replaceChildren();
    if (promptVersions.length > 1) {
      promptVersions.forEach((v, idx) => {
        const opt = document.createElement("option");
        opt.value = String(idx);
        opt.textContent = `v${idx + 1} · ${v.label}`;
        sel.appendChild(opt);
      });
      sel.value = String(activeVersionIdx);
      sel.hidden = false;
      $("restore-version").hidden = activeVersionIdx === promptVersions.length - 1;
    } else {
      sel.hidden = true;
      $("restore-version").hidden = true;
    }

    // Determine diff baseline (previous version, else existing_prompt)
    let diffBase = null;
    let diffHeader = "";
    if (activeVersionIdx > 0) {
      diffBase = promptVersions[activeVersionIdx - 1].prompt;
      diffHeader = `--- v${activeVersionIdx} (${promptVersions[activeVersionIdx - 1].label}) → +++ v${activeVersionIdx + 1} (${entry.label})`;
    } else if (currentResult.existing_prompt) {
      diffBase = currentResult.existing_prompt;
      diffHeader = "--- Original existing prompt → +++ Optimized prompt (v1)";
    }

    $("view-diff").hidden = diffBase === null;
    if (diffBase === null && viewMode === "diff") {
      viewMode = "raw";
    }
    $("view-formatted").setAttribute("aria-pressed", String(viewMode === "formatted"));
    $("view-raw").setAttribute("aria-pressed", String(viewMode === "raw"));
    $("view-diff").setAttribute("aria-pressed", String(viewMode === "diff"));

    if (viewMode === "diff" && diffBase !== null) {
      $("formatted-prompt").hidden = true;
      $("optimized").hidden = true;
      $("diff-view").hidden = false;
      renderDiff(
        $("diff-view"),
        normalizePromptLines(diffBase),
        normalizePromptLines(promptText),
        diffHeader
      );
    } else if (viewMode === "raw") {
      $("formatted-prompt").hidden = true;
      $("diff-view").hidden = true;
      $("optimized").hidden = false;
      $("optimized").textContent = promptText;
    } else {
      $("diff-view").hidden = true;
      $("optimized").hidden = true;
      $("formatted-prompt").hidden = false;
      renderFormattedPrompt($("formatted-prompt"), promptText);
    }
  }

  $("version-select").addEventListener("change", () => {
    activeVersionIdx = Number($("version-select").value);
    renderPromptView();
    saveSession();
  });

  $("restore-version").addEventListener("click", () => {
    if (activeVersionIdx < 0 || !promptVersions[activeVersionIdx]) return;
    const chosen = promptVersions[activeVersionIdx];
    const restored = {
      label: `Restored v${activeVersionIdx + 1}`,
      prompt: chosen.prompt,
      critic: chosen.critic,
    };
    promptVersions.push(restored);
    activeVersionIdx = promptVersions.length - 1;
    currentResult.optimized_prompt = chosen.prompt;
    if (chosen.critic) currentResult.critic = chosen.critic;
    renderBadges();
    renderCritic();
    renderPromptView();
    renderTestFields();
    saveSession();
    announce(`Restored ${restored.label}`);
  });

  $("view-formatted").addEventListener("click", () => {
    viewMode = "formatted";
    renderPromptView();
  });
  $("view-raw").addEventListener("click", () => {
    viewMode = "raw";
    renderPromptView();
  });
  $("view-diff").addEventListener("click", () => {
    viewMode = "diff";
    renderPromptView();
  });

  function currentExportPromptText() {
    const entry = promptVersions[activeVersionIdx];
    const raw = entry ? entry.prompt : currentResult ? currentResult.optimized_prompt : "";
    return viewMode === "raw" ? raw : normalizePromptLines(raw);
  }

  $("copy").addEventListener("click", () => {
    copyText(currentExportPromptText(), $("copy"), "Copy");
  });

  $("download-prompt").addEventListener("click", () => {
    const text = currentExportPromptText();
    const blob = new Blob([text], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `optimized-prompt-v${Math.max(1, activeVersionIdx + 1)}.txt`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
    announce("Prompt downloaded");
  });

  /* ---------------- Techniques Tab (Read-Only) ---------------- */
  function renderTechniques() {
    const grid = $("tech-grid");
    grid.replaceChildren();
    if (!currentResult) return;

    for (const t of currentResult.techniques || []) {
      const card = document.createElement("div");
      card.className = `tech ${t.relevant ? "applied" : "skipped"}`;

      const row = document.createElement("div");
      row.className = "tag-row";

      const tid = document.createElement("span");
      tid.className = "tid";
      tid.textContent = `#${t.technique_id}`;

      const tname = document.createElement("span");
      tname.className = "tname";
      tname.textContent = t.name;

      row.append(tid, tname);

      if (t.relevant) {
        const prio = document.createElement("span");
        prio.className = "prio";
        prio.textContent = `P${t.priority}`;
        row.appendChild(prio);
      }

      const state = document.createElement("span");
      state.className = "state";
      state.textContent = t.relevant ? "APPLIED" : "SKIPPED";
      row.appendChild(state);

      const reason = document.createElement("div");
      reason.className = "reason";
      reason.textContent = t.reason;

      card.append(row, reason);
      if (t.relevant && t.application) {
        const appDiv = document.createElement("div");
        appDiv.className = "application";
        appDiv.textContent = t.application;
        card.appendChild(appDiv);
      }
      grid.appendChild(card);
    }
  }

  /* ---------------- Test Prompt Runner Tab ---------------- */
  function renderTestFields() {
    const varsEl = $("test-vars");
    const existingValues = {};
    varsEl.querySelectorAll("textarea[data-var]").forEach((ta) => {
      existingValues[ta.dataset.var] = ta.value;
    });
    varsEl.replaceChildren();

    const promptText = currentResult ? currentResult.optimized_prompt : "";
    const names = extractPlaceholders(promptText);
    for (const name of names) {
      const row = document.createElement("div");
      row.className = "test-var-row";
      const lbl = document.createElement("label");
      const id = `test-var-${name}`;
      lbl.htmlFor = id;
      lbl.textContent = `{{${name}}}`;
      const ta = document.createElement("textarea");
      ta.id = id;
      ta.dataset.var = name;
      ta.placeholder = `Paste value for {{${name}}}...`;
      if (existingValues[name]) ta.value = existingValues[name];
      row.append(lbl, ta);
      varsEl.appendChild(row);
    }
  }

  $("cancel-test").addEventListener("click", () => {
    if (activeTestController) {
      activeTestController.abort();
      activeTestController = null;
      announce("Test run canceled");
    }
  });

  $("copy-test-output").addEventListener("click", () => {
    copyText(lastTestOutputText, $("copy-test-output"), "Copy output");
  });

  $("run-test").addEventListener("click", async () => {
    if (!currentResult) return;
    const entry = promptVersions[activeVersionIdx];
    const promptText = entry ? entry.prompt : currentResult.optimized_prompt;

    const variables = {};
    $("test-vars")
      .querySelectorAll("textarea[data-var]")
      .forEach((ta) => {
        if (ta.value.trim()) variables[ta.dataset.var] = ta.value;
      });

    activeTestController = new AbortController();
    $("run-test").disabled = true;
    $("run-test").textContent = "Running on Gemini…";
    $("cancel-test").hidden = false;
    $("test-error").hidden = true;

    try {
      const res = await fetch("/test-prompt", {
        method: "POST",
        headers: { "content-type": "application/json" },
        signal: activeTestController.signal,
        body: JSON.stringify({
          prompt: promptText,
          variables,
          user_input: $("test-extra-input").value,
        }),
      });
      if (!res.ok) throw new Error(await extractErrorMessage(res));
      const data = await res.json();

      lastTestOutputText = data.output || "";
      $("test-output-meta").textContent = `Gemini response (${data.model})`;
      renderRichText($("test-output-body"), data.output || "(empty response)");
      $("test-rendered-prompt").textContent = data.rendered_prompt || "";
      $("test-output-wrap").hidden = false;
      announce("Test prompt response received");
    } catch (e) {
      if (e.name !== "AbortError") {
        $("test-error").textContent = e.message || String(e);
        $("test-error").hidden = false;
      }
    } finally {
      $("run-test").disabled = false;
      $("run-test").textContent = "Run prompt against Gemini";
      $("cancel-test").hidden = true;
      activeTestController = null;
    }
  });

  /* ---------------- Chat Panel ---------------- */
  function renderChatStarters() {
    const box = $("chat-starters");
    box.replaceChildren();
    if (chatHistory.length > 0) {
      box.hidden = true;
      return;
    }
    box.hidden = false;
    for (const q of CHAT_STARTERS) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "starter-chip";
      btn.textContent = q;
      btn.addEventListener("click", () => {
        $("chat-input").value = q;
        $("chat-send").disabled = false;
        sendChat();
      });
      box.appendChild(btn);
    }
  }

  function scrollRowToTop(msgEl) {
    const box = $("chat-messages");
    const row = msgEl.closest(".chat-row") || msgEl;
    box.scrollTop += row.getBoundingClientRect().top - box.getBoundingClientRect().top - 4;
  }

  function addBubble(role, text, { rich = false } = {}) {
    const row = document.createElement("div");
    row.className = `chat-row ${role}`;
    if (role === "assistant") {
      const avatar = document.createElement("div");
      avatar.className = "chat-avatar";
      avatar.setAttribute("aria-hidden", "true");
      avatar.textContent = "✦";
      row.appendChild(avatar);
    }
    const msg = document.createElement("div");
    msg.className = `chat-msg ${role}`;
    if (rich) renderRichText(msg, text);
    else msg.textContent = text;
    row.appendChild(msg);
    $("chat-messages").appendChild(row);
    $("chat-messages").scrollTop = $("chat-messages").scrollHeight;
    return msg;
  }

  function makeTypingIndicator() {
    const wrap = document.createElement("span");
    wrap.className = "typing";
    wrap.setAttribute("aria-label", "Assistant is thinking");
    for (let i = 0; i < 3; i++) wrap.appendChild(document.createElement("span"));
    return wrap;
  }

  async function sendChat(overrideText = null) {
    const text = (overrideText !== null ? overrideText : $("chat-input").value).trim();
    if (!text || !currentResult) return;
    if (overrideText === null) {
      $("chat-input").value = "";
      $("chat-input").style.height = "auto";
    }
    $("chat-starters").hidden = true;

    const userMsgEl = addBubble("user", text);
    const pending = addBubble("assistant", "");
    pending.replaceChildren(makeTypingIndicator());
    $("chat-send").disabled = true;

    const nextMessages = [...chatHistory, { role: "user", content: text }];

    try {
      const res = await fetch("/chat", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({
          result: currentResult,
          messages: nextMessages,
        }),
      });
      if (!res.ok) throw new Error(await extractErrorMessage(res));
      const data = await res.json();

      // Commit both turns only after success (fixes consecutive-user-turn bug)
      chatHistory.push({ role: "user", content: text });
      chatHistory.push({ role: "assistant", content: data.reply });
      renderRichText(pending, data.reply);

      if (data.updated_prompt) {
        editedInChat = true;
        currentResult.optimized_prompt = data.updated_prompt;
        if (data.critic) currentResult.critic = data.critic;
        promptVersions.push({
          label: "Chat edit",
          prompt: data.updated_prompt,
          critic: data.critic || currentResult.critic,
        });
        activeVersionIdx = promptVersions.length - 1;
        renderBadges();
        renderCritic();
        renderPromptView();
        renderTestFields();

        const pill = document.createElement("div");
        const approved = Boolean(data.critic && data.critic.approved);
        pill.className = `chat-update-pill${approved ? "" : " warn"}`;
        pill.textContent = approved
          ? `Updated to v${promptVersions.length} · Critic approved ✓`
          : `Updated to v${promptVersions.length} · Critic flagged issues (see Critic report)`;
        pending.appendChild(pill);
        selectTab("tab-prompt");
        announce(pill.textContent);
      }
      scrollRowToTop(pending);
      saveSession();
    } catch (e) {
      pending.classList.add("chat-error");
      pending.replaceChildren();
      const errSpan = document.createElement("div");
      errSpan.textContent = e.message || String(e);
      const retryBtn = document.createElement("button");
      retryBtn.type = "button";
      retryBtn.className = "chat-retry-btn";
      retryBtn.textContent = "Retry";
      retryBtn.addEventListener("click", () => {
        userMsgEl.closest(".chat-row").remove();
        pending.closest(".chat-row").remove();
        sendChat(text);
      });
      pending.append(errSpan, retryBtn);
      scrollRowToTop(pending);
    } finally {
      $("chat-send").disabled = !$("chat-input").value.trim();
      $("chat-input").focus();
    }
  }

  $("chat-form").addEventListener("submit", (ev) => {
    ev.preventDefault();
    sendChat();
  });
  $("chat-input").addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" && !ev.shiftKey) {
      ev.preventDefault();
      sendChat();
    }
  });
  $("chat-input").addEventListener("input", () => {
    const el = $("chat-input");
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 120)}px`;
    $("chat-send").disabled = !el.value.trim();
  });

  /* ---------------- Main Result Render ---------------- */
  function renderResult(data, { fromRestore = false } = {}) {
    $("placeholder").hidden = true;
    $("results").classList.add("on");
    selectTab("tab-prompt");

    currentResult = data;
    if (!fromRestore) {
      editedInChat = false;
      chatHistory = [];
      promptVersions = [
        { label: "Initial", prompt: data.optimized_prompt, critic: data.critic },
      ];
      activeVersionIdx = 0;
      $("test-output-wrap").hidden = true;
      $("test-error").hidden = true;
    } else if (!promptVersions.length) {
      promptVersions = [
        { label: "Initial", prompt: data.optimized_prompt, critic: data.critic },
      ];
      activeVersionIdx = 0;
    }

    $("chat-messages").replaceChildren();
    for (const turn of chatHistory) {
      addBubble(turn.role, turn.content, { rich: turn.role === "assistant" });
    }
    renderChatStarters();
    $("chat-panel").classList.add("on");

    $("form").hidden = true;
    $("toggle-form").setAttribute("aria-expanded", "false");
    $("rs-chevron").classList.remove("open");
    $("rs-text").textContent = data.use_case;
    $("run-summary").classList.add("on");
    document.querySelector(".left-col").classList.add("chat-mode");
    document.querySelector("main").classList.add("chat-active");
    layoutChatColumn();

    renderBadges();
    renderProfile();
    renderPromptView();
    renderTechniques();
    renderCritic();
    renderTestFields();
    saveSession();
    if (!fromRestore) $("chat-input").focus();
  }

  restoreSession();
})();
