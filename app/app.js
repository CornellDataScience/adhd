const form = document.querySelector('#chat-form');
const sendIcon = '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="M12 20V4M5 11l7-7 7 7" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/></svg>';
form.querySelector('button').innerHTML = sendIcon;
form.querySelector('button').setAttribute('aria-label', 'Send message');
const prompt = document.querySelector('#prompt');
const conversation = document.querySelector('#conversation');
// Inference runs on the Runpod CPT pod. Override with ?api=... or localStorage adhd_api_base.
const API_BASE = (
  window.ADHD_API_BASE
  || new URLSearchParams(location.search).get('api')
  || localStorage.getItem('adhd_api_base')
  || 'https://qrbaptktwlk51m-8000.proxy.runpod.net'
).replace(/\/$/, '');
const demoStyles = document.createElement('link');
demoStyles.rel = 'stylesheet';
demoStyles.href = './demo.css?v=20261206-gate';
document.head.append(demoStyles);
// Embed the live project archive so the demo keeps the actual CDS project page.
const projectsFrame = document.createElement('iframe');
projectsFrame.src = 'https://cornelldata.science/projects';
projectsFrame.title = 'Cornell Data Science projects';
projectsFrame.className = 'cds-project-page';
document.body.prepend(projectsFrame);
const launcher = document.createElement('button');
launcher.className = 'chat-launcher';
launcher.textContent = 'Ask CDS';
launcher.setAttribute('aria-expanded', 'false');
document.body.append(launcher);
const assistant = document.querySelector('#assistant');
document.body.append(assistant);
assistant.classList.add('demo-chat');
const closeChat = document.createElement('button');
closeChat.className = 'close-chat';
closeChat.textContent = '×';
closeChat.setAttribute('aria-label', 'Close chatbot');
assistant.prepend(closeChat);
function toggleChat(open) {
  assistant.classList.toggle('chat-open', open);
  launcher.setAttribute('aria-expanded', String(open));
  if (open) prompt.focus();
}
launcher.addEventListener('click', () => toggleChat(!assistant.classList.contains('chat-open')));
closeChat.addEventListener('click', () => toggleChat(false));
assistant.querySelector('.panel-note').textContent = 'Same RAG retrieve → prompt for both models; only the generator changes.';
assistant.querySelector('.mono').textContent = 'RAG / CPT vs CodeGen';
assistant.querySelector('.assistant-heading').hidden = true;
assistant.querySelector('.panel-top').hidden = true;
assistant.querySelector('.chips').hidden = true;
assistant.querySelector('.panel-note').hidden = false;
conversation.replaceChildren();
const chatTitle = document.createElement('div');
chatTitle.className = 'simple-chat-title';
chatTitle.textContent = 'Ask CDS';
assistant.insertBefore(chatTitle, closeChat);
const modelBar = document.createElement('div');
modelBar.className = 'model-picker';
modelBar.innerHTML = `
  <label><input type="radio" name="generator" value="mamba" checked> Mamba CPT</label>
  <label><input type="radio" name="generator" value="codegen"> CodeGen-350M</label>
`;
assistant.insertBefore(modelBar, assistant.querySelector('.assistant-panel') || conversation.parentElement);
function selectedGenerator() {
  const picked = assistant.querySelector('input[name="generator"]:checked');
  return (picked && picked.value) || 'mamba';
}
const gateBar = document.createElement('div');
gateBar.className = 'gate-picker';
const gateOn = localStorage.getItem('adhd_collapse_gate') !== '0';
gateBar.innerHTML = `
  <label class="gate-toggle">
    <input type="checkbox" id="collapse-gate" ${gateOn ? 'checked' : ''}>
    <span class="gate-switch" aria-hidden="true"></span>
    <span class="gate-label">Hide collapsed answers</span>
  </label>
`;
assistant.insertBefore(gateBar, assistant.querySelector('.assistant-panel') || conversation.parentElement);
const collapseGateInput = gateBar.querySelector('#collapse-gate');
collapseGateInput.addEventListener('change', () => {
  localStorage.setItem('adhd_collapse_gate', collapseGateInput.checked ? '1' : '0');
});
function collapseGateEnabled() {
  return collapseGateInput.checked;
}
document.querySelector('#menu-toggle').addEventListener('click', () => document.querySelector('#menu').classList.toggle('open'));
document.querySelector('#search-toggle').addEventListener('click', () => document.querySelector('#prompt').focus());

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (ch) => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  }[ch]));
}

function sourceList(sources) {
  if (!sources || !sources.length) return '';
  const items = sources.map((source) => {
    const repo = String(source.repo || '').split('/').pop();
    const label = `[${source.rank}] ${repo}/${source.path}:${source.start_line}-${source.end_line}`;
    const href = escapeHtml(source.source_url || '#');
    const excerpt = source.excerpt ? `<span class="excerpt">${escapeHtml(source.excerpt)}</span>` : '';
    return `<a class="citation" href="${href}" target="_blank" rel="noreferrer">${escapeHtml(label)}</a>${excerpt}`;
  }).join('');
  return `<div class="citations">${items}</div>`;
}

function statusNote(data) {
  if (!data || data.generation_status === 'generated') return '';
  const label = data.generation_status === 'model_not_ready'
    ? 'Retrieval only — generator still loading on the pod'
    : data.generation_status === 'no_results'
      ? 'No matching chunks in the demo repos'
      : data.generation_status === 'generation_error'
        ? 'Generation failed; showing retrieved sources'
        : data.generation_status === 'collapsed'
          ? (data.raw_answer && data.answer === data.raw_answer
            ? 'Collapse gate off — showing raw model text'
            : 'Model answer looked unreliable; showing retrieved sources')
        : '';
  if (!label) return '';
  return `<div class="status-note">${escapeHtml(label)}</div>`;
}

function modelTag(data) {
  if (!data || !data.model) return '';
  return `<div class="model-tag">${escapeHtml(data.model)}</div>`;
}

function addMessage(text, role, sources, data) {
  const item = document.createElement('div');
  item.className = `message ${role === 'user' ? 'user-message' : 'assistant-message'}`;
  item.innerHTML = role === 'user'
    ? `<div><div class="message-meta">YOU <span>NOW</span></div><p>${escapeHtml(text)}</p></div>`
    : `<div class="avatar">C</div><div><div class="message-meta">CDS ASSISTANT <span>NOW</span></div><p>${escapeHtml(text)}</p>${modelTag(data)}${statusNote(data)}${sourceList(sources)}</div>`;
  conversation.appendChild(item);
  conversation.scrollTop = conversation.scrollHeight;
}

async function ask(question) {
  const send = form.querySelector('button');
  if (send.disabled) return;
  send.disabled = true;
  send.innerHTML = '<svg class="loading-square" width="9" height="9" viewBox="0 0 12 12" aria-hidden="true"><rect width="12" height="12" rx="1" fill="currentColor"/></svg>';
  send.setAttribute('aria-label', 'Generating response');
  addMessage(question, 'user');
  const thinking = document.createElement('div');
  thinking.className = 'thinking';
  thinking.setAttribute('role', 'status');
  thinking.setAttribute('aria-label', 'Searching repositories');
  thinking.innerHTML = '<span></span><span></span><span></span>';
  conversation.append(thinking);
  conversation.scrollTop = conversation.scrollHeight;
  prompt.value = '';
  try {
    const response = await fetch(`${API_BASE}/ask`, {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        question,
        k: 3,
        max_new_tokens: 64,
        generator: selectedGenerator(),
        collapse_gate: collapseGateEnabled(),
      })
    });
    if (!response.ok) {
      const error = await response.json().catch(() => ({}));
      const detail = error.detail;
      const message = typeof detail === 'string'
        ? detail
        : Array.isArray(detail)
          ? detail.map((item) => item.msg || JSON.stringify(item)).join('; ')
          : (detail ? JSON.stringify(detail) : `Ask request failed (${response.status})`);
      throw new Error(message);
    }
    const data = await response.json();
    thinking.remove();
    addMessage(data.answer || 'The server returned an empty answer.', 'assistant', data.sources, data);
  } catch (error) {
    thinking.remove();
    addMessage(error instanceof TypeError ? `Cannot reach the inference API at ${API_BASE}.` : error.message, 'assistant');
  } finally {
    thinking.remove();
    send.disabled = false;
    send.innerHTML = sendIcon;
    send.setAttribute('aria-label', 'Send message');
  }
}

form.addEventListener('submit', (event) => { event.preventDefault(); const value = prompt.value.trim(); if (value) ask(value); });
document.querySelectorAll('[data-question]').forEach((button) => button.addEventListener('click', () => ask(button.dataset.question)));
prompt.addEventListener('keydown', (event) => { if (event.key === 'Enter' && !event.shiftKey) { event.preventDefault(); form.requestSubmit(); } });
