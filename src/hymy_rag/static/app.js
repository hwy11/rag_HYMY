const byId = id => document.getElementById(id);
const icon = name => `<svg aria-hidden="true"><use href="/static/icons.svg#${name}"></use></svg>`;
const escape = value => String(value ?? '').replace(/[&<>"']/g, char => ({
  '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
})[char]);
const fmt = value => value.toLocaleString('zh-CN', {maximumFractionDigits: 2});
const selected = new Set();
const menu = matchMedia('(max-width: 800px)');
const pages = ['search', 'history', 'report'];
const prompts = [
  ['职业', '刚毕业选工作，应该更看重平台还是薪资？'],
  ['学习', '学一门新技能，怎样坚持下去？'],
  ['投资', '买房之前，怎么判断自己能承受多大的风险？'],
  ['决策', '面对不确定性，如何判断要不要换个方向？'],
  ['内容创作', '做自媒体，如何找到自己的选题方向？'],
  ['教育', '普通家庭的孩子怎么选专业？'],
  ['健康', '长期熬夜后怎么恢复正常作息？'],
  ['认知', '怎么区分真正的成长和无效努力？']
];
let meta;
let report;
let requestId = 0;
let promptOffset = 0;
let toastTimer;
let mode;
let generating = false;

function selectMode(next) {
  mode = next;
  for (const button of byId('modes').querySelectorAll('button')) {
    button.setAttribute('aria-pressed', String(button.dataset.mode === mode));
  }
  byId('engine').textContent = !meta.count ? '索引未就绪' : mode === 'max' ? 'Qwen3 本地精排' :
    meta.semantic ? '本地混合检索' : {local: '本地全文检索', sparse: '传统稀疏检索', vector: '向量混合检索'}[meta.backend];
  byId('context').placeholder = mode === 'max' ? '补充参与精排的目标、限制或当前情况…' : '补充你的目标、限制或当前情况…';
}

function notify(message) {
  byId('toast').textContent = message;
  byId('toast').hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => byId('toast').hidden = true, 4200);
}

async function api(path, body) {
  const response = await fetch(path, body ? {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)
  } : {});
  const data = await response.json();
  if (!response.ok) throw Error(typeof data.detail === 'string' ? data.detail : '请检查问题、条数及筛选条件。');
  return data;
}

function dialog(title, content = '', action = '') {
  byId('title').textContent = title;
  byId('preview').textContent = content;
  byId('preview').hidden = !content;
  byId('settings').hidden = byId('save').hidden = action !== 'settings';
  byId('copy').hidden = action !== 'package';
  byId('dialog').showModal();
  byId('preview').scrollTop = 0;
}

async function copy(text) {
  try {
    await navigator.clipboard.writeText(text);
    notify('已复制');
  } catch {
    notify('浏览器未授权剪贴板，请手动复制');
  }
}

function route() {
  const name = pages.includes(location.hash.slice(1)) ? location.hash.slice(1) : 'search';
  document.body.classList.remove('open');
  for (const page of pages) {
    byId(page).hidden = page !== name;
    const link = document.querySelector(`nav a[href="#${page}"]`);
    link.classList.toggle('active', page === name);
    if (page === name) byId('pageTitle').textContent = link.textContent;
  }
  if (name === 'report' && !report) loadReport().catch(error => notify(error.message));
  window.scrollTo(0, 0);
}

function drawDomains() {
  const counts = meta.domain_counts;
  byId('domains').innerHTML = meta.domains.map(name => `
    <button aria-pressed="${selected.has(name)}" data-domain="${escape(name)}">
      ${escape(name)}<i style="--size:${100 * counts[name] / Math.max(...Object.values(counts))}%"></i>
      <small>${fmt(counts[name])}</small></button>`).join('');
  byId('activeDomains').innerHTML = [...selected].map(name =>
    `<button data-domain="${escape(name)}">${escape(name)}${icon('x')}</button>`).join('');
}

function drawHistory() {
  byId('historyCount').textContent = `${meta.history.length} 条记录`;
  byId('records').innerHTML = meta.history.map((row, index) => `
    <button class="line" data-record="${index}">${icon('clock')}<span>${escape(row.question)}
      <small>${escape(row.timestamp)} · ${row.backend === 'max' ? '精度 Max · ' : ''}${row.retrieved_count == null ? '请求' : '召回'} ${escape(row.retrieved_count ?? row.top_k)} 条 · ${fmt(row.token_estimate || 0)} tokens</small></span>
      ${icon('arrow-right')}</button>`).join('') || '<p class="muted">暂无生成记录</p>';
}

function drawPrompts() {
  byId('prompts').innerHTML = prompts.slice(promptOffset, promptOffset + 4).map(([domain, question]) => `
    <button class="line" data-query="${escape(question)}"><small>${domain}</small>${escape(question)}${icon('arrow-up-right')}</button>`).join('');
}

function drawChecks(id, label, values) {
  byId(id).innerHTML = `<span>${label}</span>` + values.map(value =>
    `<label><input type="checkbox" value="${escape(value)}">${escape(value === 'unknown' ? '未标注' : value)}</label>`).join('');
}

function checked(id) {
  return Array.from(byId(id).querySelectorAll(':checked'), input => input.value);
}

function invalidate() {
  requestId++;
  byId('submitLabel').textContent = '检索语录';
  byId('results').hidden = true;
  byId('suggestions').hidden = false;
  byId('submit').disabled = false;
  byId('generate').disabled = generating;
}

function restore(row = {}) {
  invalidate();
  if (meta.max_ready && ['max', 'local'].includes(row.backend)) selectMode(row.backend);
  byId('composer').reset();
  byId('question').value = row.question || '';
  byId('context').value = row.context || '';
  byId('context').hidden = !row.context;
  byId('limit').value = row.top_k || 8;
  byId('since').value = row.date_from || '';
  if (row.persona) byId('persona').value = row.persona;
  if (row.max_tokens != null) byId('budget').value = row.max_tokens;
  for (const [group, values] of [['kinds', row.quote_types], ['times', row.time_sensitivities]]) {
    for (const input of byId(group).querySelectorAll('input')) input.checked = values?.includes(input.value) || false;
  }
  byId('filters').hidden = !(checked('kinds').length || checked('times').length || row.date_from || row.top_k && row.top_k !== 8);
  selected.clear();
  for (const domain of row.domains || []) selected.add(domain);
  drawDomains();
  location.hash = 'search';
  byId('question').focus();
}

function showQuotes({retrieved, elapsed_ms, backend, device}) {
  byId('suggestions').hidden = true;
  byId('results').hidden = false;
  byId('generate').hidden = !retrieved.length;
  const duration = elapsed_ms >= 1000 ? `${fmt(elapsed_ms / 1000)} 秒` : `${fmt(elapsed_ms)} ms`;
  byId('stats').textContent = backend === 'max' && retrieved.length ?
    `${device} · ${retrieved[0].candidate_count} 条精排 · 返回 ${retrieved.length} 条 · ${duration}` : `${retrieved.length} 条 · ${duration}`;
  byId('quotes').innerHTML = retrieved.map((row, index) => {
    const question = row.source_question || row.trigger;
    const ref = row.id || row.quote_id || row.source_id;
    const fields = {source_question: '原问题', trigger: '原问题', trigger_content: '完整问答', content: '正文', concepts: '标签或摘要', semantic: '语义'};
    return `<article><div class="source"><b>${String(index + 1).padStart(2, '0')}</b>
      ${escape((row.domains || []).join(' · '))} <small>${escape(row.date)}</small>
      <button class="icon" title="复制原话" aria-label="复制原话" data-copy="${index}">${icon('copy')}</button></div>
      <p>${escape(row.content)}</p><details><summary>查看出处 · ${escape(ref)}</summary>
      ${question ? `<p>${escape(question)}</p>` : ''}
      <small>${escape(row.type)} · ${fields[row.field] || '综合'}匹配 · 召回分 ${escape(row.score)}
      ${row.recall_rank ? ` · 召回第 ${row.recall_rank} 名 · 精排分 ${escape(row.rerank_score)} · 综合分 ${escape(row.final_score)}` : ''}
      ${row.dense_score != null ? ` · 语义 ${escape(row.dense_score)}` : ''}
      ${row.sparse_score != null ? ` · 关键词 ${escape(row.sparse_score)}` : ''}</small></details></article>`;
  }).join('') || '<p class="muted">没有匹配的语录，试试减少筛选条件。</p>';
  byId('quotes').onclick = event => {
    const button = event.target.closest('[data-copy]');
    if (button) copy(retrieved[button.dataset.copy].content);
  };
}

async function search(generate = false) {
  if (byId('submit').disabled || (generate && generating)) return;
  if (!byId('question').value.trim()) return notify('请输入问题');
  if (!byId('composer').reportValidity()) return;
  const current = ++requestId;
  if (generate) generating = true;
  byId('submit').disabled = byId('generate').disabled = true;
  byId('submitLabel').textContent = mode === 'max' ? '精排中…' : '检索中…';
  const body = {
    backend: mode,
    question: byId('question').value.trim(), context: byId('context').hidden ? '' : byId('context').value,
    domains: [...selected], quote_types: checked('kinds'), time_sensitivities: checked('times'),
    date_from: byId('since').value || null, top_k: Number(byId('limit').value),
    persona: byId('persona').value, max_tokens: Number(byId('budget').value)
  };
  try {
    const data = await api(generate ? '/api/generate' : '/api/search', body);
    if (current !== requestId) return;
    if (generate) {
      meta.history = data.history;
      drawHistory();
    }
    showQuotes(data);
    if (generate) dialog(`提问包 · 约 ${fmt(data.token_estimate)} tokens`, data.markdown, 'package');
  } catch (error) {
    if (current === requestId) notify(error.message);
  } finally {
    if (generate) generating = false;
    if (current === requestId) {
      byId('submit').disabled = false;
      byId('submitLabel').textContent = '检索语录';
    }
    byId('generate').disabled = generating || byId('submit').disabled;
  }
}

function init() {
  byId('domainCount').textContent = meta.domains.length;
  byId('total').textContent = `${fmt(meta.count)} 条语录`;
  byId('modes').hidden = !meta.max_ready || !['local', 'max'].includes(meta.backend);
  selectMode(['local', 'max'].includes(meta.backend) ? meta.backend : undefined);
  byId('modes').onclick = event => {
    const next = event.target.closest('[data-mode]')?.dataset.mode;
    if (!next || next === mode) return;
    const repeat = !byId('results').hidden;
    selectMode(next);
    invalidate();
    if (repeat) search();
  };
  byId('engine').classList.toggle('online', meta.count > 0);
  byId('personas').innerHTML = meta.personas.map(name => `<option value="${escape(name)}"></option>`).join('');
  drawChecks('kinds', '类型', meta.quote_types);
  drawChecks('times', '时效', meta.time_sensitivities);
  drawDomains();
  drawPrompts();
  drawHistory();
  byId('status').onclick = () => dialog('知识库状态', meta.status);
  byId('composer').onsubmit = event => { event.preventDefault(); search(); };
  byId('composer').oninput = event => { if (mode === 'max' || event.target.id !== 'context') invalidate(); };
  byId('question').onkeydown = event => {
    if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      byId('composer').requestSubmit();
    }
  };
  byId('clear').onclick = () => restore();
  byId('refresh').onclick = () => { promptOffset = (promptOffset + 4) % prompts.length; drawPrompts(); };
  byId('generate').onclick = () => search(true);
  document.addEventListener('click', event => {
    const button = event.target.closest('button');
    if (!button) return;
    const {domain, query, record} = button.dataset;
    if (domain) {
      selected.has(domain) ? selected.delete(domain) : selected.add(domain);
      drawDomains();
      invalidate();
      location.hash = 'search';
      document.body.classList.remove('open');
      if (byId('question').value.trim()) search();
    } else if (query) {
      const replay = button.dataset.replay;
      if (replay === 'max' && !meta.max_ready) return notify('请在精度 Max 工作台复查此题');
      if (byId('search').hidden) restore();
      if (replay) selectMode(replay);
      byId('question').value = query;
      invalidate();
      search();
    } else if (record != null) {
      restore(meta.history[Number(record)]);
      search();
    }
  });
}

for (const element of document.querySelectorAll('[data-icon]')) element.outerHTML = icon(element.dataset.icon);
byId('toggle').onclick = () => document.body.classList.toggle(menu.matches ? 'open' : 'collapsed');
byId('shade').onclick = () => document.body.classList.remove('open');
byId('sidebar').onclick = event => { if (event.target.closest('a')) document.body.classList.remove('open'); };
byId('options').onclick = () => {
  const persona = byId('persona').value, budget = byId('budget').value;
  byId('dialog').returnValue = '';
  byId('dialog').addEventListener('close', () => {
    if (byId('dialog').returnValue !== 'save') {
      byId('persona').value = persona;
      byId('budget').value = budget;
    }
  }, {once: true});
  dialog('提问包设置', '', 'settings');
};
byId('close').onclick = () => byId('dialog').close();
byId('save').onclick = () => { if (byId('budget').reportValidity() && byId('persona').reportValidity()) byId('dialog').close('save'); };
byId('copy').onclick = () => copy(byId('preview').textContent);
byId('addContext').onclick = () => {
  byId('context').hidden = !byId('context').hidden;
  if (mode === 'max' && byId('context').value) invalidate();
  if (!byId('context').hidden) byId('context').focus();
};
byId('filter').onclick = () => byId('filters').hidden = !byId('filters').hidden;
window.addEventListener('hashchange', route);
route();
api('/api/meta').then(data => { meta = data; init(); }).catch(error => {
  byId('engine').textContent = '连接失败';
  notify(error.message);
});

async function loadReport() {
  report = await api('/static/comparison.json');
  byId('comparisonMode').hidden = !report.max;
  byId('comparisonMode').onclick = event => {
    if (event.target.dataset.comparison) drawReport(event.target.dataset.comparison);
  };
  drawReport(report.max ? 'max' : 'local');
}

function drawReport(version) {
  const {queries} = report;
  const max = version === 'max';
  const previous = max ? report.local : report.sparse;
  const current = report[version];
  const from = max ? '快速' : '旧版', to = max ? 'Max' : '快速';
  byId('beforeLabel').textContent = `${from}排名`;
  byId('afterLabel').textContent = `${to}排名`;
  for (const button of byId('comparisonMode').children) {
    button.setAttribute('aria-pressed', String(button.dataset.comparison === version));
  }
  byId('scope').textContent = `${report.date}　·　${fmt(report.quote_count)} 条语录　·　${queries.length} 道 AI 标注的出处查找题　·　不限领域`;
  const metric = (title, key) => {
    const ratio = key !== 'mrr@8';
    const display = value => ratio ? (value * 100).toFixed(1) : value.toFixed(3);
    const change = current.metrics[key] - previous.metrics[key];
    const arrow = change ? icon(change > 0 ? 'arrow-up-right' : 'arrow-down-right') : '';
    const delta = change ? `${arrow}${display(Math.abs(change))}${ratio ? ' 个百分点' : ''}` : '持平';
    return `<div><span>${title}</span><strong>${display(current.metrics[key])}<small>${ratio ? '%' : ''}</small></strong>
      <div>${from} ${display(previous.metrics[key])}${ratio ? '%' : ''} <b class="${change < 0 ? 'decline' : ''}">${delta}</b></div></div>`;
  };
  byId('metrics').innerHTML = metric('首条命中率', 'hit@1') + metric('前 8 条命中率', 'hit@8') + metric('平均倒数排名 MRR@8', 'mrr@8');
  const strip = (name, model, ranks) => `<div class="strip"><span>${name}<small>${model}</small></span>
    <div class="cells">${ranks.map((rank, index) => `<button data-case="${index}" class="${rank === 1 ? 'hit' : rank ? 'near' : 'miss'}"
    aria-label="第 ${index + 1} 题：${rank ? '第 ' + rank + ' 名' : '未命中'}"></button>`).join('')}</div>
    <b>${ranks.filter(Boolean).length}<small> / ${queries.length}</small></b></div>`;
  byId('chart').innerHTML = strip(to, max ? '精排' : '混合检索', current.ranks) + strip(from, max ? '混合检索' : '稀疏检索', previous.ranks);
  function highlight(event) {
    if (event.target.dataset.case == null) return;
    const index = Number(event.target.dataset.case);
    for (const cell of document.querySelectorAll('[data-case]')) cell.classList.toggle('selected', Number(cell.dataset.case) === index);
    byId('detail').textContent = `第 ${index + 1} 题　${queries[index]}　${from} ${previous.ranks[index] || '未命中'} → ${to} ${current.ranks[index] || '未命中'}`;
  }
  byId('chart').onpointerover = highlight;
  byId('chart').onfocusin = highlight;
  byId('chart').onclick = highlight;
  const elapsed = value => value >= 1000 ? `${fmt(value / 1000)} 秒` : `${fmt(value)} ms`;
  byId('detail').textContent = `中位耗时　${from} ${elapsed(previous.latency.p50)} → ${to} ${elapsed(current.latency.p50)}　 ·　P95 ${elapsed(previous.latency.p95)} → ${elapsed(current.latency.p95)}`;
  const summary = byId('detail').textContent;
  byId('chart').onpointerleave = () => {
    byId('detail').textContent = summary;
    for (const cell of document.querySelectorAll('.cells .selected')) cell.classList.remove('selected');
  };
  function drawCases() {
    const filter = byId('outcome').value;
    byId('comparisons').innerHTML = queries.map((query, index) => {
      const before = previous.ranks[index], after = current.ranks[index];
      const difference = (before || 9) - (after || 9);
      if ((filter === 'up' && difference <= 0) || (filter === 'down' && difference >= 0) || (filter === 'miss' && after)) return '';
      const change = !difference ? '持平' : !before ? '新命中' : !after ? '未命中' : Math.abs(difference);
      return `<tr><td><button data-replay="${version}" data-query="${escape(query)}">${escape(query)}</button></td>
        <td>${before || '未命中'}</td><td>${after || '未命中'}</td>
        <td class="${difference > 0 ? 'up' : difference < 0 ? 'down' : ''}">${difference ? icon(difference > 0 ? 'arrow-up-right' : 'arrow-down-right') : ''}${change}</td></tr>`;
    }).join('') || '<tr><td colspan="4">没有符合条件的问题</td></tr>';
  }
  byId('outcome').onchange = drawCases;
  drawCases();
}
