const $ = (id) => document.getElementById(id);

async function init() {
  try {
    const [stats, samples, metrics] = await Promise.all([
      fetch('/api/stats').then(r => r.json()),
      fetch('/api/samples').then(r => r.json()),
      fetch('/api/metrics').then(r => r.json()),
    ]);
    const s = stats.stats;
    $('status').textContent = `就绪 · ${s.entities} 实体 / ${s.edges} 边 / ${s.questions} 问`;
    const box = $('exampleList');
    samples.samples.forEach(item => {
      const b = document.createElement('button');
      b.className = 'chip';
      b.innerHTML = `<span class="tag">${item.lang.toUpperCase()}</span>${item.question}`;
      b.onclick = () => {
        $('question').value = item.question;
        $('lang').value = item.lang;
      };
      box.appendChild(b);
    });
    renderMetrics(metrics.configs || []);
  } catch (e) {
    $('status').textContent = '加载失败：' + e.message;
  }
}

function renderMetrics(configs) {
  if (!configs.length) { $('metricsBox').textContent = '暂无评测结果，请先运行 python src/evaluation.py'; return; }
  const cols = [
    ['name', '配置'], ['hits@1', 'Hits@1'], ['hits@3', 'Hits@3'], ['mrr', 'MRR'],
    ['path_f1', '路径F1'], ['hallucination_rate', '幻觉率'],
    ['abstention_rate', '可回答拒答率'], ['correct_abstention_rate', '不可回答拒答率'],
    ['ece', 'ECE'], ['avg_latency_ms', '延迟(ms)'],
  ];
  let html = '<table><thead><tr>' + cols.map(c => `<th>${c[1]}</th>`).join('') + '</tr></thead><tbody>';
  configs.forEach(m => {
    const hl = m.name === 'Full-Hybrid' ? ' class="hl"' : '';
    html += `<tr${hl}>` + cols.map((c, i) => {
      const v = m[c[0]];
      return `<td>${i === 0 ? v : (typeof v === 'number' ? v.toFixed(3) : v)}</td>`;
    }).join('') + '</tr>';
  });
  $('metricsBox').innerHTML = html + '</tbody></table>';
}

async function ask() {
  const q = $('question').value.trim();
  if (!q) return;
  $('askBtn').disabled = true;
  $('askBtn').textContent = '推理中…';
  try {
    const r = await fetch('/api/ask', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({question: q, lang: $('lang').value}),
    }).then(x => x.json());
    const ab = $('answerBox');
    ab.className = 'answer-box ' + (r.abstain ? 'abstain' : 'ok');
    ab.innerHTML = `<div><div class="answer-label">${r.abstain ? '主动拒答（证据不足，抑制幻觉）' : '推理答案'}</div>
      <div class="answer-main">${r.answer || '无法确定'}</div></div>`;
    $('meta').innerHTML = [
      `<span class="badge">语言 ${r.lang}</span>`,
      `<span class="badge ${r.abstain ? 'warn' : 'ok'}">校准置信度 ${(r.confidence * 100).toFixed(1)}%</span>`,
      `<span class="badge">耗时 ${r.latency_ms} ms</span>`,
      `<span class="badge">${r.reason}</span>`,
    ].join('');
    $('traceBox').innerHTML = '<strong style="font-size:12px;color:#667085">推理轨迹</strong>' +
      r.trace.map(t => `<div>• ${t}</div>`).join('');
    $('pathBox').innerHTML = '<strong style="font-size:12px;color:#667085">证据路径（Top-' + r.paths.length + '）</strong>' +
      r.paths.map((p, idx) => {
        let chain = '';
        p.forEach((s, i) => {
          if (i === 0) chain += `<span class="node">${s.from}</span>`;
          chain += `<span class="arrow"> → </span><span class="edge">${s.rel} (${s.conf.toFixed(2)})</span>` +
                   `<span class="arrow"> → </span><span class="node">${s.to}</span>`;
        });
        return `<div class="path-card"><div class="title">候选路径 ${idx + 1}</div><div class="chain">${chain}</div></div>`;
      }).join('');
  } catch (e) {
    $('answerBox').className = 'answer-box abstain';
    $('answerBox').textContent = '请求失败：' + e.message;
  } finally {
    $('askBtn').disabled = false;
    $('askBtn').textContent = '开始推理';
  }
}

$('askBtn').onclick = ask;
$('question').addEventListener('keydown', e => { if (e.ctrlKey && e.key === 'Enter') ask(); });
init();
