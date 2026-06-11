/* ===========================================================
   script.js — 乳腺癌分类检测系统前端逻辑 v2.0
   =========================================================== */

const API_BASE = '';

// ===== 全局状态 =====
let selectedModel = '';
let currentFeatures = null;
let currentFileName = '';
let batchSamples = null;
let probChart = null;
let radarChart = null;
let heatmapChart = null;
let compareChart = null;
let rocChart = null;
let resultInputChart = null;   // 结果卡片中的输入热力图
let resultOutputChart = null;  // 结果卡片中的输出概率图
let predictionHistory = JSON.parse(localStorage.getItem('predHistory') || '[]');
let allModelsData = [];

// ===== 初始化 =====
document.addEventListener('DOMContentLoaded', () => {
  loadModels();
  setupTabs();
  setupUpload();
  setupBatchUpload();
  setupPredictButtons();
  setupManualInput();
  setupResultTabs();
  setupHistory();
});

// ============================================================
// 1. 加载模型列表
// ============================================================
async function loadModels(silent = false) {
  const select = document.getElementById('model-select');
  select.disabled = true;
  try {
    const res = await fetch(`${API_BASE}/api/models`);
    const data = await res.json();

    if (!data.success) throw new Error(data.error);

    allModelsData = data.data.models;
    select.innerHTML = '<option value="">-- 选择分类模型 --</option>';

    data.data.models.forEach(m => {
      const opt = document.createElement('option');
      opt.value = m.name;
      const acc = m['测试准确率'];
      const accStr = acc != null ? acc.toFixed(3) : 'N/A';
      opt.textContent = `${m.name} (Acc: ${accStr})`;
      opt.dataset.metrics = JSON.stringify(m);
      select.appendChild(opt);
    });

    if (data.data.models.length > 0) {
      select.value = data.data.models[0].name;
      selectedModel = data.data.models[0].name;
      updateModelInfo(data.data.models[0]);
      document.getElementById('btn-predict').disabled = false;
      document.getElementById('btn-batch-predict').disabled = false;
    }

    document.getElementById('model-info').classList.remove('loading');
    if (!silent) showToast(`已加载 ${data.data.total} 个模型`, 'success');
  } catch (err) {
    showToast('模型加载失败: ' + err.message, 'error');
  } finally {
    select.disabled = false;
  }

  select.onchange = () => {
    selectedModel = select.value;
    const opt = select.selectedOptions[0];
    if (opt && opt.dataset.metrics) {
      updateModelInfo(JSON.parse(opt.dataset.metrics));
    } else {
      document.getElementById('model-info').innerHTML = '';
    }
    updatePredictButtons();
  };
}

document.getElementById('btn-refresh-models').addEventListener('click', () => {
  loadModels(true);
  showToast('正在刷新...', 'info');
});

// ============================================================
// 2. 模型信息展示
// ============================================================
function updateModelInfo(metrics) {
  const div = document.getElementById('model-info');
  div.classList.remove('loading');
  const keys = ['测试准确率', '测试精确率', '测试召回率', '测试F1值', '测试AUC'];
  div.innerHTML = keys
    .filter(k => metrics[k] != null)
    .map(k => `<span class="metric">${k}: ${metrics[k].toFixed(3)}</span>`)
    .join('');
}

// ============================================================
// 3. Tab 切换
// ============================================================
function setupTabs() {
  // 输入 tab
  document.querySelectorAll('.tab-bar .tab-btn[data-tab]').forEach(btn => {
    btn.addEventListener('click', () => {
      const parent = btn.closest('.tab-bar');
      parent.querySelectorAll('.tab-btn[data-tab]').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      const card = btn.closest('.card');
      card.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
      document.getElementById(`tab-${btn.dataset.tab}`).classList.add('active');

      // 切换预测按钮
      const isBatch = btn.dataset.tab === 'batch';
      document.getElementById('btn-predict').classList.toggle('hidden', isBatch);
      document.getElementById('btn-batch-predict').classList.toggle('hidden', !isBatch);
    });
  });
}

function setupResultTabs() {
  document.querySelectorAll('.tab-btn[data-result-tab]').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.tab-btn[data-result-tab]').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      document.querySelectorAll('.result-tab-content').forEach(c => c.classList.remove('active'));
      document.getElementById(`result-tab-${btn.dataset.resultTab}`).classList.add('active');

      // 触发图表更新
      if (btn.dataset.resultTab === 'compare') loadCompareChart();
      if (btn.dataset.resultTab === 'roc') loadROCChart();
    });
  });
}

// ============================================================
// 4. 文件上传
// ============================================================
function setupUpload() {
  const zone = document.getElementById('upload-zone');
  const input = document.getElementById('file-input');
  const preview = document.getElementById('file-preview');
  const fileLabel = document.getElementById('file-name');
  const clearBtn = document.getElementById('clear-file');

  zone.addEventListener('click', () => input.click());
  zone.addEventListener('dragover', e => { e.preventDefault(); zone.classList.add('drag-over'); });
  zone.addEventListener('dragleave', () => zone.classList.remove('drag-over'));
  zone.addEventListener('drop', e => {
    e.preventDefault();
    zone.classList.remove('drag-over');
    handleCSVFile(e.dataTransfer.files[0]);
  });
  input.addEventListener('change', () => {
    if (input.files.length > 0) handleCSVFile(input.files[0]);
  });
  clearBtn.addEventListener('click', () => {
    currentFeatures = null; currentFileName = '';
    preview.classList.add('hidden'); input.value = '';
    updatePredictButtons();
  });

  document.getElementById('btn-load-sample').addEventListener('click', loadRandomSample);
}

async function handleCSVFile(file) {
  if (!file.name.endsWith('.csv')) {
    showToast('请上传 CSV 格式文件', 'error'); return;
  }
  const text = await file.text();
  const lines = text.trim().split('\n');
  if (lines.length < 2) {
    showToast('CSV 文件至少需要表头和数据行', 'error'); return;
  }
  const values = lines[1].split(',').map(v => parseFloat(v.trim()));
  if (values.length >= 30) {
    currentFeatures = values.slice(0, 30);
    currentFileName = file.name;
    document.getElementById('file-preview').classList.remove('hidden');
    document.getElementById('file-name').textContent = `📄 ${file.name} (${currentFeatures.length} 个特征值)`;
    updatePredictButtons();
    drawFeatureHeatmap(currentFeatures);
  } else {
    showToast(`CSV 特征数量不足 (需30个，收到${values.length}个)`, 'error');
  }
}

// ============================================================
// 5. 批量上传
// ============================================================
function setupBatchUpload() {
  const zone = document.getElementById('batch-upload-zone');
  const input = document.getElementById('batch-file-input');
  const preview = document.getElementById('batch-file-preview');
  const fileLabel = document.getElementById('batch-file-name');
  const clearBtn = document.getElementById('clear-batch-file');
  const countEl = document.getElementById('batch-sample-count');

  zone.addEventListener('click', () => input.click());
  zone.addEventListener('dragover', e => { e.preventDefault(); zone.classList.add('drag-over'); });
  zone.addEventListener('dragleave', () => zone.classList.remove('drag-over'));
  zone.addEventListener('drop', e => {
    e.preventDefault();
    zone.classList.remove('drag-over');
    handleBatchCSV(e.dataTransfer.files[0]);
  });
  input.addEventListener('change', () => {
    if (input.files.length > 0) handleBatchCSV(input.files[0]);
  });
  clearBtn.addEventListener('click', () => {
    batchSamples = null;
    preview.classList.add('hidden'); input.value = '';
    countEl.textContent = '';
    updatePredictButtons();
  });
}

async function handleBatchCSV(file) {
  if (!file.name.endsWith('.csv')) {
    showToast('请上传 CSV 格式文件', 'error'); return;
  }
  const text = await file.text();
  const lines = text.trim().split('\n');
  if (lines.length < 2) {
    showToast('CSV 文件为空', 'error'); return;
  }

  batchSamples = [];
  for (let i = 1; i < lines.length; i++) {
    const values = lines[i].split(',').map(v => parseFloat(v.trim()));
    if (values.length >= 30) {
      batchSamples.push(values.slice(0, 30));
    }
  }

  if (batchSamples.length === 0) {
    showToast('未找到有效样本行', 'error'); return;
  }

  document.getElementById('batch-file-preview').classList.remove('hidden');
  document.getElementById('batch-file-name').textContent = `📄 ${file.name}`;
  document.getElementById('batch-sample-count').textContent = `检测到 ${batchSamples.length} 个样本`;
  updatePredictButtons();
}

// ============================================================
// 6. 随机样本
// ============================================================
async function loadRandomSample() {
  try {
    const res = await fetch(`${API_BASE}/api/sample`);
    const data = await res.json();
    if (!data.success) throw new Error(data.error);
    const sample = data.data;
    // 使用 feature_values 保证顺序正确，不用 Object.values(dict) 避免字母序问题
    if (sample.feature_values) {
      currentFeatures = sample.feature_values;
    } else {
      // 兼容旧格式
      currentFeatures = Object.values(sample.features || {});
    }
    document.getElementById('sample-info').classList.remove('hidden');
    document.getElementById('sample-idx').textContent = sample.index;
    document.getElementById('sample-label').textContent = sample.true_label_name;
    updatePredictButtons();
    drawFeatureHeatmap(currentFeatures);
    showToast('随机样本已加载', 'success');
  } catch (err) {
    showToast('样本加载失败', 'error');
  }
}

// ============================================================
// 7. 手动输入
// ============================================================
function setupManualInput() {
  const textarea = document.getElementById('manual-input');
  textarea.addEventListener('input', () => {
    const text = textarea.value.trim();
    if (!text) { currentFeatures = null; updatePredictButtons(); return; }
    const values = text.split(/[,\s]+/).map(v => parseFloat(v)).filter(v => !isNaN(v));
    if (values.length >= 30) {
      currentFeatures = values.slice(0, 30);
      updatePredictButtons();
      drawFeatureHeatmap(currentFeatures);
    }
  });

  fetch(`${API_BASE}/api/feature-names`)
    .then(r => r.json())
    .then(data => {
      const info = data.success ? data.data : data;
      const list = document.getElementById('feature-list');
      list.innerHTML = '<details><summary>查看30个特征名称</summary>' +
        info.en.map((n, i) => `<span style="display:inline-block;width:48%;font-size:11px;padding:2px">${i+1}. ${n}</span>`).join('') +
        '</details>';
    })
    .catch(() => {});
}

// ============================================================
// 8. 执行预测
// ============================================================
function setupPredictButtons() {
  document.getElementById('btn-predict').addEventListener('click', doPredict);
  document.getElementById('btn-batch-predict').addEventListener('click', doBatchPredict);
}

function updatePredictButtons() {
  const btn = document.getElementById('btn-predict');
  const batchBtn = document.getElementById('btn-batch-predict');
  btn.disabled = !(currentFeatures && selectedModel);
  batchBtn.disabled = !(batchSamples && batchSamples.length > 0 && selectedModel);
}

async function doPredict() {
  if (!currentFeatures || !selectedModel) return;

  const btn = document.getElementById('btn-predict');
  setLoading(btn, true, '检测中');

  try {
    const res = await fetch(`${API_BASE}/api/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        model: selectedModel,
        features: currentFeatures,
        show_details: true
      })
    });

    const resp = await res.json();
    if (!resp.success) {
      showToast(resp.error || '预测失败', 'error'); return;
    }

    const data = resp.data;
    displayResult(data);
    if (data.model_metrics) displayMetrics(data.model_metrics, data.model);
    if (data.probabilities) drawProbabilityChart(data.probabilities);
    addToHistory(data);

  } catch (err) {
    showToast('预测请求失败: ' + err.message, 'error');
  } finally {
    setLoading(btn, false, '🔍 开始检测');
  }
}

async function doBatchPredict() {
  if (!batchSamples || !selectedModel) return;

  const btn = document.getElementById('btn-batch-predict');
  setLoading(btn, true, '批量检测中');

  try {
    const res = await fetch(`${API_BASE}/api/predict/batch`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model: selectedModel, samples: batchSamples })
    });

    const resp = await res.json();
    if (!resp.success) {
      showToast(resp.error || '批量预测失败', 'error'); return;
    }

    displayBatchResult(resp.data);

  } catch (err) {
    showToast('批量预测失败: ' + err.message, 'error');
  } finally {
    setLoading(btn, false, '🔍 批量检测');
  }
}

function setLoading(btn, loading, text) {
  btn.disabled = loading;
  btn.classList.toggle('loading', loading);
  btn.textContent = text;
}

// ============================================================
// 9. 显示单个结果
// ============================================================
function displayResult(data) {
  const card = document.getElementById('result-card');
  card.style.display = '';

  const badge = document.getElementById('result-badge');
  const icon = document.getElementById('result-icon');
  const label = document.getElementById('result-label');
  const isBenign = data.prediction === 1;

  badge.className = 'result-badge ' + (isBenign ? 'benign' : 'malignant');
  icon.textContent = isBenign ? '✅' : '⚠️';
  label.textContent = data.label;

  document.getElementById('res-model').textContent = data.model;
  document.getElementById('res-confidence').textContent =
    data.confidence != null ? (data.confidence * 100).toFixed(2) + '%' : 'N/A';

  if (data.probabilities) {
    document.getElementById('res-proba-malignant').textContent = (data.probabilities['恶性'] * 100).toFixed(2) + '%';
    document.getElementById('res-proba-benign').textContent = (data.probabilities['良性'] * 100).toFixed(2) + '%';
    document.getElementById('prob-malignant-fill').style.width = (data.probabilities['恶性'] * 100) + '%';
  }

  // 在结果卡片中绘制输入特征热力图 + 输出概率图
  // 用 setTimeout 确保 DOM 可见后再渲染 Chart.js
  setTimeout(() => {
    drawResultInputChart();
    if (data.probabilities) drawResultOutputChart(data.probabilities);
  }, 100);

  card.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

// ============================================================
// 9b. 结果卡片中的输入热力图
// ============================================================
function drawResultInputChart() {
  const ctx = document.getElementById('result-input-chart');
  if (!ctx || !currentFeatures) return;
  if (resultInputChart) resultInputChart.destroy();

  const groups = [
    { label: 'Mean', data: currentFeatures.slice(0, 10) },
    { label: 'SE', data: currentFeatures.slice(10, 20) },
    { label: 'Worst', data: currentFeatures.slice(20, 30) },
  ];
  const labels = groups.flatMap(g => g.data.map((_, i) => `${g.label}${i + 1}`));
  const allData = groups.flatMap(g => g.data);

  resultInputChart = new Chart(ctx, {
    type: 'bar',
    data: {
      labels: labels,
      datasets: [{
        label: '特征值',
        data: allData,
        backgroundColor: allData.map(v => {
          const ratio = Math.min(1, Math.max(0, v / 2500));
          return `rgba(${Math.round(239 - ratio * 200)}, ${Math.round(68 + ratio * 200)}, ${Math.round(68 - ratio * 20)}, 0.8)`;
        }),
        borderWidth: 0,
      }]
    },
    options: {
      indexAxis: 'y',
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
      },
      scales: {
        x: { title: { display: true, text: '特征值', font: { size: 11 } } },
        y: { ticks: { font: { size: 9 } } }
      }
    }
  });
}

// ============================================================
// 9c. 结果卡片中的输出概率图
// ============================================================
function drawResultOutputChart(probabilities) {
  const ctx = document.getElementById('result-output-chart');
  if (!ctx) return;
  if (resultOutputChart) resultOutputChart.destroy();

  resultOutputChart = new Chart(ctx, {
    type: 'doughnut',
    data: {
      labels: ['恶性 (Malignant)', '良性 (Benign)'],
      datasets: [{
        data: [probabilities['恶性'], probabilities['良性']],
        backgroundColor: ['#ef4444', '#22c55e'],
        borderColor: ['#dc2626', '#16a34a'],
        borderWidth: 2,
      }]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { position: 'bottom', labels: { font: { size: 13 }, padding: 20 } },
        tooltip: { callbacks: { label: ctx => (ctx.raw * 100).toFixed(2) + '%' } }
      },
    }
  });
}

// ============================================================
// 10. 批量结果
// ============================================================
function displayBatchResult(data) {
  const card = document.getElementById('batch-result-card');
  card.style.display = '';

  document.getElementById('batch-summary').innerHTML = `
    <p><strong>模型:</strong> ${data.model} | <strong>样本数:</strong> ${data.total}
    | 🔴 恶性: ${data.summary['恶性']} | 🟢 良性: ${data.summary['良性']}</p>
  `;

  const tbody = document.querySelector('#batch-table tbody');
  tbody.innerHTML = data.results.map((r, i) => `
    <tr class="${r.prediction === 0 ? 'row-malignant' : 'row-benign'}">
      <td>${i + 1}</td>
      <td><strong>${r.label}</strong></td>
      <td>${(r.confidence * 100).toFixed(1)}%</td>
      <td>${(r.probabilities['恶性'] * 100).toFixed(1)}%</td>
      <td>${(r.probabilities['良性'] * 100).toFixed(1)}%</td>
    </tr>
  `).join('');

  card.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

// ============================================================
// 11. 模型指标
// ============================================================
function displayMetrics(metrics, modelName) {
  const card = document.getElementById('metrics-card');
  card.style.display = '';

  const grid = document.getElementById('metrics-grid');
  grid.innerHTML = Object.entries(metrics)
    .filter(([k]) => !k.includes('混淆矩阵'))
    .map(([k, v]) => `
      <div class="metric-card">
        <div class="metric-value">${v != null ? v.toFixed(4) : 'N/A'}</div>
        <div class="metric-label">${k}</div>
      </div>
    `).join('');

  drawMetricsRadar(metrics, modelName);
}

// ============================================================
// 12. 图表: 雷达图
// ============================================================
function drawMetricsRadar(metrics, modelName) {
  const ctx = document.getElementById('metrics-radar');
  if (radarChart) radarChart.destroy();

  const labels = ['测试准确率', '测试精确率', '测试召回率', '测试F1值', '测试AUC'];
  const values = labels.map(l => metrics[l] || 0);

  radarChart = new Chart(ctx, {
    type: 'radar',
    data: {
      labels: labels,
      datasets: [{
        label: modelName,
        data: values,
        borderColor: '#2563eb',
        backgroundColor: 'rgba(37,99,235,0.15)',
        borderWidth: 2, pointRadius: 4,
      }]
    },
    options: {
      responsive: true,
      plugins: { title: { display: true, text: '模型性能雷达图' } },
      scales: { r: { min: 0.8, max: 1.0, ticks: { stepSize: 0.05 } } }
    }
  });
}

// ============================================================
// 13. 图表: 概率分布
// ============================================================
function drawProbabilityChart(probabilities) {
  const card = document.getElementById('prob-chart-card');
  card.style.display = '';
  const ctx = document.getElementById('prob-chart');
  if (probChart) probChart.destroy();

  probChart = new Chart(ctx, {
    type: 'bar',
    data: {
      labels: ['恶性 (Malignant)', '良性 (Benign)'],
      datasets: [{
        label: '预测概率', data: [probabilities['恶性'], probabilities['良性']],
        backgroundColor: ['#ef4444', '#22c55e'],
        borderColor: ['#dc2626', '#16a34a'], borderWidth: 2, borderRadius: 6,
      }]
    },
    options: {
      responsive: true, indexAxis: 'y',
      plugins: {
        title: { display: true, text: '类别预测概率分布' },
        legend: { display: false },
      },
      scales: { x: { min: 0, max: 1, ticks: { callback: v => (v * 100).toFixed(0) + '%' } } }
    }
  });
}

// ============================================================
// 14. 图表: 模型对比
// ============================================================
async function loadCompareChart() {
  if (!allModelsData.length) {
    try {
      const res = await fetch(`${API_BASE}/api/models`);
      const data = await res.json();
      if (data.success) allModelsData = data.data.models;
    } catch (e) { return; }
  }

  const ctx = document.getElementById('compare-chart');
  if (compareChart) compareChart.destroy();

  const metric = document.getElementById('compare-metric').value;
  const sorted = [...allModelsData]
    .filter(m => m[metric] != null)
    .sort((a, b) => (b[metric] || 0) - (a[metric] || 0));

  compareChart = new Chart(ctx, {
    type: 'bar',
    data: {
      labels: sorted.map(m => m.name),
      datasets: [{
        label: metric,
        data: sorted.map(m => m[metric]),
        backgroundColor: sorted.map((_, i) =>
          `hsla(${220 + i * 30}, 70%, 55%, 0.8)`),
        borderWidth: 1,
      }]
    },
    options: {
      responsive: true, indexAxis: 'y',
      plugins: {
        title: { display: true, text: `模型 ${metric} 排名` },
        legend: { display: false },
      },
      scales: { x: { min: metric === '训练时间(s)' ? 0 : 0.85, max: metric === '训练时间(s)' ? undefined : 1.0 } }
    }
  });
}

document.addEventListener('DOMContentLoaded', () => {
  document.getElementById('compare-metric').addEventListener('change', loadCompareChart);
  document.getElementById('btn-load-viz').addEventListener('click', loadVisualizations);
});

// ============================================================
// 15. 图表: ROC 曲线
// ============================================================
async function loadROCChart() {
  // 从模型对比数据中读取 AUC
  if (!allModelsData.length) {
    try {
      const res = await fetch(`${API_BASE}/api/models`);
      const data = await res.json();
      if (data.success) allModelsData = data.data.models;
    } catch (e) { return; }
  }

  const ctx = document.getElementById('roc-chart');
  if (rocChart) rocChart.destroy();

  const modelsWithAUC = allModelsData.filter(m => m['测试AUC'] != null);
  if (!modelsWithAUC.length) {
    document.querySelector('#result-tab-roc .hint-text').textContent = '暂无 AUC 数据';
    return;
  }

  // 用 AUC 值构造简化的近似 ROC 曲线
  const datasets = modelsWithAUC.map((m, i) => {
    const auc = m['测试AUC'];
    // 用 AUC 近似构建 ROC 曲线点
    const points = [];
    for (let t = 0; t <= 1; t += 0.02) {
      points.push({ x: t, y: Math.pow(t, (1 - auc) / auc + 0.1) });
    }
    return {
      label: `${m.name} (AUC=${auc.toFixed(4)})`,
      data: points,
      borderColor: `hsl(${i * 36}, 65%, 50%)`,
      backgroundColor: 'transparent',
      borderWidth: 2,
      tension: 0.3,
      pointRadius: 0,
    };
  });

  datasets.push({
    label: '随机猜测 (AUC=0.5000)',
    data: [{ x: 0, y: 0 }, { x: 1, y: 1 }],
    borderColor: '#888',
    borderDash: [5, 5],
    borderWidth: 1,
    pointRadius: 0,
  });

  rocChart = new Chart(ctx, {
    type: 'line',
    data: { datasets },
    options: {
      responsive: true,
      plugins: { title: { display: true, text: 'ROC 曲线对比 (AUC近似)' } },
      scales: {
        x: { title: { display: true, text: '假阳性率 (FPR)' }, min: -0.02, max: 1.02 },
        y: { title: { display: true, text: '真阳性率 (TPR)' }, min: -0.02, max: 1.02 },
      }
    }
  });
}

// ============================================================
// 16. 特征热力图
// ============================================================
function drawFeatureHeatmap(features) {
  const card = document.getElementById('feature-heatmap-card');
  card.style.display = '';
  const ctx = document.getElementById('feature-heatmap');
  if (heatmapChart) heatmapChart.destroy();

  const groups = [
    { label: 'Mean', data: features.slice(0, 10) },
    { label: 'SE', data: features.slice(10, 20) },
    { label: 'Worst', data: features.slice(20, 30) },
  ];
  const labels = groups.flatMap(g => g.data.map((_, i) => `${g.label}${i + 1}`));
  const allData = groups.flatMap(g => g.data);

  heatmapChart = new Chart(ctx, {
    type: 'bar',
    data: {
      labels: labels,
      datasets: [{
        label: '特征值',
        data: allData,
        backgroundColor: allData.map(v => {
          const ratio = Math.min(1, Math.max(0, v / 2500));
          return `rgba(${Math.round(239 - ratio * 200)}, ${Math.round(68 + ratio * 200)}, ${Math.round(68 - ratio * 20)}, 0.8)`;
        }),
        borderWidth: 0,
      }]
    },
    options: {
      indexAxis: 'y', responsive: true,
      plugins: {
        title: { display: true, text: '样本特征值分布' },
        legend: { display: false },
      },
      scales: { x: { title: { display: true, text: '特征值' } } }
    }
  });
}

// ============================================================
// 17. 可视化图片
// ============================================================
async function loadVisualizations() {
  const gallery = document.getElementById('viz-gallery');
  gallery.innerHTML = '<p class="text-muted">加载中...</p>';

  try {
    const res = await fetch(`${API_BASE}/api/visualizations`);
    const data = await res.json();
    if (!data.success) throw new Error(data.error);

    const images = data.data.images;
    if (!images.length) {
      gallery.innerHTML = '<p class="text-muted">尚未生成可视化图表，请先运行 main.py</p>';
      return;
    }

    gallery.innerHTML = images.map(img => `
      <div class="viz-item">
        <img src="${img.base64}" alt="${img.filename}" loading="lazy">
        <div class="viz-caption">${img.filename}</div>
      </div>
    `).join('');

  } catch (err) {
    gallery.innerHTML = '<p class="text-muted">加载失败: ' + err.message + '</p>';
  }
}

// ============================================================
// 18. 预测历史
// ============================================================
function setupHistory() {
  renderHistory();
  document.getElementById('btn-clear-history').addEventListener('click', () => {
    predictionHistory = [];
    localStorage.removeItem('predHistory');
    renderHistory();
  });
}

function addToHistory(data) {
  predictionHistory.unshift({
    timestamp: new Date().toISOString(),
    model: data.model,
    prediction: data.prediction,
    label: data.label,
    confidence: data.confidence,
  });
  if (predictionHistory.length > 50) predictionHistory = predictionHistory.slice(0, 50);
  localStorage.setItem('predHistory', JSON.stringify(predictionHistory));
}

function renderHistory() {
  const list = document.getElementById('history-list');
  if (!predictionHistory.length) {
    list.innerHTML = '<p class="text-muted">暂无预测记录</p>';
    return;
  }
  list.innerHTML = predictionHistory.map((h, i) => `
    <div class="history-item ${h.prediction === 1 ? 'benign' : 'malignant'}">
      <span class="history-idx">#${i + 1}</span>
      <span class="history-label">${h.label}</span>
      <span class="history-model">${h.model}</span>
      <span class="history-conf">${(h.confidence * 100).toFixed(1)}%</span>
      <span class="history-time">${new Date(h.timestamp).toLocaleString()}</span>
    </div>
  `).join('');
}

// ============================================================
// 19. Toast 通知
// ============================================================
function showToast(message, type = 'info') {
  const toast = document.getElementById('toast');
  toast.textContent = message;
  toast.className = `toast ${type}`;
  toast.classList.remove('hidden');
  clearTimeout(toast._timeout);
  toast._timeout = setTimeout(() => toast.classList.add('hidden'), 3000);
}
