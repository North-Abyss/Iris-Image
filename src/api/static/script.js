/**
 * Iris-Image Interactive Quantum Vision Studio
 * Author: Yuvanesh KS (@North-Abyss)
 */

let canvas, ctx;
let isDrawing = false;
let brushSize = 22;
let autoPredict = true;
let miniCanvas, miniCtx;
let sampleData = [];
let debounceTimer = null;
let activeTask = 'mnist_binary';
let tasksCache = {};
let benchmarksCache = null;

const ARCH_LABELS = {
    'Logistic Regression': 'Linear Softmax / Logit',
    'Classical MLP': '64-32 Dense',
    'SVM (RBF)': 'RBF Kernel',
    'Random Forest': '100 Estimators',
    'XGBoost': 'Boosted Trees'
};

document.addEventListener('DOMContentLoaded', async () => {
    initTheme();
    initCanvas();
    await fetchTasks();
    await switchTask(activeTask);
});

function switchAppTheme(themeName) {
    document.documentElement.setAttribute('data-theme', themeName);
    localStorage.setItem('iris_theme', themeName);
    const select = document.getElementById('theme-select');
    if (select && select.value !== themeName) {
        select.value = themeName;
    }
}

function initTheme() {
    const saved = localStorage.getItem('iris_theme') || 'skeuomorphism-dark';
    switchAppTheme(saved);
}

function switchAppMode(mode) {
    document.querySelectorAll('.mode-tabs .tactile-tab').forEach(btn => {
        btn.classList.toggle('active', btn.dataset.mode === mode);
    });
    const studio = document.getElementById('view-studio');
    const evaluate = document.getElementById('view-evaluate');
    const bench = document.getElementById('view-benchmarks');
    studio.style.display = mode === 'studio' ? 'grid' : 'none';
    evaluate.style.display = mode === 'evaluate' ? 'flex' : 'none';
    bench.style.display = mode === 'benchmarks' ? 'flex' : 'none';
    if (mode === 'benchmarks') {
        fetchBenchmarks();
    }
}

async function fetchTasks() {
    try {
        const response = await fetch('/api/tasks');
        const data = await response.json();
        if (data.status === 'success' && Array.isArray(data.tasks)) {
            const select = document.getElementById('task-select');
            select.innerHTML = '';
            tasksCache = {};
            data.tasks.forEach(t => {
                tasksCache[t.id] = t;
                const opt = document.createElement('option');
                opt.value = t.id;
                opt.textContent = t.loaded ? t.title : `${t.title} (not loaded)`;
                opt.disabled = !t.loaded;
                if (t.id === activeTask) opt.selected = true;
                select.appendChild(opt);
            });
        }
    } catch (err) {
        console.error('Failed to fetch tasks:', err);
    }
}

async function switchTask(taskId) {
    activeTask = taskId;
    const select = document.getElementById('task-select');
    if (select && select.value !== taskId) select.value = taskId;

    await fetchModelInfo(taskId);
    await fetchSamples(taskId);
}

function initCanvas() {
    canvas = document.getElementById('drawing-canvas');
    ctx = canvas.getContext('2d');

    miniCanvas = document.getElementById('mini-input-canvas');
    miniCtx = miniCanvas.getContext('2d');

    clearCanvas();

    canvas.addEventListener('mousedown', startDrawing);
    canvas.addEventListener('mousemove', draw);
    canvas.addEventListener('mouseup', stopDrawing);
    canvas.addEventListener('mouseleave', stopDrawing);

    canvas.addEventListener('touchstart', (e) => {
        e.preventDefault();
        const touch = e.touches[0];
        const rect = canvas.getBoundingClientRect();
        isDrawing = true;
        ctx.beginPath();
        ctx.moveTo(touch.clientX - rect.left, touch.clientY - rect.top);
    }, { passive: false });

    canvas.addEventListener('touchmove', (e) => {
        e.preventDefault();
        if (!isDrawing) return;
        const touch = e.touches[0];
        const rect = canvas.getBoundingClientRect();
        ctx.lineWidth = brushSize;
        ctx.lineCap = 'round';
        ctx.lineJoin = 'round';
        ctx.strokeStyle = '#ffffff';
        ctx.lineTo(touch.clientX - rect.left, touch.clientY - rect.top);
        ctx.stroke();
    }, { passive: false });

    canvas.addEventListener('touchend', (e) => {
        e.preventDefault();
        stopDrawing();
    }, { passive: false });

    const toggle = document.getElementById('auto-predict-toggle');
    if (toggle) {
        toggle.addEventListener('change', (e) => {
            autoPredict = e.target.checked;
        });
    }
}

function updateBrushSize(val) {
    brushSize = val;
    document.getElementById('brush-size-val').innerText = `${val}px`;
}

function startDrawing(e) {
    isDrawing = true;
    const rect = canvas.getBoundingClientRect();
    ctx.beginPath();
    ctx.moveTo(e.clientX - rect.left, e.clientY - rect.top);
    draw(e);
}

function draw(e) {
    if (!isDrawing) return;
    const rect = canvas.getBoundingClientRect();
    ctx.lineWidth = brushSize;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.strokeStyle = '#ffffff';
    ctx.lineTo(e.clientX - rect.left, e.clientY - rect.top);
    ctx.stroke();
    updateMiniThumbnail();
}

function stopDrawing() {
    if (!isDrawing) return;
    isDrawing = false;
    ctx.closePath();
    updateMiniThumbnail();
    if (autoPredict) {
        clearTimeout(debounceTimer);
        debounceTimer = setTimeout(() => {
            predictFromCanvas();
        }, 350);
    }
}

function clearCanvas() {
    ctx.fillStyle = '#000000';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    updateMiniThumbnail();
}

function updateMiniThumbnail() {
    miniCtx.clearRect(0, 0, 28, 28);
    miniCtx.drawImage(canvas, 0, 0, 28, 28);
}

function switchInputTab(tabName) {
    document.querySelectorAll('#view-studio .input-studio .tactile-tab').forEach(btn => {
        btn.classList.toggle('active', btn.dataset.tab === tabName);
    });
    document.querySelectorAll('#view-studio .tab-pane').forEach(pane => {
        pane.classList.toggle('active', pane.id === `tab-${tabName}`);
    });
}

function quickLoadPreset(index) {
    if (sampleData && sampleData.length > index) {
        loadSampleIntoCanvas(sampleData[index]);
    }
}

// -------------------------------------------------------------------------
// Inference & API Communication
// -------------------------------------------------------------------------

async function predictFromCanvas() {
    const dataUrl = canvas.toDataURL('image/png');
    showPredictingState(true);

    try {
        const response = await fetch('/predict_image', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ image: dataUrl, task: activeTask })
        });
        const data = await response.json();
        if (data.status === 'success') {
            renderPredictionResults(data);
        } else {
            console.error('Prediction error:', data.error);
        }
    } catch (err) {
        console.error('Fetch error:', err);
    } finally {
        showPredictingState(false);
    }
}

async function predictFromPixels(pixels) {
    showPredictingState(true);
    try {
        const response = await fetch('/predict_pixels', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ pixels: pixels, task: activeTask })
        });
        const data = await response.json();
        if (data.status === 'success') {
            renderPredictionResults(data);
        }
    } catch (err) {
        console.error('Fetch error:', err);
    } finally {
        showPredictingState(false);
    }
}

function showPredictingState(isLoading) {
    const chip = document.getElementById('latency-text');
    if (isLoading && chip) {
        chip.innerText = 'Quantum Simulating...';
    }
}

// -------------------------------------------------------------------------
// UI Rendering
// -------------------------------------------------------------------------

function renderPredictionResults(res) {
    const badge = document.getElementById('predicted-badge');
    const title = document.getElementById('predicted-title');
    const desc = document.getElementById('predicted-desc');
    const latency = document.getElementById('latency-text');

    badge.innerText = res.prediction;
    const isZero = res.prediction === 0;
    badge.style.color = isZero ? '#38bdf8' : '#c084fc';
    badge.style.borderColor = isZero ? '#38bdf8' : '#a855f7';
    badge.style.boxShadow = isZero ? '0 0 25px rgba(56, 189, 248, 0.4)' : '0 0 25px rgba(168, 85, 247, 0.4)';

    title.innerText = `${res.predicted_label} (${res.predicted_confidence}%)`;
    if (res.num_classes === 2) {
        desc.innerText = isZero
            ? 'Outer circular boundary activation detected'
            : 'Central vertical stroke geometry detected';
    } else {
        desc.innerText = `10-class ${res.feature_mode.toUpperCase()} readout · ${res.metrics.quantum_params} total params`;
    }
    latency.innerText = `${res.latency_ms} ms`;

    // Dynamic Confidence Bars
    const meters = document.getElementById('prob-meters-container');
    meters.innerHTML = '';
    const probs = res.class_probs || [];
    const isMulti = probs.length > 2;
    meters.classList.toggle('multi-class', isMulti);
    const toShow = isMulti ? [...probs].sort((a, b) => b.prob - a.prob).slice(0, 6) : probs;

    toShow.forEach((item, idx) => {
        const channel = document.createElement('div');
        channel.className = 'meter-channel';
        const barClass = (item.class_id === res.prediction || idx === 1) ? 'fill-digit-1' : 'fill-digit-0';
        channel.innerHTML = `
            <div class="meter-label">
                <span>${item.label}</span>
                <strong>${item.prob.toFixed(1)}%</strong>
            </div>
            <div class="meter-bar-track">
                <div class="meter-bar-fill ${barClass}" style="width: ${Math.min(100, Math.max(0, item.prob))}%;"></div>
            </div>
        `;
        meters.appendChild(channel);
    });

    // Stage 2: Feature Grid (normalize dynamically for dct_12 or [0,1] bilinear)
    const stage2Title = document.getElementById('stage2-title');
    const stage2Dim = document.getElementById('stage2-dim');
    if (res.feature_mode === 'dct_12') {
        stage2Title.innerText = '2D-DCT Modes';
        stage2Dim.innerText = '4 × 3 (12 DCT)';
    } else {
        stage2Title.innerText = 'Downsampled';
        stage2Dim.innerText = '4 × 3 (12 Pixels)';
    }

    const downView = document.getElementById('downsampled-grid-view');
    downView.innerHTML = '';
    const flatDown = res.downsampled_grid.flat();
    const minVal = res.feature_mode === 'dct_12' ? Math.min(...flatDown, -1e-6) : 0.0;
    const maxDown = res.feature_mode === 'dct_12' ? Math.max(...flatDown, 1e-6) : 1.0;
    const span = Math.max(1e-6, maxDown - minVal);

    res.downsampled_grid.forEach(row => {
        row.forEach(val => {
            const cell = document.createElement('div');
            cell.className = 'grid-cell';
            const norm = Math.min(1, Math.max(0, (val - minVal) / span));
            const lum = Math.round(norm * 255);
            cell.style.backgroundColor = `rgb(${lum}, ${lum}, ${lum})`;
            cell.style.color = lum > 128 ? '#000000' : '#ffffff';
            cell.innerText = Math.abs(val) > 0.05 ? val.toFixed(1) : '';
            downView.appendChild(cell);
        });
    });

    // Stage 3: Binarized 4x3 Grid
    const binView = document.getElementById('binarized-grid-view');
    binView.innerHTML = '';
    res.binarized_grid.forEach(row => {
        row.forEach(bit => {
            const cell = document.createElement('div');
            cell.className = 'grid-cell';
            cell.style.backgroundColor = bit === 1 ? '#ffffff' : '#000000';
            cell.style.color = bit === 1 ? '#000000' : '#444444';
            cell.innerText = bit;
            binView.appendChild(cell);
        });
    });

    // Stage 4: 8-Trit Register
    const tritView = document.getElementById('trit-register-view');
    tritView.innerHTML = '';
    res.trit_vector.forEach((trit, idx) => {
        const cell = document.createElement('div');
        cell.className = `trit-cell trit-${trit}`;
        cell.innerText = `t${idx}:${trit}`;
        tritView.appendChild(cell);
    });

    // Comparison Table (dynamic rows & exact params)
    const tbody = document.getElementById('comparison-tbody');
    tbody.innerHTML = '';
    const qRow = document.createElement('tr');
    qRow.className = 'quantum-row';
    qRow.innerHTML = `
        <td><strong>★ Qutrit VQC (Ours)</strong></td>
        <td>3 Layers, 8 Wires${res.num_classes > 2 ? ' + 16→10' : ''}</td>
        <td><span class="key-pill key-highlight">${res.metrics.quantum_params}</span></td>
        <td>${res.predicted_label}</td>
        <td>${res.predicted_confidence}%</td>
    `;
    tbody.appendChild(qRow);

    const classical = res.classical_comparison || {};
    const order = ['Logistic Regression', 'Classical MLP', 'SVM (RBF)', 'Random Forest', 'XGBoost'];
    order.forEach(name => {
        const entry = classical[name];
        if (!entry || entry.error) return;
        const conf = res.num_classes === 2 ? entry.confidence_1 : entry.confidence;
        const tr = document.createElement('tr');
        tr.innerHTML = `
            <td>${name}</td>
            <td>${ARCH_LABELS[name] || 'Classical'}</td>
            <td><span class="key-pill">${(entry.params ?? '-').toLocaleString()}</span></td>
            <td>${entry.predicted_label || entry.prediction}</td>
            <td>${(conf * 100).toFixed(1)}%</td>
        `;
        tbody.appendChild(tr);
    });

    // Quantum Perturbation Attribution Grid
    const shapView = document.getElementById('shap-grid-view');
    shapView.innerHTML = '';
    const flatShap = res.shap_attribution.flat();
    const maxShap = Math.max(...flatShap, 0.01);
    res.shap_attribution.forEach(row => {
        row.forEach(val => {
            const cell = document.createElement('div');
            cell.className = 'grid-cell';
            const intensity = Math.min(val / maxShap, 1.0);
            cell.style.backgroundColor = `rgba(56, 189, 248, ${0.15 + intensity * 0.8})`;
            cell.style.color = intensity > 0.4 ? '#ffffff' : '#94a3b8';
            cell.innerText = val > 0.01 ? val.toFixed(2) : '';
            shapView.appendChild(cell);
        });
    });
}

// -------------------------------------------------------------------------
// Samples & Presets
// -------------------------------------------------------------------------

async function fetchSamples(taskId = activeTask) {
    try {
        const response = await fetch(`/api/samples?task=${encodeURIComponent(taskId)}`);
        const data = await response.json();
        if (data.status === 'success' && data.samples.length > 0) {
            sampleData = data.samples;
            renderQuickChips(data.samples);
            renderSamplesList(data.samples);
            loadSampleIntoCanvas(data.samples[0]);
        } else {
            sampleData = [];
            document.getElementById('quick-chips-container').innerHTML = '<span class="quick-title">No presets</span>';
            document.getElementById('samples-container').innerHTML = '<div class="loading-spinner">No samples available for this task.</div>';
        }
    } catch (err) {
        console.error('Failed to load samples:', err);
    }
}

function renderQuickChips(samples) {
    const container = document.getElementById('quick-chips-container');
    container.innerHTML = '';
    samples.forEach((sample, idx) => {
        const btn = document.createElement('button');
        btn.className = `quick-chip ${sample.label % 2 === 0 ? 'chip-0' : 'chip-1'}`;
        btn.title = sample.name;
        btn.textContent = samples.length <= 6 ? `${sample.label} (${['A', 'B', 'C'][idx % 3]})` : sample.class_name;
        btn.onclick = () => quickLoadPreset(idx);
        container.appendChild(btn);
    });
}

function renderSamplesList(samples) {
    const container = document.getElementById('samples-container');
    container.innerHTML = '';

    samples.forEach(sample => {
        const card = document.createElement('div');
        card.className = 'sample-card';
        card.onclick = () => loadSampleIntoCanvas(sample);

        const badgeClass = sample.label % 2 === 0 ? 'zero' : 'one';
        card.innerHTML = `
            <div class="sample-badge ${badgeClass}">${sample.label}</div>
            <div class="sample-text">
                <strong>${sample.name}</strong>
                <span>Click to test</span>
            </div>
        `;
        container.appendChild(card);
    });
}

function loadSampleIntoCanvas(sample) {
    switchInputTab('draw');

    const pixels = sample.pixels;
    ctx.fillStyle = '#000000';
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    const cellW = canvas.width / 3;
    const cellH = canvas.height / 4;
    const minP = Math.min(...pixels, 0);
    const maxP = Math.max(...pixels, 1);
    const span = Math.max(1e-6, maxP - minP);

    for (let r = 0; r < 4; r++) {
        for (let c = 0; c < 3; c++) {
            const idx = r * 3 + c;
            const norm = activeTask === 'mnist_binary' ? pixels[idx] : (pixels[idx] - minP) / span;
            const lum = Math.round(Math.min(1, Math.max(0, norm)) * 255);
            if (lum > 20) {
                ctx.fillStyle = `rgb(${lum}, ${lum}, ${lum})`;
                ctx.beginPath();
                ctx.roundRect(c * cellW + 12, r * cellH + 12, cellW - 24, cellH - 24, 16);
                ctx.fill();
            }
        }
    }

    updateMiniThumbnail();
    predictFromPixels(pixels);
}

// -------------------------------------------------------------------------
// Image Upload Handling
// -------------------------------------------------------------------------

function handleFileUpload(e) {
    const file = e.target.files[0];
    if (!file) return;

    const reader = new FileReader();
    reader.onload = (event) => {
        const img = new Image();
        img.onload = () => {
            ctx.fillStyle = '#000000';
            ctx.fillRect(0, 0, canvas.width, canvas.height);
            ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
            updateMiniThumbnail();

            const preview = document.getElementById('upload-preview');
            preview.src = event.target.result;
            document.getElementById('upload-preview-wrapper').style.display = 'flex';

            predictFromCanvas();
        };
        img.src = event.target.result;
    };
    reader.readAsDataURL(file);
}

function predictUploadedImage() {
    predictFromCanvas();
}

async function fetchModelInfo(taskId = activeTask) {
    try {
        const response = await fetch(`/api/model_info?task=${encodeURIComponent(taskId)}`);
        const info = await response.json();
        if (info.status === 'success') {
            document.getElementById('badge-params').innerText = `${info.trainable_parameters} Params`;
            document.getElementById('badge-acc').innerText = `Test Acc: ${info.test_accuracy}`;
            document.getElementById('spec-params').innerText = `${info.trainable_parameters} Weights (${info.parameter_reduction} less than MLP)`;
            document.getElementById('spec-feature-mode').innerText = `${info.feature_mode} (12-dim)`;
            document.getElementById('active-task-summary').innerText =
                `Active: ${info.title} · ${info.feature_mode} · ${info.trainable_parameters} params · Acc ${info.test_accuracy}`;
        }
    } catch (e) {
        // silent
    }
}

// -------------------------------------------------------------------------
// Benchmarks & Scaling Tab
// -------------------------------------------------------------------------

async function fetchBenchmarks() {
    if (benchmarksCache) {
        renderBenchmarks();
        return;
    }
    try {
        const response = await fetch('/api/benchmarks');
        const data = await response.json();
        if (data.status === 'success') {
            benchmarksCache = data;
            renderBenchmarks();
        }
    } catch (err) {
        console.error('Failed to load benchmarks:', err);
    }
}

function renderBenchmarks() {
    if (!benchmarksCache) return;
    const v2Body = document.getElementById('v2-benchmark-tbody');
    v2Body.innerHTML = '';
    (benchmarksCache.v2_summary || []).forEach(row => {
        const tr = document.createElement('tr');
        if (row.model.includes('Qutrit')) tr.className = 'quantum-row';
        tr.innerHTML = `
            <td>${row.task}</td>
            <td><strong>${row.model}</strong></td>
            <td><span class="key-pill">${row.params.toLocaleString()}</span></td>
            <td>${row.acc_mean.toFixed(2)} ± ${row.acc_std.toFixed(2)}%</td>
            <td>${row.f1_mean.toFixed(2)} ± ${row.f1_std.toFixed(2)}%</td>
            <td>${row.n_seeds}</td>
        `;
        v2Body.appendChild(tr);
    });
    renderScalingTable();
    renderV2Chart();
    renderScalingChart();
}

function renderScalingTable() {
    if (!benchmarksCache) return;
    const factorFilter = document.getElementById('scaling-factor-filter').value;
    const datasetFilter = document.getElementById('scaling-dataset-filter').value;
    const tbody = document.getElementById('scaling-tbody');
    tbody.innerHTML = '';

    const rows = (benchmarksCache.scaling_groups || []).filter(r =>
        (factorFilter === 'ALL' || r.factor === factorFilter) &&
        (datasetFilter === 'ALL' || r.dataset === datasetFilter)
    );

    rows.forEach(r => {
        const tr = document.createElement('tr');
        if (r.model.includes('Qutrit')) tr.className = 'quantum-row';
        tr.innerHTML = `
            <td>${r.factor}</td>
            <td>${r.dataset}</td>
            <td><strong>${r.model}</strong></td>
            <td>${r.n_train}</td>
            <td>${r.epochs}</td>
            <td>${r.acc_mean.toFixed(2)} ± ${r.acc_std.toFixed(2)}%</td>
            <td>${r.f1_mean.toFixed(2)} ± ${r.f1_std.toFixed(2)}%</td>
            <td>${r.time_mean}s</td>
            <td>${r.n_seeds}</td>
        `;
        tbody.appendChild(tr);
    });
}

const BENCH_COLORS = {
    'Qutrit VQC': '#8B7CFF',
    'Qubit VQC': '#1FC8A6',
    'Logistic Regression': '#FFB454',
    'Classical MLP': '#FF6B8A',
    'SVM': '#5AA9E6',
    'Random Forest': '#9BE15D',
    'XGBoost': '#E85D75'
};

function benchModelColor(model) {
    for (const [key, color] of Object.entries(BENCH_COLORS)) {
        if (model.includes(key)) return color;
    }
    return '#9AA3B2';
}

function svgNode(tag, attrs, text) {
    const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
    Object.entries(attrs || {}).forEach(([key, value]) => node.setAttribute(key, value));
    if (text !== undefined) node.textContent = String(text);
    return node;
}

function benchAxes(svg, left, top, plotW, plotH) {
    for (const tick of [0, 25, 50, 75, 100]) {
        const y = top + plotH - (tick / 100) * plotH;
        svg.appendChild(svgNode('line', {
            x1: left, y1: y, x2: left + plotW, y2: y,
            stroke: 'rgba(148,163,184,0.28)', 'stroke-width': 1
        }));
        svg.appendChild(svgNode('text', {
            x: left - 8, y: y + 4, fill: '#9AA3B2', 'font-size': 10, 'text-anchor': 'end'
        }, `${tick}%`));
    }
    svg.appendChild(svgNode('line', {
        x1: left, y1: top, x2: left, y2: top + plotH,
        stroke: 'rgba(148,163,184,0.55)', 'stroke-width': 1
    }));
}

function benchLegend(legend, models, note) {
    legend.replaceChildren();
    models.forEach(model => {
        const item = document.createElement('span');
        item.className = 'legend-item';
        const swatch = document.createElement('span');
        swatch.className = 'legend-swatch';
        swatch.style.background = benchModelColor(model);
        const label = document.createElement('span');
        label.textContent = model;
        item.append(swatch, label);
        legend.appendChild(item);
    });
    if (note) {
        const noteEl = document.createElement('span');
        noteEl.className = 'legend-item';
        noteEl.textContent = note;
        legend.appendChild(noteEl);
    }
}

function renderV2Chart() {
    const svg = document.getElementById('v2-chart-svg');
    const legend = document.getElementById('v2-chart-legend');
    if (!svg || !legend || !benchmarksCache) return;
    svg.replaceChildren();

    const taskFilter = document.getElementById('v2-chart-task').value;
    let rows = (benchmarksCache.v2_summary || []).slice();
    if (taskFilter !== 'ALL') rows = rows.filter(r => r.task === taskFilter);

    const preferredTasks = ['mnist_binary', 'mnist_multiclass', 'fashion_multiclass'];
    const tasks = [...new Set(rows.map(r => r.task))].sort((a, b) =>
        preferredTasks.indexOf(a) - preferredTasks.indexOf(b));
    const models = [...new Set(rows.map(r => r.model))].sort();
    benchLegend(legend, models);
    if (!rows.length || !tasks.length) {
        svg.appendChild(svgNode('text', { x: 380, y: 150, fill: '#9AA3B2', 'font-size': 12, 'text-anchor': 'middle' }, 'No benchmark rows'));
        return;
    }

    const left = 48, top = 18, plotW = 690, plotH = 222, bottom = 60;
    benchAxes(svg, left, top, plotW, plotH);
    const bandW = plotW / tasks.length;
    const barW = Math.max(4, Math.min(18, (bandW - 24) / Math.max(1, models.length)));
    const shortTask = {
        mnist_binary: 'Binary MNIST',
        mnist_multiclass: 'MNIST 10-Cls',
        fashion_multiclass: 'Fashion 10-Cls'
    };

    tasks.forEach((task, ti) => {
        models.forEach((model, mi) => {
            const row = rows.find(r => r.task === task && r.model === model);
            if (!row) return;
            const height = Math.max(0, Math.min(100, row.acc_mean)) / 100 * plotH;
            const x = left + ti * bandW + bandW / 2 - (models.length * barW) / 2 + mi * barW;
            const y = top + plotH - height;
            const rect = svgNode('rect', {
                x: x, y: y, width: barW, height: height, rx: 2,
                fill: benchModelColor(model), opacity: 0.9
            });
            rect.appendChild(svgNode('title', {},
                `${task} · ${model}: ${row.acc_mean.toFixed(2)} ± ${row.acc_std.toFixed(2)}% (${row.params} params)`));
            svg.appendChild(rect);
            if (barW >= 12) {
                svg.appendChild(svgNode('text', {
                    x: x + barW / 2, y: y - 3, fill: '#E2E8F0', 'font-size': 8, 'text-anchor': 'middle'
                }, row.acc_mean.toFixed(0)));
            }
        });
        svg.appendChild(svgNode('text', {
            x: left + ti * bandW + bandW / 2, y: top + plotH + 18,
            fill: '#CBD5E1', 'font-size': 10, 'text-anchor': 'middle'
        }, shortTask[task] || task));
    });
    svg.appendChild(svgNode('text', {
        x: left + plotW / 2, y: top + plotH + bottom - 8,
        fill: '#9AA3B2', 'font-size': 9, 'text-anchor': 'middle'
    }, 'Mean test accuracy ± std (3 seeds, CI Run 49726929886)'));
}

function renderScalingChart() {
    const svg = document.getElementById('scaling-chart-svg');
    const legend = document.getElementById('scaling-chart-legend');
    if (!svg || !legend || !benchmarksCache) return;
    svg.replaceChildren();

    const factorSelect = document.getElementById('scaling-factor-filter');
    const datasetSelect = document.getElementById('scaling-dataset-filter');
    const factor = factorSelect && factorSelect.value !== 'ALL' ? factorSelect.value : 'S';
    const dataset = datasetSelect && datasetSelect.value !== 'ALL' ? datasetSelect.value : 'fashion_multiclass';
    const rows = (benchmarksCache.scaling_groups || []).filter(r =>
        r.factor === factor && r.dataset === dataset);

    const preferredModels = ['Qutrit VQC', 'Qubit VQC', 'Logistic Regression', 'Classical MLP (64-32)'];
    const models = preferredModels.filter(m => rows.some(r => r.model === m));
    benchLegend(legend, models, `Factor ${factor} · ${dataset}`);
    if (!rows.length || !models.length) {
        svg.appendChild(svgNode('text', { x: 380, y: 150, fill: '#9AA3B2', 'font-size': 12, 'text-anchor': 'middle' }, 'No scaling rows'));
        return;
    }

    const left = 48, top = 18, plotW = 690, plotH = 222;
    benchAxes(svg, left, top, plotW, plotH);
    const xValues = [...new Set(rows.map(r => factor === 'S' ? r.n_train : r.epochs))].sort((a, b) => a - b);
    const xFor = value => left + (xValues.indexOf(value) + 1) * (plotW / (xValues.length + 1));

    models.forEach(model => {
        const points = rows.filter(r => r.model === model).sort((a, b) =>
            (factor === 'S' ? a.n_train - b.n_train : a.epochs - b.epochs));
        if (!points.length) return;
        const coords = points.map(r => ({
            x: xFor(factor === 'S' ? r.n_train : r.epochs),
            y: top + plotH - Math.max(0, Math.min(100, r.acc_mean)) / 100 * plotH,
            r: r
        }));
        svg.appendChild(svgNode('polyline', {
            points: coords.map(p => `${p.x},${p.y}`).join(' '),
            fill: 'none', stroke: benchModelColor(model), 'stroke-width': 2
        }));
        coords.forEach(p => {
            if (p.r.acc_std > 0) {
                const span = p.r.acc_std / 100 * plotH;
                svg.appendChild(svgNode('line', {
                    x1: p.x, y1: Math.max(top, p.y - span), x2: p.x, y2: Math.min(top + plotH, p.y + span),
                    stroke: benchModelColor(model), 'stroke-width': 1, opacity: 0.65
                }));
            }
            const dot = svgNode('circle', { cx: p.x, cy: p.y, r: 4, fill: benchModelColor(model) });
            dot.appendChild(svgNode('title', {},
                `${model}: ${p.r.acc_mean.toFixed(2)} ± ${p.r.acc_std.toFixed(2)}% · ${p.r.n_seeds} seed(s) · ${p.r.time_mean}s`));
            svg.appendChild(dot);
        });
    });

    xValues.forEach(value => {
        svg.appendChild(svgNode('text', {
            x: xFor(value), y: top + plotH + 18,
            fill: '#CBD5E1', 'font-size': 10, 'text-anchor': 'middle'
        }, String(value)));
    });
    svg.appendChild(svgNode('text', {
        x: left + plotW / 2, y: top + plotH + 42,
        fill: '#9AA3B2', 'font-size': 9, 'text-anchor': 'middle'
    }, factor === 'S' ? 'Training samples (and optimizer steps)' : 'Epoch budget'));
}

function setBenchmarkView(view) {
    document.querySelectorAll('.bench-view-tabs .tactile-tab').forEach(btn => {
        btn.classList.toggle('active', btn.dataset.view === view);
    });
    const charts = document.getElementById('benchmarks-charts-panel');
    const v2 = document.getElementById('v2-table-unit');
    const scaling = document.getElementById('scaling-table-unit');
    if (charts) charts.style.display = (view === 'graphs' || view === 'both') ? 'grid' : 'none';
    if (v2) v2.style.display = (view === 'tables' || view === 'both') ? 'block' : 'none';
    if (scaling) scaling.style.display = (view === 'tables' || view === 'both') ? 'block' : 'none';
    if (view !== 'tables') {
        renderV2Chart();
        renderScalingChart();
    }
}

function toggleBenchmarkTable(section) {
    const wrap = document.getElementById(`${section}-table-wrap`);
    if (!wrap) return;
    const button = wrap.closest('.tactile-unit').querySelector('.toggle-table-btn');
    const showing = wrap.style.display !== 'none';
    wrap.style.display = showing ? 'none' : 'block';
    if (button) button.textContent = showing ? 'Show Table' : 'Hide Table';
}

// -------------------------------------------------------------------------
// Live Batch & K-Fold Evaluation
// -------------------------------------------------------------------------

async function runLiveEvaluation() {
    const btn = document.getElementById('run-live-eval-btn');
    const batchBody = document.getElementById('live-batch-tbody');
    const kfoldBody = document.getElementById('live-kfold-tbody');
    const cmBox = document.getElementById('live-cm-container');

    const nSamples = parseInt(document.getElementById('live-eval-samples').value, 10);
    const kFolds = parseInt(document.getElementById('live-eval-kfolds').value, 10);
    const includeSeeds = document.getElementById('live-eval-seeds').checked;

    btn.disabled = true;
    btn.textContent = '⏳ Running...';
    batchBody.innerHTML = '<tr><td colspan="5">Running live Qutrit &amp; classical evaluation...</td></tr>';
    kfoldBody.innerHTML = '<tr><td colspan="5">Running Stratified K-Fold CV...</td></tr>';

    try {
        const resp = await fetch('/api/evaluate_live', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                task: activeTask,
                n_samples: nSamples,
                k_folds: kFolds,
                include_seed_folds: includeSeeds
            })
        });
        const data = await resp.json();
        if (data.status !== 'success') {
            batchBody.innerHTML = `<tr><td colspan="5">Error: ${data.error || 'Evaluation failed'}</td></tr>`;
            return;
        }

        batchBody.innerHTML = '';
        (data.batch_results || []).forEach(r => {
            const tr = document.createElement('tr');
            if (r.model.includes('Qutrit')) tr.className = 'quantum-row';
            if (r.error) {
                tr.innerHTML = `<td>${r.model}</td><td colspan="4">${r.error}</td>`;
            } else {
                tr.innerHTML = `
                    <td><strong>${r.model}</strong></td>
                    <td><span class="key-pill">${r.params.toLocaleString()}</span></td>
                    <td>${r.accuracy.toFixed(2)}%</td>
                    <td>${r.macro_f1.toFixed(2)}%</td>
                    <td>${r.time_sec}s</td>
                `;
            }
            batchBody.appendChild(tr);
        });

        kfoldBody.innerHTML = '';
        (data.kfold_results || []).forEach(r => {
            const tr = document.createElement('tr');
            tr.innerHTML = `
                <td>${r.model}</td>
                <td>${r.k_folds}-Fold</td>
                <td>${r.acc_mean.toFixed(2)} ± ${r.acc_std.toFixed(2)}%</td>
                <td>${r.f1_mean.toFixed(2)} ± ${r.f1_std.toFixed(2)}%</td>
                <td>${r.time_sec}s</td>
            `;
            kfoldBody.appendChild(tr);
        });

        const qSeeds = data.quantum_seed_folds || [];
        if (qSeeds.length > 0) {
            const accs = qSeeds.map(s => s.accuracy);
            const f1s = qSeeds.map(s => s.macro_f1);
            const mean = arr => arr.reduce((a, b) => a + b, 0) / arr.length;
            const std = arr => arr.length > 1
                ? Math.sqrt(arr.reduce((s, x) => s + (x - mean(arr)) ** 2, 0) / (arr.length - 1))
                : 0;
            const tr = document.createElement('tr');
            tr.className = 'quantum-row';
            tr.innerHTML = `
                <td><strong>★ Qutrit VQC (Seeds ${qSeeds.map(s => s.seed).join(',')})</strong></td>
                <td>${qSeeds.length} Seeds</td>
                <td>${mean(accs).toFixed(2)} ± ${std(accs).toFixed(2)}%</td>
                <td>${mean(f1s).toFixed(2)} ± ${std(f1s).toFixed(2)}%</td>
                <td>${qSeeds.reduce((a, s) => a + s.time_sec, 0).toFixed(1)}s</td>
            `;
            kfoldBody.prepend(tr);
        }

        renderConfusionMatrix(cmBox, data.confusion_matrix, data.class_names);
    } catch (err) {
        batchBody.innerHTML = `<tr><td colspan="5">Request error: ${err}</td></tr>`;
    } finally {
        btn.disabled = false;
        btn.textContent = '⚡ RUN LIVE TEST';
    }
}

function renderConfusionMatrix(container, cm, classNames) {
    if (!cm || cm.length === 0) {
        container.textContent = 'No confusion matrix data.';
        return;
    }
    const maxVal = Math.max(1, ...cm.flat());
    const table = document.createElement('table');
    table.className = 'cm-table';

    const thead = document.createElement('thead');
    const hRow = document.createElement('tr');
    hRow.innerHTML = '<th>True \\ Pred</th>' + classNames.map(c => `<th>${c.replace('Digit ', '')}</th>`).join('');
    thead.appendChild(hRow);
    table.appendChild(thead);

    const tbody = document.createElement('tbody');
    cm.forEach((row, rIdx) => {
        const tr = document.createElement('tr');
        const labelTd = document.createElement('th');
        labelTd.textContent = classNames[rIdx] || rIdx;
        tr.appendChild(labelTd);

        row.forEach((val, cIdx) => {
            const td = document.createElement('td');
            const alpha = (val / maxVal) * 0.75;
            td.style.backgroundColor = rIdx === cIdx
                ? `rgba(56, 189, 248, ${0.12 + alpha})`
                : (val > 0 ? `rgba(192, 132, 252, ${0.08 + alpha * 0.6})` : 'transparent');
            td.textContent = val;
            tr.appendChild(td);
        });
        tbody.appendChild(tr);
    });
    table.appendChild(tbody);

    container.innerHTML = '';
    container.appendChild(table);
}
