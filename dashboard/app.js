// ===== Self-Pruning Neural Network Dashboard =====

const TOTAL_PARAMS = 3072*512 + 512 + 512*256 + 256 + 256*128 + 128 + 128*10 + 10;
// 1,572,864 + 512 + 131,072 + 256 + 32,768 + 128 + 1,280 + 10 = ~1,738,890

const RESULTS_PATH = '../outputs/results.json';
const GATE_IMAGES = [
    { lambda: '1e-05', path: '../outputs/gate_dist_lambda_1e-05.png' },
    { lambda: '0.0001', path: '../outputs/gate_dist_lambda_0.0001.png' },
    { lambda: '0.001', path: '../outputs/gate_dist_lambda_0.001.png' }
];

// ===== Color Palette =====
const COLORS = {
    green: '#10b981',
    greenLight: 'rgba(16, 185, 129, 0.15)',
    orange: '#f59e0b',
    orangeLight: 'rgba(245, 158, 11, 0.15)',
    blue: '#3b82f6',
    blueLight: 'rgba(59, 130, 246, 0.15)',
    purple: '#6366f1',
    purpleLight: 'rgba(99, 102, 241, 0.15)',
    red: '#ef4444',
    redLight: 'rgba(239, 68, 68, 0.15)',
    text: '#9898b8',
    gridLine: 'rgba(99, 102, 241, 0.08)',
};

// ===== Utility Functions =====
function formatNumber(n) {
    if (n >= 1_000_000) return (n / 1_000_000).toFixed(2) + 'M';
    if (n >= 1_000) return (n / 1_000).toFixed(1) + 'K';
    return n.toString();
}

function formatLambda(lam) {
    if (lam === 1e-5) return '1e-5';
    if (lam === 1e-4) return '1e-4';
    if (lam === 1e-3) return '1e-3';
    return lam.toExponential();
}

function animateValue(el, endVal, suffix = '', duration = 1200) {
    const startTime = performance.now();
    const startVal = 0;
    function update(now) {
        const elapsed = now - startTime;
        const progress = Math.min(elapsed / duration, 1);
        const eased = 1 - Math.pow(1 - progress, 3);
        const current = startVal + (endVal - startVal) * eased;
        el.textContent = current.toFixed(endVal < 10 ? 4 : 1) + suffix;
        if (progress < 1) requestAnimationFrame(update);
    }
    requestAnimationFrame(update);
}

// ===== Load Results =====
async function loadResults() {
    try {
        const response = await fetch(RESULTS_PATH);
        if (!response.ok) throw new Error('File not found');
        const data = await response.json();
        return data;
    } catch (err) {
        console.warn('Could not load results.json:', err.message);
        // Fallback representative data
        return [
            { lambda: 1e-5, accuracy: 52.4, sparsity: 8.3 },
            { lambda: 1e-4, accuracy: 50.1, sparsity: 41.7 },
            { lambda: 1e-3, accuracy: 45.6, sparsity: 78.2 }
        ];
    }
}

// ===== Populate KPI Cards =====
function populateKPIs(results) {
    const bestAcc = results.reduce((a, b) => a.accuracy > b.accuracy ? a : b);
    const maxSparse = results.reduce((a, b) => a.sparsity > b.sparsity ? a : b);
    
    // Find sweet spot: best balance of accuracy and sparsity using a score
    const sweetSpot = results.reduce((best, r) => {
        const score = (r.accuracy / 100) * 0.6 + (r.sparsity / 100) * 0.4;
        return score > best.score ? { ...r, score } : best;
    }, { score: -1 });

    const bestAccEl = document.getElementById('bestAccuracy');
    const maxSparseEl = document.getElementById('maxSparsity');
    const sweetSpotEl = document.getElementById('sweetSpot');
    const totalParamsEl = document.getElementById('totalParams');

    animateValue(bestAccEl, bestAcc.accuracy, '%');
    animateValue(maxSparseEl, maxSparse.sparsity, '%');
    
    sweetSpotEl.textContent = formatLambda(sweetSpot.lambda);
    totalParamsEl.textContent = formatNumber(TOTAL_PARAMS);

    document.getElementById('bestAccLambda').textContent = `λ = ${formatLambda(bestAcc.lambda)}`;
    document.getElementById('maxSparseLambda').textContent = `λ = ${formatLambda(maxSparse.lambda)}`;
    document.getElementById('sweetDetail').textContent = 
        `Acc: ${sweetSpot.accuracy}% | Sparse: ${sweetSpot.sparsity}%`;
}

// ===== Trade-off Chart =====
function createTradeoffChart(results) {
    const ctx = document.getElementById('tradeoffChart').getContext('2d');
    
    const labels = results.map(r => formatLambda(r.lambda));
    const accuracies = results.map(r => r.accuracy);
    const sparsities = results.map(r => r.sparsity);

    new Chart(ctx, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [
                {
                    label: 'Test Accuracy (%)',
                    data: accuracies,
                    backgroundColor: COLORS.greenLight,
                    borderColor: COLORS.green,
                    borderWidth: 2,
                    borderRadius: 8,
                    yAxisID: 'y',
                    order: 2
                },
                {
                    label: 'Sparsity (%)',
                    data: sparsities,
                    type: 'line',
                    borderColor: COLORS.orange,
                    backgroundColor: COLORS.orangeLight,
                    pointBackgroundColor: COLORS.orange,
                    pointBorderColor: '#fff',
                    pointBorderWidth: 2,
                    pointRadius: 6,
                    pointHoverRadius: 9,
                    borderWidth: 3,
                    tension: 0.3,
                    fill: true,
                    yAxisID: 'y1',
                    order: 1
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            aspectRatio: 2.5,
            interaction: {
                mode: 'index',
                intersect: false,
            },
            plugins: {
                legend: {
                    position: 'top',
                    labels: {
                        color: COLORS.text,
                        font: { family: "'Inter', sans-serif", size: 12, weight: 500 },
                        boxWidth: 14,
                        padding: 20,
                        usePointStyle: true,
                        pointStyle: 'rectRounded'
                    }
                },
                tooltip: {
                    backgroundColor: 'rgba(17, 17, 40, 0.95)',
                    titleColor: '#e8e8f0',
                    bodyColor: '#9898b8',
                    borderColor: 'rgba(99, 102, 241, 0.3)',
                    borderWidth: 1,
                    padding: 14,
                    cornerRadius: 10,
                    titleFont: { family: "'Inter', sans-serif", weight: 600, size: 13 },
                    bodyFont: { family: "'JetBrains Mono', monospace", size: 12 },
                    callbacks: {
                        label: function(ctx) {
                            return `${ctx.dataset.label}: ${ctx.parsed.y.toFixed(2)}%`;
                        }
                    }
                }
            },
            scales: {
                x: {
                    grid: { color: COLORS.gridLine },
                    ticks: {
                        color: COLORS.text,
                        font: { family: "'JetBrains Mono', monospace", size: 12 }
                    },
                    title: {
                        display: true,
                        text: 'Lambda (λ)',
                        color: COLORS.text,
                        font: { family: "'Inter', sans-serif", size: 13, weight: 500 }
                    }
                },
                y: {
                    position: 'left',
                    grid: { color: COLORS.gridLine },
                    ticks: {
                        color: COLORS.green,
                        font: { family: "'JetBrains Mono', monospace", size: 11 },
                        callback: v => v + '%'
                    },
                    title: {
                        display: true,
                        text: 'Test Accuracy (%)',
                        color: COLORS.green,
                        font: { family: "'Inter', sans-serif", size: 12, weight: 500 }
                    },
                    min: 0,
                    max: 100
                },
                y1: {
                    position: 'right',
                    grid: { drawOnChartArea: false },
                    ticks: {
                        color: COLORS.orange,
                        font: { family: "'JetBrains Mono', monospace", size: 11 },
                        callback: v => v + '%'
                    },
                    title: {
                        display: true,
                        text: 'Sparsity (%)',
                        color: COLORS.orange,
                        font: { family: "'Inter', sans-serif", size: 12, weight: 500 }
                    },
                    min: 0,
                    max: 100
                }
            }
        }
    });
}

// ===== Results Table =====
function populateTable(results) {
    const tbody = document.getElementById('tableBody');
    tbody.innerHTML = '';

    results.forEach((r, i) => {
        const prunedWeights = Math.round(TOTAL_PARAMS * r.sparsity / 100);
        const rating = r.sparsity > 60 ? 2 : r.sparsity > 20 ? 4 : 5;
        
        const tr = document.createElement('tr');
        tr.style.animationDelay = `${0.5 + i * 0.1}s`;
        
        tr.innerHTML = `
            <td style="color: var(--accent-indigo);">${formatLambda(r.lambda)}</td>
            <td class="accuracy-val">${r.accuracy.toFixed(2)}%</td>
            <td class="sparsity-val">${r.sparsity.toFixed(2)}%</td>
            <td style="color: var(--text-secondary);">${formatNumber(prunedWeights)}</td>
            <td>
                <span class="rating-star">
                    ${Array.from({length: 5}, (_, j) => 
                        j < rating 
                            ? '<span class="star">★</span>' 
                            : '<span class="star-empty">★</span>'
                    ).join('')}
                </span>
            </td>
        `;
        tbody.appendChild(tr);
    });
}

// ===== Gate Distribution Cards =====
function populateGates(results) {
    const grid = document.getElementById('gatesGrid');
    grid.innerHTML = '';

    GATE_IMAGES.forEach((gate, i) => {
        const result = results[i] || {};
        
        const card = document.createElement('div');
        card.className = 'gate-card';
        card.innerHTML = `
            <div class="gate-card-header">
                <span class="gate-lambda">λ = ${gate.lambda}</span>
                <span class="gate-label">Gate Distribution</span>
            </div>
            <div class="gate-card-body">
                <img src="${gate.path}" alt="Gate distribution for lambda=${gate.lambda}" 
                     onerror="this.parentElement.innerHTML='<div style=\\'padding:40px;text-align:center;color:var(--text-muted);font-size:13px;\\'>Run train.py to generate plots</div>'">
            </div>
            <div class="gate-card-footer">
                <span>Accuracy: ${result.accuracy ? result.accuracy.toFixed(1) + '%' : '—'}</span>
                <span>Sparsity: ${result.sparsity ? result.sparsity.toFixed(1) + '%' : '—'}</span>
            </div>
        `;
        grid.appendChild(card);
    });
}

// ===== Floating Particles =====
function createParticles() {
    const container = document.getElementById('bgParticles');
    const count = 20;
    
    for (let i = 0; i < count; i++) {
        const particle = document.createElement('div');
        const size = Math.random() * 4 + 2;
        const x = Math.random() * 100;
        const y = Math.random() * 100;
        const duration = Math.random() * 15 + 10;
        const delay = Math.random() * 5;
        
        particle.style.cssText = `
            position: absolute;
            width: ${size}px;
            height: ${size}px;
            left: ${x}%;
            top: ${y}%;
            background: rgba(99, 102, 241, ${Math.random() * 0.15 + 0.05});
            border-radius: 50%;
            animation: particleFloat ${duration}s ${delay}s ease-in-out infinite;
            pointer-events: none;
        `;
        container.appendChild(particle);
    }

    // Add particle animation
    const style = document.createElement('style');
    style.textContent = `
        @keyframes particleFloat {
            0%, 100% { transform: translate(0, 0) scale(1); opacity: 0.5; }
            25% { transform: translate(${Math.random() * 60 - 30}px, ${Math.random() * 60 - 30}px) scale(1.2); opacity: 0.8; }
            50% { transform: translate(${Math.random() * 60 - 30}px, ${Math.random() * 60 - 30}px) scale(0.8); opacity: 0.4; }
            75% { transform: translate(${Math.random() * 60 - 30}px, ${Math.random() * 60 - 30}px) scale(1.1); opacity: 0.7; }
        }
    `;
    document.head.appendChild(style);
}

// ===== Initialize =====
async function init() {
    createParticles();
    
    const results = await loadResults();
    
    populateKPIs(results);
    createTradeoffChart(results);
    populateTable(results);
    populateGates(results);
    
    // Update status badge
    const statusBadge = document.getElementById('statusBadge');
    try {
        await fetch(RESULTS_PATH);
        statusBadge.textContent = 'Results Loaded';
        statusBadge.className = 'badge badge-green';
    } catch {
        statusBadge.textContent = 'Using Fallback Data';
        statusBadge.className = 'badge badge-orange';
        statusBadge.style.background = 'rgba(245, 158, 11, 0.15)';
        statusBadge.style.color = '#f59e0b';
        statusBadge.style.borderColor = 'rgba(245, 158, 11, 0.25)';
    }
}

document.addEventListener('DOMContentLoaded', init);
