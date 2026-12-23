/**
 * frontend/app.js
 * Frontend logic for AI Phishing Email Detection System
 * Interacts with FastAPI backend endpoints: /api/predict, /api/health, /api/stats, /api/sample-emails, /api/login
 */

const API_BASE = window.location.origin;

let datasetChartInstance = null;
let sampleEmails = [];

// Initialize application on DOM load
document.addEventListener('DOMContentLoaded', () => {
    initAuth();
    initCharCounter();
    checkSystemHealth();

    // Poll health status periodically
    setInterval(checkSystemHealth, 30000);
});

// Authentication & Page View Management
function initAuth() {
    const loginView = document.getElementById('login-view');
    const appView = document.getElementById('app-view');
    const savedUser = localStorage.getItem('phishguard_user');

    if (savedUser) {
        try {
            const user = JSON.parse(savedUser);
            if (loginView) loginView.classList.add('hidden');
            if (appView) appView.classList.remove('hidden');
            renderUserProfile(user);
            loadSampleEmails();
            fetchModelStats();
            return;
        } catch (e) {
            localStorage.removeItem('phishguard_user');
        }
    }

    // Default: Show dedicated login page, hide dashboard
    if (loginView) loginView.classList.remove('hidden');
    if (appView) appView.classList.add('hidden');
    renderUserProfile(null);
}

function renderUserProfile(user) {
    const section = document.getElementById('user-profile-section');
    if (!section) return;

    if (user) {
        section.innerHTML = `
            <div class="flex items-center space-x-2 text-xs">
                <span class="w-6 h-6 rounded bg-slate-800 border border-slate-700 flex items-center justify-center font-medium text-slate-300 text-[11px] font-mono">
                    ${(user.username || 'A')[0].toUpperCase()}
                </span>
                <span class="text-slate-200 font-medium">${user.name || user.username}</span>
                <span class="text-slate-600">|</span>
                <button onclick="logout()" class="text-slate-400 hover:text-slate-200 transition text-xs">
                    Sign out
                </button>
            </div>
        `;
    } else {
        section.innerHTML = '';
    }
}

async function handleLoginSubmit(event) {
    if (event) event.preventDefault();
    const usernameInput = document.getElementById('login-username');
    const passwordInput = document.getElementById('login-password');
    const errBox = document.getElementById('login-error-msg');
    const submitBtn = document.getElementById('login-submit-btn');

    const username = usernameInput ? usernameInput.value.trim() : '';
    const password = passwordInput ? passwordInput.value.trim() : '';

    if (!username || !password) {
        if (errBox) {
            errBox.textContent = 'Please enter both username and password.';
            errBox.classList.remove('hidden');
        }
        return;
    }

    if (errBox) errBox.classList.add('hidden');
    if (submitBtn) submitBtn.disabled = true;

    try {
        const res = await fetch(`${API_BASE}/api/login`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ username, password })
        });

        if (!res.ok) {
            const errData = await res.json().catch(() => ({}));
            throw new Error(errData.detail || 'Authentication failed');
        }

        const data = await res.json();
        localStorage.setItem('phishguard_token', data.token);
        localStorage.setItem('phishguard_user', JSON.stringify(data.user));

        // Switch to dashboard view
        const loginView = document.getElementById('login-view');
        const appView = document.getElementById('app-view');
        if (loginView) loginView.classList.add('hidden');
        if (appView) appView.classList.remove('hidden');

        renderUserProfile(data.user);
        loadSampleEmails();
        fetchModelStats();
        checkSystemHealth();
    } catch (err) {
        if (errBox) {
            errBox.textContent = err.message || 'Authentication failed';
            errBox.classList.remove('hidden');
        }
    } finally {
        if (submitBtn) submitBtn.disabled = false;
    }
}

function quickDemoLogin() {
    const usernameInput = document.getElementById('login-username');
    const passwordInput = document.getElementById('login-password');
    if (usernameInput) usernameInput.value = 'admin';
    if (passwordInput) passwordInput.value = 'admin123';
    handleLoginSubmit(null);
}

function logout() {
    localStorage.removeItem('phishguard_token');
    localStorage.removeItem('phishguard_user');

    const loginView = document.getElementById('login-view');
    const appView = document.getElementById('app-view');
    if (loginView) loginView.classList.remove('hidden');
    if (appView) appView.classList.add('hidden');

    renderUserProfile(null);
}

// Character counter for email body
function initCharCounter() {
    const bodyInput = document.getElementById('email-body');
    const counter = document.getElementById('char-counter');
    if (bodyInput && counter) {
        bodyInput.addEventListener('input', () => {
            counter.textContent = `${bodyInput.value.length} characters`;
        });
    }
}

// Tab Switching
function switchTab(tabId) {
    const tabs = ['inspector', 'insights', 'docs'];
    tabs.forEach(t => {
        const section = document.getElementById(`tab-${t}`);
        const btn = document.getElementById(`tab-${t}-btn`);
        if (section && btn) {
            if (t === tabId) {
                section.classList.remove('hidden');
                btn.className = 'px-3 py-1 rounded text-xs font-medium transition text-white bg-slate-800 shadow-sm';
            } else {
                section.classList.add('hidden');
                btn.className = 'px-3 py-1 rounded text-xs font-medium transition text-slate-400 hover:text-slate-200';
            }
        }
    });

    if (tabId === 'insights') {
        fetchModelStats();
    }
}

// Check Backend & Model Health
async function checkSystemHealth() {
    const beacon = document.getElementById('status-beacon');
    const statusText = document.getElementById('status-text');
    const deviceName = document.getElementById('device-name');

    try {
        const res = await fetch(`${API_BASE}/api/health`);
        if (!res.ok) throw new Error('Health check failed');
        const data = await res.json();

        if (beacon && statusText) {
            if (data.model_loaded) {
                beacon.className = 'w-2 h-2 rounded-full bg-emerald-500';
                statusText.textContent = 'BERT Ready';
                statusText.className = 'text-emerald-400 font-medium';
            } else {
                beacon.className = 'w-2 h-2 rounded-full bg-amber-500';
                statusText.textContent = 'Untrained';
                statusText.className = 'text-amber-400 font-medium';
            }
        }

        if (deviceName && data.model_device) {
            deviceName.textContent = data.model_device.toUpperCase();
        }
    } catch (err) {
        if (beacon && statusText) {
            beacon.className = 'w-2 h-2 rounded-full bg-rose-500';
            statusText.textContent = 'Offline';
            statusText.className = 'text-rose-400 font-medium';
        }
    }
}

// Load Sample Emails (AI-generated HR sample removed)
async function loadSampleEmails() {
    const container = document.getElementById('sample-buttons-container');
    if (!container) return;

    try {
        const res = await fetch(`${API_BASE}/api/sample-emails`);
        if (res.ok) {
            const rawSamples = await res.json();
            // Strictly exclude any AI HR samples
            sampleEmails = rawSamples.filter(s => 
                !s.id.toLowerCase().includes('ai') && 
                !s.title.toLowerCase().includes('ai-generated') &&
                !s.title.toLowerCase().includes('hr')
            );
        }
    } catch (e) {
        console.warn('Failed to fetch samples from API, using defaults:', e);
        sampleEmails = [
            {
                id: 'phish_credential',
                type: 'phishing',
                title: 'PayPal Alert',
                subject: 'URGENT: Suspicious Account Activity',
                body: 'Dear user,\nYour PayPal account has been restricted. Please verify your credentials at http://paypal.com.verify-account.xyz/login immediately or funds ($2,400) will be frozen.\nDownload statement: invoice.zip'
            },
            {
                id: 'phish_wire',
                type: 'phishing',
                title: 'Invoice / Wire Scam',
                subject: 'Overdue Invoice #INV-98231 - Immediate Wire Required',
                body: 'Attention Accounts Payable,\nPlease find attached invoice #INV-98231 ($14,850.00 USD). Wire funds immediately to updated coordinates detailed in invoice_98231.zip.\nDownload: http://secure-docs-cloud.click/download/invoice_98231.zip'
            },
            {
                id: 'legit_meeting',
                type: 'legitimate',
                title: 'Sprint Retro',
                subject: 'Sprint 42 Retrospective Notes',
                body: 'Hi team,\nThanks for attending today\'s sprint retrospective. You can find the summary notes and action items on our wiki: https://github.com/company/project/wiki/Sprint-42-Retro\nBest,\nSarah'
            },
            {
                id: 'legit_newsletter',
                type: 'legitimate',
                title: 'PSF Newsletter',
                subject: 'PSF Community Digest #184',
                body: 'Hello Pythonistas,\nWelcome to this month\'s PSF Community Digest! Highlights include Python 3.13 release candidate and PyCon US registration.\nWarm regards,\nThe PSF Team'
            }
        ];
    }

    container.innerHTML = '';
    sampleEmails.forEach((sample) => {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = sample.type === 'phishing'
            ? 'px-2.5 py-1 text-xs rounded border border-red-900/60 bg-red-950/30 text-red-300 hover:bg-red-950/60 transition'
            : 'px-2.5 py-1 text-xs rounded border border-slate-700 bg-slate-800/80 text-slate-300 hover:bg-slate-700 transition';
        
        // Clean display label
        const cleanTitle = sample.title.replace(/^(Suspicious:\s*|Legitimate:\s*)/i, '');
        btn.innerHTML = `${sample.type === 'phishing' ? '<span class="text-red-400 mr-1">&bull;</span>' : '<span class="text-emerald-400 mr-1">&bull;</span>'} ${cleanTitle}`;
        btn.onclick = () => fillSample(sample);
        container.appendChild(btn);
    });
}

function fillSample(sample) {
    const subjectInput = document.getElementById('email-subject');
    const bodyInput = document.getElementById('email-body');
    const counter = document.getElementById('char-counter');

    if (subjectInput) subjectInput.value = sample.subject || '';
    if (bodyInput) {
        bodyInput.value = sample.body || '';
        if (counter) counter.textContent = `${bodyInput.value.length} characters`;
    }
}

function clearInput() {
    const subjectInput = document.getElementById('email-subject');
    const bodyInput = document.getElementById('email-body');
    const counter = document.getElementById('char-counter');

    if (subjectInput) subjectInput.value = '';
    if (bodyInput) {
        bodyInput.value = '';
        if (counter) counter.textContent = '0 characters';
    }

    // Reset results views
    document.getElementById('results-placeholder').classList.remove('hidden');
    document.getElementById('results-loading').classList.add('hidden');
    document.getElementById('results-card').classList.add('hidden');
}

// Analyze Email with BERT
async function analyzeEmail() {
    const subjectInput = document.getElementById('email-subject');
    const bodyInput = document.getElementById('email-body');
    const scanBtn = document.getElementById('scan-btn');

    const subject = subjectInput ? subjectInput.value.trim() : '';
    const body = bodyInput ? bodyInput.value.trim() : '';

    if (!body) {
        const placeholder = document.getElementById('results-placeholder');
        let errorPanel = document.getElementById('analysis-error-panel');
        if (!errorPanel) {
            errorPanel = document.createElement('div');
            errorPanel.id = 'analysis-error-panel';
            errorPanel.className = 'enterprise-card border border-amber-800/70 bg-amber-950/20 p-4 rounded-lg mt-3';
            if (placeholder && placeholder.parentElement) {
                placeholder.parentElement.insertBefore(errorPanel, placeholder.nextSibling);
            }
        }
        errorPanel.innerHTML = '<h3 class="text-xs font-semibold text-amber-300 mb-1">Email content required</h3><p class="text-xs text-slate-300 leading-relaxed"></p>';
        errorPanel.querySelector('p').textContent = 'Paste the email body before starting the analysis.';
        errorPanel.classList.remove('hidden');
        if (bodyInput) {
            bodyInput.setAttribute('aria-invalid', 'true');
            bodyInput.focus();
        }
        return;
    }

    // Construct full email text (preserving subject if provided)
    const fullText = subject ? `Subject: ${subject}\n\n${body}` : body;

    const placeholder = document.getElementById('results-placeholder');
    const loading = document.getElementById('results-loading');
    const resultsCard = document.getElementById('results-card');
    const existingErrorPanel = document.getElementById('analysis-error-panel');
    if (existingErrorPanel) existingErrorPanel.classList.add('hidden');

    placeholder.classList.add('hidden');
    resultsCard.classList.add('hidden');
    loading.classList.remove('hidden');
    loading.classList.add('flex');
    scanBtn.disabled = true;

    try {
        const res = await fetch(`${API_BASE}/api/predict`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ email_text: fullText })
        });

        if (!res.ok) {
            const errData = await res.json().catch(() => ({}));
            throw new Error(errData.detail || `Server returned ${res.status}: ${res.statusText}`);
        }

        const data = await res.json();
        renderPredictionResults(data);
        const errorPanel = document.getElementById('analysis-error-panel');
        if (errorPanel) errorPanel.classList.add('hidden');

        loading.classList.add('hidden');
        loading.classList.remove('flex');
        resultsCard.classList.remove('hidden');
    } catch (err) {
        loading.classList.add('hidden');
        loading.classList.remove('flex');
        placeholder.classList.remove('hidden');
        let errorPanel = document.getElementById('analysis-error-panel');
        if (!errorPanel) {
            errorPanel = document.createElement('div');
            errorPanel.id = 'analysis-error-panel';
            errorPanel.className = 'enterprise-card border border-amber-800/70 bg-amber-950/20 p-4 rounded-lg mt-3';
            const resultsColumn = placeholder.parentElement;
            resultsColumn.insertBefore(errorPanel, loading);
        }
        errorPanel.innerHTML = '<h3 class="text-xs font-semibold text-amber-300 mb-1">Analysis unavailable</h3><p class="text-xs text-slate-300 leading-relaxed"></p>';
        const detail = /model artifacts missing|model file|fine-tuned model/i.test(err.message || '')
            ? 'The application is online, but the trained BERT model has not been installed in this deployment yet. Predictions will become available after the original model checkpoint is restored and converted for production.'
            : (err.message || 'The analysis request failed. Please try again.');
        errorPanel.querySelector('p').textContent = detail;
        errorPanel.classList.remove('hidden');
    } finally {
        scanBtn.disabled = false;
    }
}

// Render Results into UI
function renderPredictionResults(data) {
    const isPhishing = data.is_phishing;
    const banner = document.getElementById('verdict-banner');
    const iconContainer = document.getElementById('verdict-icon-container');
    const title = document.getElementById('verdict-title');
    const subtitle = document.getElementById('verdict-subtitle');
    const riskBadge = document.getElementById('risk-badge');

    // Verdict styling (Clean Enterprise colors)
    if (isPhishing) {
        banner.className = 'p-3.5 rounded-md flex items-center justify-between border border-red-900/60 bg-red-950/30 text-red-100';
        iconContainer.className = 'w-7 h-7 rounded bg-red-900/50 text-red-400 flex items-center justify-center';
        iconContainer.innerHTML = `<svg class="w-4 h-4 text-red-400" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z"/></svg>`;
        title.textContent = 'Phishing Detected';
        title.className = 'text-xs font-semibold text-red-200';
        subtitle.textContent = 'High probability of malicious intent';
        subtitle.className = 'text-[11px] text-red-400';

        riskBadge.textContent = `${data.risk_level || 'HIGH'} RISK`;
        riskBadge.className = 'px-2 py-0.5 rounded text-[10px] font-mono font-medium uppercase border border-red-800 bg-red-950/80 text-red-300';
    } else {
        banner.className = 'p-3.5 rounded-md flex items-center justify-between border border-emerald-900/60 bg-emerald-950/30 text-emerald-100';
        iconContainer.className = 'w-7 h-7 rounded bg-emerald-900/50 text-emerald-400 flex items-center justify-center';
        iconContainer.innerHTML = `<svg class="w-4 h-4 text-emerald-400" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9 12l2 2 4-4m5.618-4.016A11.955 11.955 0 0112 2.944a11.955 11.955 0 01-8.618 3.04A12.02 12.02 0 003 9c0 5.591 3.824 10.29 9 11.622 5.176-1.332 9-6.03 9-11.622 0-1.042-.133-2.052-.382-3.016z"/></svg>`;
        title.textContent = 'Legitimate Email';
        title.className = 'text-xs font-semibold text-emerald-200';
        subtitle.textContent = 'Standard communication patterns';
        subtitle.className = 'text-[11px] text-emerald-400';

        riskBadge.textContent = `${data.risk_level || 'LOW'} RISK`;
        riskBadge.className = 'px-2 py-0.5 rounded text-[10px] font-mono font-medium uppercase border border-emerald-800 bg-emerald-950/80 text-emerald-300';
    }

    // Probability Bars
    const phishPct = (data.phishing_probability * 100).toFixed(1);
    const legitPct = (data.legitimate_probability * 100).toFixed(1);

    document.getElementById('phish-bar').style.width = `${phishPct}%`;
    document.getElementById('legit-bar').style.width = `${legitPct}%`;
    document.getElementById('prob-phish-val').textContent = `${phishPct}%`;
    document.getElementById('prob-legit-val').textContent = `${legitPct}%`;
    document.getElementById('confidence-pill').textContent = `Confidence: ${data.confidence_score}%`;

    // Neural explanation
    document.getElementById('analysis-explanation').textContent = data.explanation || 'BERT model processed email features.';

    // Warning Signs
    const warningList = document.getElementById('warning-signs-list');
    warningList.innerHTML = '';
    const warnings = data.warning_signs || [];
    if (warnings.length > 0) {
        warnings.forEach(w => {
            const p = document.createElement('div');
            p.className = 'flex items-start gap-1.5 text-[11px] text-amber-300';
            p.innerHTML = `<span class="text-amber-500 font-bold">&bull;</span><span>${w}</span>`;
            warningList.appendChild(p);
        });
    } else {
        const p = document.createElement('div');
        p.className = 'text-[11px] text-slate-500 italic';
        p.textContent = 'No critical warning indicators flagged in rule extraction.';
        warningList.appendChild(p);
    }

    // Extracted Indicators Badges
    const ind = data.risk_indicators || {};
    const indGrid = document.getElementById('indicators-grid');
    indGrid.innerHTML = '';

    const badges = [
        { label: 'URLs Found', val: ind.url_count || 0, alert: (ind.url_count || 0) > 0 },
        { label: 'Suspicious URLs', val: (ind.suspicious_url_flags || []).length, alert: (ind.suspicious_url_flags || []).length > 0 },
        { label: 'Urgent Language', val: ind.urgent_language_count || 0, alert: (ind.urgent_language_count || 0) > 0 },
        { label: 'Credential Asks', val: ind.credential_request_count || 0, alert: (ind.credential_request_count || 0) > 0 },
        { label: 'Financial Refs', val: ind.financial_reference_count || 0, alert: (ind.financial_reference_count || 0) > 0 },
        { label: 'Special Chars', val: ind.special_char_count || 0, alert: (ind.special_char_count || 0) > 20 }
    ];

    badges.forEach(b => {
        const div = document.createElement('div');
        div.className = b.alert
            ? 'p-2 rounded bg-slate-900 border border-amber-900/50'
            : 'p-2 rounded bg-[#0b1120] border border-slate-800';
        div.innerHTML = `
            <span class="text-[10px] text-slate-400 block">${b.label}</span>
            <span class="text-xs font-semibold ${b.alert ? 'text-amber-400' : 'text-slate-200'}">${b.val}</span>
        `;
        indGrid.appendChild(div);
    });

    const scoreBadge = document.getElementById('heuristic-score-badge');
    if (scoreBadge && ind.heuristic_score !== undefined) {
        scoreBadge.textContent = `Indicator Score: ${ind.heuristic_score}/100`;
    }
}

// Fetch Model Statistics & Update Dashboard
async function fetchModelStats() {
    try {
        const res = await fetch(`${API_BASE}/api/stats`);
        if (!res.ok) throw new Error('Failed to fetch stats');
        const data = await res.json();

        const evalMetrics = data.evaluation_metrics || {};
        const dsStats = data.dataset_statistics || {};
        const metricsNote = document.getElementById('metrics-source-note');
        if (metricsNote) {
            if (data.metrics_source === 'published-model-release' &&
                data.dataset_statistics_source === 'published-model-release') {
                metricsNote.textContent = 'Evaluation metrics belong to the currently deployed model release.';
                metricsNote.className = 'text-[10px] text-emerald-400 mt-1';
            } else if (data.metrics_source === 'bundled-fallback' ||
                       data.dataset_statistics_source === 'bundled-fallback') {
                metricsNote.textContent = 'Reference metrics from the bundled training snapshot; the current model release metrics are not yet published.';
                metricsNote.className = 'text-[10px] text-amber-400 mt-1';
            } else {
                metricsNote.textContent = 'Current model evaluation metrics are unavailable.';
                metricsNote.className = 'text-[10px] text-rose-400 mt-1';
            }
        }

        // Update Metric Cards
        updateMetric('metric-accuracy', evalMetrics.accuracy, '%');
        updateMetric('metric-recall', evalMetrics.recall, '%');
        updateMetric('metric-precision', evalMetrics.precision, '%');
        updateMetric('metric-f1', evalMetrics.f1_score, '%');
        updateMetric('metric-fpr', evalMetrics.false_positive_rate, '%');
        updateMetric('metric-fnr', evalMetrics.false_negative_rate, '%');

        // Update Confusion Matrix
        if (evalMetrics.confusion_matrix) {
            const cm = evalMetrics.confusion_matrix;
            document.getElementById('cm-tn').textContent = cm[0][0];
            document.getElementById('cm-fp').textContent = cm[0][1];
            document.getElementById('cm-fn').textContent = cm[1][0];
            document.getElementById('cm-tp').textContent = cm[1][1];

            const total = cm[0][0] + cm[0][1] + cm[1][0] + cm[1][1];
            document.getElementById('test-total-pill').textContent = `${total} test samples`;
        }

        // Update Dataset Counts
        const legitCount = dsStats.legitimate_emails || 0;
        const phishCount = dsStats.phishing_emails || 0;
        document.getElementById('dataset-legit-count').textContent = legitCount.toLocaleString();
        document.getElementById('dataset-phish-count').textContent = phishCount.toLocaleString();

        if (dsStats.dataset_source) {
            document.getElementById('dataset-source-pill').textContent = dsStats.dataset_source.replace(/^data\//, '');
        }

        // Update Chart
        renderDatasetChart(legitCount, phishCount);

        // Update Hyperparams if present
        if (evalMetrics.hyperparameters) {
            const hp = evalMetrics.hyperparameters;
            if (document.getElementById('hp-epochs')) document.getElementById('hp-epochs').textContent = hp.epochs;
            if (document.getElementById('hp-batch')) document.getElementById('hp-batch').textContent = hp.batch_size;
            if (document.getElementById('hp-lr')) document.getElementById('hp-lr').textContent = hp.learning_rate;
        }

    } catch (err) {
        console.error('Error fetching model stats:', err);
    }
}

function updateMetric(elementId, value, unit = '') {
    const el = document.getElementById(elementId);
    if (!el) return;
    if (value !== undefined && value !== null) {
        const num = typeof value === 'number' ? (value * 100).toFixed(1) : value;
        el.textContent = `${num}${unit}`;
    } else {
        el.textContent = '--';
    }
}

// Render Dataset Chart.js Doughnut (Enterprise Palette)
function renderDatasetChart(legitCount, phishCount) {
    const canvas = document.getElementById('datasetChart');
    if (!canvas) return;

    if (datasetChartInstance) {
        datasetChartInstance.destroy();
    }

    const total = legitCount + phishCount;
    if (total === 0) return;

    const ctx = canvas.getContext('2d');
    datasetChartInstance = new Chart(ctx, {
        type: 'doughnut',
        data: {
            labels: ['Legitimate', 'Phishing'],
            datasets: [{
                data: [legitCount, phishCount],
                backgroundColor: ['#10b981', '#ef4444'],
                borderColor: '#090d16',
                borderWidth: 2,
                hoverOffset: 4
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    position: 'bottom',
                    labels: {
                        color: '#94a3b8',
                        font: { family: 'Inter', size: 11 },
                        padding: 14,
                        boxWidth: 12
                    }
                },
                tooltip: {
                    callbacks: {
                        label: function (context) {
                            const val = context.raw;
                            const pct = ((val / total) * 100).toFixed(1);
                            return ` ${context.label}: ${val.toLocaleString()} (${pct}%)`;
                        }
                    }
                }
            },
            cutout: '72%'
        }
    });
}
