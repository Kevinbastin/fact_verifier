/**
 * Fact-Verifier Frontend Application
 */

document.addEventListener('DOMContentLoaded', () => {
    // DOM Elements
    const form = document.getElementById('verify-form');
    const claimInput = document.getElementById('claim-input');
    const charCount = document.getElementById('char-count');
    const verifyBtn = document.getElementById('verify-btn');
    const loadingSection = document.getElementById('loading-section');
    const resultsSection = document.getElementById('results-section');
    const exampleChips = document.querySelectorAll('.chip');

    // Loading stage elements
    const stages = [
        document.getElementById('stage-1'),
        document.getElementById('stage-2'),
        document.getElementById('stage-3'),
        document.getElementById('stage-4'),
    ];

    // Character counter
    claimInput.addEventListener('input', () => {
        charCount.textContent = claimInput.value.length;
    });

    // Example chip click handlers
    exampleChips.forEach(chip => {
        chip.addEventListener('click', () => {
            claimInput.value = chip.dataset.claim;
            charCount.textContent = claimInput.value.length;
            claimInput.focus();
        });
    });

    // Form submission
    form.addEventListener('submit', async (e) => {
        e.preventDefault();

        const claim = claimInput.value.trim();
        if (!claim) return;

        await verifyClaim(claim);
    });

    /**
     * Verify a claim via the API
     */
    async function verifyClaim(claim) {
        // Show loading state
        showLoading();

        // Animate stages
        animateStages();

        try {
            const response = await fetch('/api/verify', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({ claim }),
            });

            if (!response.ok) {
                throw new Error(`HTTP error! status: ${response.status}`);
            }

            const report = await response.json();

            // Complete all stages
            stages.forEach(s => {
                s.classList.remove('active');
                s.classList.add('complete');
            });

            // Brief delay for effect
            await new Promise(r => setTimeout(r, 500));

            // Show results
            displayResults(report);

        } catch (error) {
            console.error('Verification failed:', error);
            hideLoading();
            alert('Verification failed. Please try again.');
        }
    }

    /**
     * Show loading state
     */
    function showLoading() {
        verifyBtn.disabled = true;
        resultsSection.classList.add('hidden');
        loadingSection.classList.remove('hidden');

        // Reset stages
        stages.forEach(s => {
            s.classList.remove('active', 'complete');
        });
    }

    /**
     * Hide loading state
     */
    function hideLoading() {
        verifyBtn.disabled = false;
        loadingSection.classList.add('hidden');
    }

    /**
     * Animate loading stages
     */
    function animateStages() {
        const delays = [0, 800, 1600, 2400];

        stages.forEach((stage, index) => {
            setTimeout(() => {
                // Mark previous as complete
                if (index > 0) {
                    stages[index - 1].classList.remove('active');
                    stages[index - 1].classList.add('complete');
                }
                stage.classList.add('active');
            }, delays[index]);
        });
    }

    /**
     * Display verification results
     */
    function displayResults(report) {
        hideLoading();
        resultsSection.classList.remove('hidden');

        // Update verdict badge
        const verdictBadge = document.getElementById('verdict-badge');
        const verdictText = document.getElementById('verdict-text');
        const verdictIcon = document.getElementById('verdict-icon');

        const verdictClass = report.verdict.toLowerCase();
        verdictBadge.className = `verdict-badge ${verdictClass}`;
        verdictText.textContent = report.verdict.replace('_', ' ');

        const icons = {
            'true': '✓',
            'false': '✗',
            'partially_true': '~',
            'uncertain': '?'
        };
        verdictIcon.textContent = icons[verdictClass] || '?';

        // Animate score gauge
        const scoreRing = document.getElementById('score-ring');
        const scoreNumber = document.getElementById('score-number');
        const circumference = 2 * Math.PI * 54;
        const offset = circumference - (report.truth_score / 100) * circumference;

        scoreRing.style.strokeDashoffset = offset;

        // Animate score number
        animateNumber(scoreNumber, 0, report.truth_score, 1000);

        // Update color based on score
        if (report.truth_score >= 75) {
            scoreRing.style.stroke = 'var(--success)';
        } else if (report.truth_score >= 40) {
            scoreRing.style.stroke = 'var(--warning)';
        } else {
            scoreRing.style.stroke = 'var(--error)';
        }

        // Update claim and summary
        document.getElementById('claim-text').textContent = `"${report.original_claim}"`;
        document.getElementById('summary-text').textContent = report.summary;

        // Update confidence bar
        const confidenceFill = document.getElementById('confidence-fill');
        const confidenceValue = document.getElementById('confidence-value');
        const confidencePercent = Math.round(report.confidence * 100);

        confidenceFill.style.width = `${confidencePercent}%`;
        confidenceValue.textContent = `${confidencePercent}%`;

        // Update key findings
        const findingsList = document.getElementById('findings-list');
        findingsList.innerHTML = '';

        if (report.key_findings && report.key_findings.length > 0) {
            report.key_findings.forEach(finding => {
                const li = document.createElement('li');
                li.textContent = finding;
                findingsList.appendChild(li);
            });
            document.getElementById('findings-card').classList.remove('hidden');
        } else {
            document.getElementById('findings-card').classList.add('hidden');
        }

        // Update source tabs
        const sourceTabs = document.getElementById('source-tabs');
        sourceTabs.innerHTML = '';

        const sources = new Set(report.evidence.map(e => e.source));
        sources.forEach(source => {
            const tab = document.createElement('button');
            tab.className = 'source-tab';
            tab.textContent = source.replace('_', ' ').replace(/\b\w/g, l => l.toUpperCase());
            tab.addEventListener('click', () => filterEvidence(source));
            sourceTabs.appendChild(tab);
        });

        // Add "All" tab
        const allTab = document.createElement('button');
        allTab.className = 'source-tab active';
        allTab.textContent = 'All Sources';
        allTab.addEventListener('click', () => filterEvidence(null));
        sourceTabs.prepend(allTab);

        // Display evidence
        displayEvidence(report.evidence, report.evidence_scores);

        // Display reasoning steps
        displayReasoningSteps(report.reasoning_steps);

        // Update meta info
        document.getElementById('sources-count').textContent = report.sources_queried.length;
        document.getElementById('evidence-count').textContent = report.evidence.length;
        document.getElementById('processing-time').textContent = `${report.processing_time_ms}ms`;

        // Scroll to results
        resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }

    /**
     * Display evidence items
     */
    function displayEvidence(evidence, scores) {
        const evidenceList = document.getElementById('evidence-list');
        evidenceList.innerHTML = '';

        // Create score map
        const scoreMap = {};
        scores.forEach(s => {
            scoreMap[s.evidence_id] = s;
        });

        evidence.forEach(item => {
            const score = scoreMap[item.id] || {};

            const div = document.createElement('div');
            div.className = 'evidence-item';
            div.dataset.source = item.source;

            const snippet = item.snippet.length > 300
                ? item.snippet.substring(0, 300) + '...'
                : item.snippet;

            div.innerHTML = `
                <div class="evidence-header">
                    <div class="evidence-title">
                        ${item.source_url
                    ? `<a href="${item.source_url}" target="_blank" rel="noopener">${escapeHtml(item.title)}</a>`
                    : escapeHtml(item.title)
                }
                    </div>
                    <span class="evidence-source">${item.source.replace('_', ' ')}</span>
                </div>
                <p class="evidence-snippet">${escapeHtml(snippet)}</p>
                ${score.support_score !== undefined ? `
                    <div class="evidence-score">
                        <span class="score-support">Support: ${(score.support_score * 100).toFixed(0)}%</span>
                        <span class="score-contradict">Contradiction: ${(score.contradiction_score * 100).toFixed(0)}%</span>
                    </div>
                ` : ''}
            `;

            evidenceList.appendChild(div);
        });

        // Store for filtering
        window.allEvidence = evidence;
        window.allScores = scores;
    }

    /**
     * Filter evidence by source
     */
    function filterEvidence(source) {
        const tabs = document.querySelectorAll('.source-tab');
        tabs.forEach(tab => tab.classList.remove('active'));
        event.target.classList.add('active');

        const items = document.querySelectorAll('.evidence-item');
        items.forEach(item => {
            if (source === null || item.dataset.source === source) {
                item.style.display = 'block';
            } else {
                item.style.display = 'none';
            }
        });
    }

    /**
     * Display reasoning steps
     */
    function displayReasoningSteps(steps) {
        const container = document.getElementById('reasoning-steps');
        container.innerHTML = '';

        steps.forEach(step => {
            const div = document.createElement('div');
            div.className = 'reasoning-step';

            div.innerHTML = `
                <div class="step-number">${step.step_number}</div>
                <div class="step-content">
                    <p class="step-description">${escapeHtml(step.description)}</p>
                    <p class="step-conclusion">${escapeHtml(step.conclusion)}</p>
                </div>
            `;

            container.appendChild(div);
        });
    }

    /**
     * Animate a number from start to end
     */
    function animateNumber(element, start, end, duration) {
        const startTime = performance.now();

        function update(currentTime) {
            const elapsed = currentTime - startTime;
            const progress = Math.min(elapsed / duration, 1);

            const current = Math.round(start + (end - start) * easeOutQuad(progress));
            element.textContent = current;

            if (progress < 1) {
                requestAnimationFrame(update);
            }
        }

        requestAnimationFrame(update);
    }

    /**
     * Easing function
     */
    function easeOutQuad(t) {
        return t * (2 - t);
    }

    /**
     * Escape HTML to prevent XSS
     */
    function escapeHtml(text) {
        const div = document.createElement('div');
        div.textContent = text;
        return div.innerHTML;
    }
});
