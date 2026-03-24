/**
 * Vectorless RAG — Client-side Application
 * 
 * Handles PDF upload, chat interaction, tree visualization,
 * and context display for the reasoning-based RAG system.
 */

// ─── State ──────────────────────────────────────────────────────────────────

let currentDoc = null;
let isQuerying = false;

// ─── DOM Elements ───────────────────────────────────────────────────────────

const uploadZone = document.getElementById('uploadZone');
const fileInput = document.getElementById('fileInput');
const uploadProgress = document.getElementById('uploadProgress');
const progressFill = document.getElementById('progressFill');
const progressText = document.getElementById('progressText');
const docList = document.getElementById('docList');
const treeContainer = document.getElementById('treeContainer');
const chatMessages = document.getElementById('chatMessages');
const chatInput = document.getElementById('chatInput');
const sendBtn = document.getElementById('sendBtn');
const contextContainer = document.getElementById('contextContainer');
const refreshDocsBtn = document.getElementById('refreshDocsBtn');

// ─── File Upload ────────────────────────────────────────────────────────────

uploadZone.addEventListener('click', () => fileInput.click());

uploadZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadZone.classList.add('drag-over');
});

uploadZone.addEventListener('dragleave', () => {
    uploadZone.classList.remove('drag-over');
});

uploadZone.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadZone.classList.remove('drag-over');
    const files = e.dataTransfer.files;
    if (files.length > 0 && files[0].name.endsWith('.pdf')) {
        handleFileUpload(files[0]);
    }
});

fileInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) {
        handleFileUpload(e.target.files[0]);
    }
});

async function handleFileUpload(file) {
    if (!file.name.toLowerCase().endsWith('.pdf')) {
        alert('Please upload a PDF file.');
        return;
    }

    // Show progress
    uploadZone.style.display = 'none';
    uploadProgress.style.display = 'block';
    progressFill.style.width = '10%';
    progressText.textContent = 'Uploading document...';

    const formData = new FormData();
    formData.append('file', file);

    try {
        // Animate progress
        let progress = 10;
        const progressInterval = setInterval(() => {
            progress = Math.min(progress + Math.random() * 8, 90);
            progressFill.style.width = progress + '%';
            
            if (progress < 30) progressText.textContent = 'Uploading document...';
            else if (progress < 50) progressText.textContent = 'Extracting pages...';
            else if (progress < 70) progressText.textContent = 'Building tree index with LLM...';
            else progressText.textContent = 'Generating node summaries...';
        }, 2000);

        const response = await fetch('/api/index', {
            method: 'POST',
            body: formData,
        });

        clearInterval(progressInterval);

        if (!response.ok) {
            const err = await response.json();
            throw new Error(err.detail || 'Upload failed');
        }

        const result = await response.json();
        progressFill.style.width = '100%';
        progressText.textContent = `✅ Indexed: ${result.title} (${result.total_pages} pages, ${result.total_nodes} nodes)`;

        currentDoc = result.doc_name;

        // Reload documents and tree
        setTimeout(() => {
            uploadProgress.style.display = 'none';
            uploadZone.style.display = 'block';
            loadDocuments();
            loadTree(result.doc_name);
            clearWelcome();
        }, 2000);

    } catch (error) {
        progressFill.style.width = '100%';
        progressFill.style.background = 'linear-gradient(135deg, #f43f5e, #e11d48)';
        progressText.textContent = `❌ Error: ${error.message}`;
        setTimeout(() => {
            uploadProgress.style.display = 'none';
            uploadZone.style.display = 'block';
            progressFill.style.background = '';
        }, 3000);
    }
}

// ─── Document List ──────────────────────────────────────────────────────────

async function loadDocuments() {
    try {
        const response = await fetch('/api/documents');
        const data = await response.json();
        
        docList.innerHTML = '';
        
        if (data.documents.length === 0) {
            return;
        }

        data.documents.forEach(doc => {
            const item = document.createElement('div');
            item.className = `doc-item${doc.name === currentDoc ? ' active' : ''}`;
            item.innerHTML = `
                <span class="doc-icon">📄</span>
                <div class="doc-info">
                    <div class="doc-title">${doc.title || doc.name}</div>
                    <div class="doc-meta">${doc.total_pages || '?'} pages</div>
                </div>
            `;
            item.addEventListener('click', () => {
                currentDoc = doc.name;
                document.querySelectorAll('.doc-item').forEach(d => d.classList.remove('active'));
                item.classList.add('active');
                loadTree(doc.name);
            });
            docList.appendChild(item);
        });

        // Auto-select first doc if none selected
        if (!currentDoc && data.documents.length > 0) {
            currentDoc = data.documents[0].name;
            docList.querySelector('.doc-item')?.classList.add('active');
            loadTree(currentDoc);
        }
    } catch (error) {
        console.error('Failed to load documents:', error);
    }
}

refreshDocsBtn.addEventListener('click', loadDocuments);

// ─── Tree Visualization ─────────────────────────────────────────────────────

async function loadTree(docName) {
    try {
        const response = await fetch(`/api/tree/${docName}`);
        if (!response.ok) throw new Error('Failed to load tree');
        const tree = await response.json();
        renderTree(tree);
    } catch (error) {
        treeContainer.innerHTML = `<p class="tree-placeholder">Failed to load tree: ${error.message}</p>`;
    }
}

function renderTree(tree) {
    treeContainer.innerHTML = '';

    if (tree.description) {
        const descEl = document.createElement('div');
        descEl.className = 'context-section-summary';
        descEl.style.marginBottom = '12px';
        descEl.style.padding = '8px';
        descEl.style.fontSize = '0.72rem';
        descEl.textContent = tree.description;
        treeContainer.appendChild(descEl);
    }

    if (tree.nodes && tree.nodes.length > 0) {
        tree.nodes.forEach(node => {
            treeContainer.appendChild(createTreeNode(node));
        });
    } else {
        treeContainer.innerHTML = '<p class="tree-placeholder">No tree structure available</p>';
    }
}

function createTreeNode(node) {
    const container = document.createElement('div');
    container.className = 'tree-node';

    const hasChildren = node.children && node.children.length > 0;

    const header = document.createElement('div');
    header.className = 'tree-node-header';
    header.innerHTML = `
        <span class="tree-toggle${hasChildren ? ' expanded' : ''}">${hasChildren ? '▶' : '•'}</span>
        <span class="tree-node-title" title="${node.summary || node.title}">${node.title}</span>
        <span class="tree-node-pages">p${node.start_page}-${node.end_page}</span>
    `;

    container.appendChild(header);

    if (hasChildren) {
        const childrenContainer = document.createElement('div');
        childrenContainer.className = 'tree-children';
        node.children.forEach(child => {
            childrenContainer.appendChild(createTreeNode(child));
        });
        container.appendChild(childrenContainer);

        header.addEventListener('click', () => {
            const toggle = header.querySelector('.tree-toggle');
            const isExpanded = toggle.classList.contains('expanded');
            toggle.classList.toggle('expanded');
            childrenContainer.classList.toggle('collapsed');
        });
    }

    return container;
}

// ─── Chat ───────────────────────────────────────────────────────────────────

chatInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        sendMessage();
    }
});

chatInput.addEventListener('input', () => {
    // Auto-resize
    chatInput.style.height = 'auto';
    chatInput.style.height = Math.min(chatInput.scrollHeight, 120) + 'px';
});

sendBtn.addEventListener('click', sendMessage);

function clearWelcome() {
    const welcome = chatMessages.querySelector('.welcome-message');
    if (welcome) {
        welcome.style.opacity = '0';
        welcome.style.transform = 'translateY(-10px)';
        setTimeout(() => welcome.remove(), 300);
    }
}

async function sendMessage() {
    const question = chatInput.value.trim();
    if (!question || isQuerying) return;

    clearWelcome();
    isQuerying = true;
    sendBtn.disabled = true;

    // Add user message
    addMessage('user', question);
    chatInput.value = '';
    chatInput.style.height = 'auto';

    // Add thinking indicator
    const thinkingEl = addThinking();

    try {
        const response = await fetch('/api/query', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ question, doc_name: currentDoc }),
        });

        if (!response.ok) {
            const err = await response.json();
            throw new Error(err.detail || 'Query failed');
        }

        const result = await response.json();

        // Remove thinking
        thinkingEl.remove();

        // Add assistant message
        addMessage('assistant', result.answer);

        // Update context panel
        updateContextPanel(result);

    } catch (error) {
        thinkingEl.remove();
        addMessage('assistant', `⚠️ Error: ${error.message}`);
    }

    isQuerying = false;
    sendBtn.disabled = false;
    chatInput.focus();
}

function addMessage(role, content) {
    const msgDiv = document.createElement('div');
    msgDiv.className = `message ${role}`;

    const avatar = role === 'user' ? 'U' : '🧠';
    
    // Convert markdown-like content to HTML for assistant messages
    let htmlContent = content;
    if (role === 'assistant') {
        htmlContent = formatAnswer(content);
    }

    msgDiv.innerHTML = `
        <div class="message-avatar">${avatar}</div>
        <div class="message-content">${htmlContent}</div>
    `;

    chatMessages.appendChild(msgDiv);
    chatMessages.scrollTop = chatMessages.scrollHeight;
    return msgDiv;
}

function addThinking() {
    const el = document.createElement('div');
    el.className = 'message assistant';
    el.innerHTML = `
        <div class="message-avatar">🧠</div>
        <div class="thinking-indicator">
            <div class="thinking-dots">
                <span></span><span></span><span></span>
            </div>
            <span>Reasoning through document tree...</span>
        </div>
    `;
    chatMessages.appendChild(el);
    chatMessages.scrollTop = chatMessages.scrollHeight;
    return el;
}

function formatAnswer(text) {
    // Simple markdown-ish formatting
    return text
        .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
        .replace(/`(.*?)`/g, '<code>$1</code>')
        .replace(/\n\n/g, '</p><p>')
        .replace(/\n/g, '<br>')
        .replace(/^(.*)$/, '<p>$1</p>');
}

// ─── Context Panel ──────────────────────────────────────────────────────────

function updateContextPanel(result) {
    contextContainer.innerHTML = '';

    // References sections
    if (result.retrieved_sections && result.retrieved_sections.length > 0) {
        result.retrieved_sections.forEach((section, i) => {
            const sectionEl = document.createElement('div');
            sectionEl.className = 'context-section';
            sectionEl.innerHTML = `
                <div class="context-section-header">
                    <span class="context-section-title">${section.title}</span>
                    <span class="context-section-pages">p${section.pages}</span>
                </div>
                ${section.summary ? `<div class="context-section-summary">${section.summary}</div>` : ''}
                ${section.relevance_reasoning ? `
                    <div class="context-section-reasoning">
                        🧠 ${section.relevance_reasoning}
                    </div>
                ` : ''}
            `;
            contextContainer.appendChild(sectionEl);
        });
    }

    // Reasoning trace
    if (result.reasoning_trace) {
        const traceEl = document.createElement('div');
        traceEl.className = 'reasoning-trace';
        traceEl.innerHTML = `
            <h3>🔍 Retrieval Reasoning Trace</h3>
            <pre>${result.reasoning_trace}</pre>
        `;
        contextContainer.appendChild(traceEl);
    }
}

// ─── Initialize ─────────────────────────────────────────────────────────────

document.addEventListener('DOMContentLoaded', () => {
    loadDocuments();
    chatInput.focus();
});
