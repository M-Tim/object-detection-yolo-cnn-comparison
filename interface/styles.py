THEME_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
  --primary: #2563eb;
  --primary-dark: #1d4ed8;
  --primary-light: #3b82f6;
  --success: #10b981;
  --success-dark: #059669;
  --warning: #f59e0b;
  --danger: #ef4444;
  --danger-dark: #dc2626;
  --bg-main: #0f172a;
  --bg-card: #1e293b;
  --bg-hover: #334155;
  --text-primary: #f1f5f9;
  --text-secondary: #94a3b8;
  --text-muted: #64748b;
  --border: #334155;
  --shadow: 0 20px 25px -5px rgba(0, 0, 0, 0.3), 0 10px 10px -5px rgba(0, 0, 0, 0.2);
  --shadow-lg: 0 25px 50px -12px rgba(0, 0, 0, 0.5);
}

* {
  transition: all 0.2s ease;
}

body {
  background: linear-gradient(135deg, #0f172a 0%, #1e293b 50%, #0f172a 100%);
  color: var(--text-primary);
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

.gradio-container {
  background: transparent !important;
  max-width: 1800px !important;
}

/* Header Styling */
.hero {
  background: linear-gradient(135deg, var(--bg-card) 0%, #2d3748 100%);
  border: 1px solid var(--border);
  border-radius: 24px;
  padding: 32px 40px;
  box-shadow: var(--shadow-lg);
  margin-bottom: 28px;
  position: relative;
  overflow: hidden;
}

.hero::before {
  content: '';
  position: absolute;
  top: 0;
  left: 0;
  right: 0;
  height: 4px;
  background: linear-gradient(90deg, var(--primary), var(--primary-light), var(--success));
}

.hero-title h1 {
  font-size: 2.5rem;
  font-weight: 700;
  margin: 0 0 12px;
  color: var(--text-primary);
}

.hero-sub p {
  margin: 0;
  color: var(--text-secondary);
  font-size: 1.1rem;
  font-weight: 500;
}

/* Status Badge */
.status-container {
  display: flex;
  flex-direction: column;
  gap: 12px;
  align-items: flex-end;
}

.status-pill {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  background: rgba(37, 99, 235, 0.15);
  color: var(--primary-light);
  padding: 12px 20px;
  border-radius: 999px;
  font-weight: 600;
  font-size: 0.95rem;
  border: 1px solid rgba(37, 99, 235, 0.3);
  backdrop-filter: blur(10px);
}

.status-pill::before {
  content: '';
  width: 8px;
  height: 8px;
  background: var(--primary-light);
  border-radius: 50%;
  box-shadow: 0 0 10px var(--primary-light);
  animation: pulse 2s ease-in-out infinite;
}

@keyframes pulse {
  0%, 100% { opacity: 1; transform: scale(1); }
  50% { opacity: 0.6; transform: scale(0.9); }
}

/* Card Styling */
.card {
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: 20px;
  padding: 24px;
  box-shadow: var(--shadow);
  display: flex;
  flex-direction: column;
  gap: 16px;
  height: 100%;
}

.card:hover {
  border-color: rgba(37, 99, 235, 0.4);
  box-shadow: var(--shadow-lg);
}

.card h3 {
  margin: 0 0 8px;
  font-size: 1.5rem;
  font-weight: 700;
  color: var(--text-primary);
}

.muted {
  color: var(--text-secondary);
  font-size: 0.95rem;
  line-height: 1.6;
}

/* Camera Section */
.camera-card {
  min-height: 760px;
}

.image-row {
  flex: 1;
  gap: 18px;
  flex-direction: column;
}

.image-row .gr-image {
  background: #111827;
  border-radius: 16px;
  border: 1px solid var(--border);
  overflow: hidden;
}

.image-row .gr-image img {
  object-fit: cover;
}

.meta {
  color: var(--text-secondary);
  font-weight: 600;
  font-size: 0.9rem;
  margin-top: 12px;
  padding: 12px 16px;
  background: rgba(30, 41, 59, 0.5);
  border-radius: 10px;
  border: 1px solid var(--border);
}

/* Buttons */
.button-row {
  gap: 12px;
}

.gr-button {
  border-radius: 12px !important;
  font-weight: 600 !important;
}

.gr-button > button {
  width: 100%;
  padding: 12px 14px !important;
  border-radius: 12px !important;
  border: 1px solid rgba(148, 163, 184, 0.3) !important;
  background: var(--bg-hover) !important;
  color: var(--text-primary) !important;
}

.gr-button-primary > button {
  background: var(--primary) !important;
  border-color: transparent !important;
}

.gr-button-primary > button:hover {
  background: var(--primary-dark) !important;
}

/* Action Sections */
.actions-section {
  display: grid;
  gap: 18px;
}

.action-category {
  padding: 16px;
  border-radius: 16px;
  background: rgba(15, 23, 42, 0.6);
  border: 1px solid var(--border);
}

.action-category h4 {
  margin: 0 0 12px;
  font-size: 0.85rem;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--text-secondary);
  font-weight: 600;
}

/* Console Styling */
.console-section {
  margin-top: auto;
  padding-top: 16px;
  border-top: 1px solid var(--border);
}

.console textarea {
  font-family: 'JetBrains Mono', 'Courier New', monospace !important;
  font-size: 0.875rem !important;
  background: var(--bg-main) !important;
  border: 1px solid var(--border) !important;
  border-radius: 12px !important;
  color: var(--success) !important;
  padding: 16px !important;
  line-height: 1.6 !important;
}

.console textarea:focus {
  border-color: rgba(16, 185, 129, 0.5) !important;
  box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.1) !important;
}

/* Info Badge */
.info-badge {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  background: rgba(16, 185, 129, 0.15);
  color: var(--success);
  padding: 6px 12px;
  border-radius: 8px;
  font-size: 0.85rem;
  font-weight: 600;
  border: 1px solid rgba(16, 185, 129, 0.3);
}

/* Scrollbar */
::-webkit-scrollbar {
  width: 10px;
  height: 10px;
}

::-webkit-scrollbar-track {
  background: var(--bg-main);
  border-radius: 10px;
}

::-webkit-scrollbar-thumb {
  background: var(--bg-hover);
  border-radius: 10px;
  border: 2px solid var(--bg-main);
}

::-webkit-scrollbar-thumb:hover {
  background: #475569;
}

/* Responsive */
@media (max-width: 1024px) {
  .hero-title h1 {
    font-size: 2rem;
  }

  .card {
    padding: 20px;
  }
}
"""
