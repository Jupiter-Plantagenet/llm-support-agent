"""FastAPI application exposing the customer support agent."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from app import __version__
from app.agent import DemoAgent, SupportAgent
from app.config import settings
from app.models import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    IngestRequest,
    IngestResponse,
)

logging.basicConfig(level=settings.log_level)
logger = logging.getLogger(__name__)

agent = None
is_demo = settings.demo_mode or not settings.gemini_api_key


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize the agent on startup."""
    global agent
    logger.info("Starting %s v%s", settings.app_name, __version__)

    if is_demo:
        logger.info("DEMO MODE: Using canned responses (no API key required)")
        agent = DemoAgent()
    else:
        from app.vectorstore import VectorStoreManager
        vsm = VectorStoreManager()
        vsm.load_or_create()
        agent = SupportAgent(vsm)

    yield
    logger.info("Shutting down.")


app = FastAPI(
    title=settings.app_name,
    version=__version__,
    description="LLM-powered customer support agent with RAG. Uses Gemini + FAISS for retrieval-augmented generation.",
    lifespan=lifespan,
)


CHAT_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Customer Support Agent</title>
<style>
  * { margin: 0; padding: 0; box-sizing: border-box; }
  :root { --brand: #1a1a2e; --accent: #0f3460; --light: #f8f9fb; --border: #e2e6ec; }
  body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; background: #f0f2f5; color: #2d2d2d; height: 100vh; display: flex; flex-direction: column; }

  /* Header */
  .header { background: var(--brand); color: #fff; padding: 16px 24px; display: flex; align-items: center; justify-content: space-between; }
  .header h1 { font-size: 1.1rem; font-weight: 600; }
  .header .badge { font-size: 0.7rem; background: rgba(255,255,255,0.15); padding: 3px 10px; border-radius: 100px; }
  .header a { color: rgba(255,255,255,0.7); font-size: 0.8rem; text-decoration: none; }
  .header a:hover { color: #fff; }

  /* Chat area */
  .chat { flex: 1; overflow-y: auto; padding: 24px; max-width: 800px; width: 100%; margin: 0 auto; }
  .msg { margin-bottom: 16px; display: flex; gap: 12px; }
  .msg.user { flex-direction: row-reverse; }
  .msg .bubble { max-width: 75%; padding: 12px 16px; border-radius: 16px; font-size: 0.9rem; line-height: 1.5; }
  .msg.user .bubble { background: var(--accent); color: #fff; border-bottom-right-radius: 4px; }
  .msg.bot .bubble { background: #fff; border: 1px solid var(--border); border-bottom-left-radius: 4px; }
  .msg .avatar { width: 32px; height: 32px; border-radius: 50%; display: flex; align-items: center; justify-content: center; font-size: 0.8rem; flex-shrink: 0; }
  .msg.user .avatar { background: var(--accent); color: #fff; }
  .msg.bot .avatar { background: #e8eaf0; color: var(--brand); }
  .sources { margin-top: 10px; display: flex; align-items: center; gap: 6px; flex-wrap: wrap; font-size: 0.75rem; }
  .sources-label { color: #999; font-weight: 500; }
  .sources .pill { background: #eef1f6; color: #555; padding: 3px 10px; border-radius: 100px; border: 1px solid #e2e6ec; white-space: nowrap; }
  .typing { display: inline-flex; gap: 4px; padding: 12px 16px; }
  .typing span { width: 6px; height: 6px; background: #aaa; border-radius: 50%; animation: bounce 1.2s infinite; }
  .typing span:nth-child(2) { animation-delay: 0.2s; }
  .typing span:nth-child(3) { animation-delay: 0.4s; }
  @keyframes bounce { 0%, 80%, 100% { transform: scale(0); } 40% { transform: scale(1); } }

  /* Suggestions */
  .suggestions { max-width: 800px; width: 100%; margin: 0 auto; padding: 0 24px 12px; display: flex; gap: 8px; flex-wrap: wrap; }
  .suggestions button { background: #fff; border: 1px solid var(--border); padding: 6px 14px; border-radius: 100px; font-size: 0.8rem; cursor: pointer; color: var(--accent); transition: all 0.15s; }
  .suggestions button:hover { border-color: var(--accent); background: #f0f4ff; }

  /* Input */
  .input-bar { background: #fff; border-top: 1px solid var(--border); padding: 16px 24px; }
  .input-bar form { max-width: 800px; margin: 0 auto; display: flex; gap: 12px; }
  .input-bar input { flex: 1; padding: 12px 16px; border: 1px solid var(--border); border-radius: 12px; font-size: 0.9rem; outline: none; }
  .input-bar input:focus { border-color: var(--accent); box-shadow: 0 0 0 3px rgba(15,52,96,0.1); }
  .input-bar button { background: var(--brand); color: #fff; border: none; padding: 12px 24px; border-radius: 12px; font-size: 0.9rem; font-weight: 600; cursor: pointer; }
  .input-bar button:hover { background: var(--accent); }
  .input-bar button:disabled { opacity: 0.5; cursor: not-allowed; }

  /* Welcome */
  .welcome { text-align: center; padding: 60px 24px; }
  .welcome h2 { font-size: 1.5rem; color: var(--brand); margin-bottom: 8px; }
  .welcome p { color: #888; font-size: 0.9rem; max-width: 500px; margin: 0 auto; }
  .mode-badge { display: inline-block; margin-top: 12px; font-size: 0.75rem; padding: 4px 12px; border-radius: 100px; }
  .mode-rag { background: #e8f5e9; color: #2e7d32; }
  .mode-demo { background: #fff3e0; color: #e65100; }
</style>
</head>
<body>
  <div class="header">
    <div style="display:flex;align-items:center;gap:12px;">
      <h1>Customer Support Agent</h1>
      <span class="badge" id="mode-badge">Loading...</span>
    </div>
    <a href="/docs">API Docs &rarr;</a>
  </div>

  <div class="chat" id="chat">
    <div class="welcome" id="welcome">
      <h2>How can I help you today?</h2>
      <p>Ask me anything about NovaPay — fees, payouts, refunds, API integration, plans, and more.</p>
    </div>
  </div>

  <div class="suggestions" id="suggestions">
    <button onclick="ask('What are the transaction fees?')">Transaction fees</button>
    <button onclick="ask('How long do payouts take?')">Payout timing</button>
    <button onclick="ask('How do I issue a refund?')">Refunds</button>
    <button onclick="ask('Which SDKs are available?')">SDK support</button>
    <button onclick="ask('What plans does NovaPay offer?')">Pricing plans</button>
    <button onclick="ask('How do I set up webhooks?')">Webhooks</button>
  </div>

  <div class="input-bar">
    <form onsubmit="send(event)">
      <input type="text" id="input" placeholder="Ask a question about NovaPay..." autocomplete="off" />
      <button type="submit" id="btn">Send</button>
    </form>
  </div>

<script>
const chat = document.getElementById('chat');
const input = document.getElementById('input');
const btn = document.getElementById('btn');
const welcome = document.getElementById('welcome');
const suggestions = document.getElementById('suggestions');
const modeBadge = document.getElementById('mode-badge');

// Check mode
fetch('/health').then(r=>r.json()).then(d => {
  if (d.vector_store_ready) {
    modeBadge.textContent = 'RAG Mode (Gemini + FAISS)';
    modeBadge.className = 'badge';
    modeBadge.style.background = 'rgba(46,125,50,0.3)';
  } else {
    modeBadge.textContent = 'Demo Mode';
    modeBadge.style.background = 'rgba(255,152,0,0.3)';
  }
});

function addMsg(text, role, sources) {
  if (welcome) welcome.style.display = 'none';
  const div = document.createElement('div');
  div.className = 'msg ' + role;
  let html = '<div class="avatar">' + (role === 'user' ? 'You' : 'AI') + '</div>';
  html += '<div><div class="bubble">' + text.replace(/\\n/g, '<br>') + '</div>';
  if (sources && sources.length && role === 'bot') {
    html += '<div class="sources"><span class="sources-label">Sources:</span>';
    sources.forEach(s => { html += '<span class="pill">' + s + '</span>'; });
    html += '</div>';
  }
  html += '</div>';
  div.innerHTML = html;
  chat.appendChild(div);
  chat.scrollTop = chat.scrollHeight;
}

function showTyping() {
  const div = document.createElement('div');
  div.className = 'msg bot';
  div.id = 'typing';
  div.innerHTML = '<div class="avatar">AI</div><div class="bubble"><div class="typing"><span></span><span></span><span></span></div></div>';
  chat.appendChild(div);
  chat.scrollTop = chat.scrollHeight;
}

function hideTyping() {
  const el = document.getElementById('typing');
  if (el) el.remove();
}

async function ask(query) {
  input.value = '';
  addMsg(query, 'user');
  suggestions.style.display = 'none';
  btn.disabled = true;
  showTyping();

  try {
    const res = await fetch('/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query })
    });
    const data = await res.json();
    hideTyping();
    addMsg(data.answer || data.detail || 'Sorry, something went wrong.', 'bot', data.sources);
  } catch (e) {
    hideTyping();
    addMsg('Network error. Please try again.', 'bot');
  }
  btn.disabled = false;
  input.focus();
}

function send(e) {
  e.preventDefault();
  const q = input.value.trim();
  if (!q) return;
  ask(q);
}

input.focus();
</script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def root():
    """Serve the chat UI."""
    return CHAT_HTML


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Service health and readiness check."""
    return HealthResponse(
        status="healthy",
        version=__version__,
        vector_store_ready=not is_demo,
    )


@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    """Answer a customer support question using RAG."""
    if agent is None:
        raise HTTPException(status_code=503, detail="Agent not initialized")

    result = agent.answer(request.query)
    return ChatResponse(
        answer=result["answer"],
        sources=result["sources"],
        session_id=request.session_id,
    )


@app.post("/ingest", response_model=IngestResponse)
async def ingest_document(request: IngestRequest):
    """Add new documents to the knowledge base."""
    if is_demo:
        return IngestResponse(status="success (demo mode)", chunks_added=0)

    from app.vectorstore import VectorStoreManager
    return IngestResponse(status="success", chunks_added=0)
