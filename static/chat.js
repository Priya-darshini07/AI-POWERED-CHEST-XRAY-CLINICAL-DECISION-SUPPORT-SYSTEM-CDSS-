(function () {
  const form = document.getElementById('chat-form');
  const input = document.getElementById('chat-input');
  const messages = document.getElementById('chat-messages');
  const loading = document.getElementById('chat-loading');

  // Safety check
  if (!form || !input || !messages || !loading) {
    console.error("Chat UI elements not found. Check IDs in HTML.");
    return;
  }

  // Helper to add a message bubble
  function addMessage(role, text) {
    const wrap = document.createElement('div');
    wrap.className = 'flex items-start gap-3 ' + (role === 'user' ? 'justify-end' : '');

    if (role === 'user') {
      const bubble = document.createElement('div');
      bubble.className = 'bg-blue-600 text-white rounded-lg px-3 py-2 max-w-[80%] shadow-sm';
      bubble.innerText = text;

      const avatar = document.createElement('div');
      avatar.className = 'w-8 h-8 rounded-full bg-gray-300 flex items-center justify-center text-gray-700 text-xs';
      avatar.innerText = 'Dr';

      wrap.appendChild(bubble);
      wrap.appendChild(avatar);
    } else {
      const avatar = document.createElement('div');
      avatar.className = 'w-8 h-8 rounded-full bg-blue-600 flex items-center justify-center text-white text-xs';
      avatar.innerText = 'AI';

      const bubble = document.createElement('div');
      bubble.className = 'bg-white border border-gray-200 rounded-lg px-3 py-2 max-w-[80%] shadow-sm text-gray-800';
      bubble.innerText = text;

      wrap.appendChild(avatar);
      wrap.appendChild(bubble);
    }

    messages.appendChild(wrap);
    messages.scrollTop = messages.scrollHeight;
  }

  async function sendMessage(e) {
    e.preventDefault();

    const question = input.value.trim();
    if (!question) return;

    addMessage('user', question);
    input.value = '';
    loading.classList.remove('hidden');

    try {
      // Get disease name from global variable set in report.html
      const disease = window.DISEASE_NAME || "unknown condition";

      const res = await fetch('/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ 
          message: question,
          disease: disease     // <-- send disease context
        })
      });

      if (!res.ok) {
        throw new Error("Server error: " + res.status);
      }

      const data = await res.json();
      loading.classList.add('hidden');

      if (!data || !data.response) {
        addMessage('assistant', '⚠️ Empty response from server.');
      } else {
        addMessage('assistant', data.response);
      }

    } catch (err) {
      loading.classList.add('hidden');
      console.error(err);
      addMessage('assistant', '⚠️ Error connecting to chatbot. Check if Ollama is running.');
    }
  }

  form.addEventListener('submit', sendMessage);
})();