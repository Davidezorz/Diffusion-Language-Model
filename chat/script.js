const chatBox = document.getElementById('chat-box');
const promptInput = document.getElementById('prompt-input');
const sendBtn = document.getElementById('send-btn');
const modeSelector = document.getElementById('mode-selector');

const diffusionSettings = document.getElementById('diffusion-settings');
const stepsSlider = document.getElementById('steps-slider');
const stepsLabel = document.getElementById('steps-label');

// UI Logic to show/hide the slider based on mode
modeSelector.addEventListener('change', (e) => {
    if (e.target.value === 'diffusion') {
        diffusionSettings.style.display = 'flex';
    } else {
        diffusionSettings.style.display = 'none';
    }
});

// Update the number label when the slider moves
stepsSlider.addEventListener('input', (e) => {
    stepsLabel.innerText = e.target.value;
});

let chatHistory = [];

async function sendMessage() {
    const text = promptInput.value.trim();
    if (!text) return;

    appendMessage(text, 'user-msg');
    chatHistory.push({ role: 'user', content: text });
    
    promptInput.value = '';
    sendBtn.disabled = true;

    const aiMessageDiv = appendMessage('', 'ai-msg cursor');
    const mode = modeSelector.value;
    const steps = parseInt(stepsSlider.value, 10);
    let aiFullResponse = ""; 

    try {
        const response = await fetch('http://127.0.0.1:8000/chat', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            // Include the diffusion steps in the payload!
            body: JSON.stringify({ 
                messages: chatHistory, 
                mode: mode, 
                max_tokens: 50,
                diffusion_steps: steps 
            })
        });

        if (!response.ok) throw new Error(`HTTP error! status: ${response.status}`);

        const reader = response.body.getReader();
        const decoder = new TextDecoder("utf-8");
        let buffer = "";

        while (true) {
            const { done, value } = await reader.read();
            if (done) break;

            buffer += decoder.decode(value, { stream: true });
            
            let boundary = buffer.indexOf('\n\n');
            while (boundary !== -1) {
                let chunk = buffer.slice(0, boundary);
                buffer = buffer.slice(boundary + 2);

                if (chunk.startsWith("data: ")) {
                    const dataStr = chunk.slice(6);
                    
                    try {
                        const data = JSON.parse(dataStr);
                        
                        if (data.action === 'append') {
                            aiMessageDiv.innerText += data.text;
                            aiFullResponse += data.text;
                        } else if (data.action === 'replace') {
                            aiMessageDiv.innerText = data.text;
                            aiFullResponse = data.text;
                        }
                        
                        chatBox.scrollTop = chatBox.scrollHeight;
                    } catch (e) {
                        console.error("Failed to parse JSON chunk:", dataStr, e);
                    }
                }
                boundary = buffer.indexOf('\n\n');
            }
        }
    } catch (error) {
        console.error("Stream failed:", error);
        aiMessageDiv.innerText += "\n[Connection error or stream closed]";
    } finally {
        if (aiFullResponse.trim() !== "") {
            chatHistory.push({ role: 'assistant', content: aiFullResponse });
        }
        
        aiMessageDiv.classList.remove('cursor');
        sendBtn.disabled = false;
    }
}

function appendMessage(text, className) {
    const div = document.createElement('div');
    div.className = `message ${className}`;
    div.innerText = text;
    chatBox.appendChild(div);
    chatBox.scrollTop = chatBox.scrollHeight;
    return div;
}

sendBtn.addEventListener('click', sendMessage);
promptInput.addEventListener('keypress', (e) => {
    if (e.key === 'Enter') sendMessage();
});

