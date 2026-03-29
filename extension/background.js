chrome.runtime.onMessage.addListener((request, sender, sendResponse) => {
    if (request.action === "check_ai_text") {
        fetch('http://localhost:8000/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ 
                text: request.text,
                text_type: request.text_type || "general" 
            })
        })
        .then(response => response.json())
        .then(data => sendResponse({ success: true, data: data }))
        .catch(error => sendResponse({ success: false, error: error.message }));

        return true; 
    }
});