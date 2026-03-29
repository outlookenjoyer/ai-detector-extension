let popupDiv = null;

document.addEventListener('mouseup', function(event) {
    if (popupDiv && popupDiv.contains(event.target)) return;

    let selectedText = window.getSelection().toString().trim();

    if (selectedText.length > 15) {
        showPopup(event.pageX, event.pageY, selectedText);
    } else {
        removePopup();
    }
});

function showPopup(x, y, text) {
    removePopup();
    popupDiv = document.createElement('div');
    popupDiv.className = 'ai-detector-popup';
    popupDiv.style.left = `${x + 10}px`;
    popupDiv.style.top = `${y + 10}px`;

    let select = document.createElement('select');
    select.className = 'ai-detector-select';
    select.id = 'text-type-selector';
    select.innerHTML = `
        <option value="general">Обычный текст</option>
        <option value="wiki">Википедия / Факты</option>
        <option value="scientific">Научный текст</option>
        <option value="creative">Творческий / Живой</option>
    `;

    let button = document.createElement('button');
    button.innerText = '🤖 Проверить';
    button.onclick = () => {
        const textType = select.value; 
        console.log("Выбранный тип:", textType);
        checkText(text, textType);
    };

    popupDiv.appendChild(select);
    popupDiv.appendChild(button);
    document.body.appendChild(popupDiv);
}

function removePopup() {
    if (popupDiv) {
        popupDiv.remove();
        popupDiv = null;
    }
}

function checkText(text, textType = 'general') {
    popupDiv.innerHTML = '<span class="loading">Анализ...</span>';

    chrome.runtime.sendMessage({ 
        action: "check_ai_text", 
        text: text, 
        text_type: textType 
    }, function(response) {
        if (response.success && response.data && response.data.tokens) {
            const data = response.data;
            const tokens = data.tokens;
            const scores = data.token_scores;

            let htmlContent = `<div style="margin-bottom: 10px; font-weight: bold; color: ${data.is_ai ? 'red' : 'green'};">
                ${data.is_ai ? '⚠️ Вероятно ИИ' : '✅ Человек'} (Score: ${data.score.toFixed(3)})
            </div>`;
            
            htmlContent += '<div style="line-height: 1.6; background: #f9f9f9; padding: 10px; border-radius: 5px; max-height: 300px; overflow-y: auto;">';
            
            tokens.forEach((token, i) => {
                const score = scores[i];
                
                let r = 255, g = 255, b = 255;
                
                if (score < 0.5) {
                    const intensity = score * 2;
                    g = Math.floor(255 * intensity);
                    b = Math.floor(255 * intensity);
                } else {
                    const intensity = (1 - score) * 2;
                    r = Math.floor(255 * intensity);
                    b = Math.floor(255 * intensity);
                }
                
                htmlContent += `<span style="background-color: rgb(${r}, ${g}, ${b}); padding: 2px 1px; border-radius: 2px;">${token}</span>`;
            });
            
            htmlContent += '</div>';

            popupDiv.style.width = '400px';
            popupDiv.innerHTML = htmlContent;
        } else {
            popupDiv.innerHTML = '<span style="color: red;">Ошибка данных</span>';
        }
    });
}