const chatBox = document.getElementById("chat-box");

function appendMessage(sender, text) {
    const div = document.createElement("div");
    div.className = sender;
    div.innerText = text;
    chatBox.appendChild(div);
    chatBox.scrollTop = chatBox.scrollHeight;
}

// --------------------
// SEND TEXT MESSAGE
// --------------------
function sendMessage() {
    const input = document.getElementById("userInput");
    const message = input.value;

    if (message === "") return;

    appendMessage("user", "You: " + message);
    input.value = "";

    fetch("/chat", {
        method: "POST",
        headers: {
            "Content-Type": "application/json"
        },body: JSON.stringify({ message: message })

    })
    .then(res => res.json())
    .then(data => {
        appendMessage("bot", "Doctor: " + data.reply);
        speak(data.reply);
    });
}

// --------------------
// VOICE INPUT
// --------------------
function startVoice() {
    const recognition = new webkitSpeechRecognition();
    recognition.lang = "en-IN";

    recognition.onresult = function(event) {
        document.getElementById("userInput").value =
            event.results[0][0].transcript;
        sendMessage();
    };

    recognition.start();
}

// --------------------
// TEXT TO SPEECH
// --------------------
function speak(text) {
    const speech = new SpeechSynthesisUtterance(text);
    speech.lang = "en-IN";
    window.speechSynthesis.speak(speech);
}

// --------------------
// LOCATION ACCESS
// --------------------
function getLocation() {
    if (navigator.geolocation) {
        navigator.geolocation.getCurrentPosition(showPosition);
    } else {
        document.getElementById("location").innerText =
            "Geolocation not supported";
    }
}

function showPosition(position) {
    const lat = position.coords.latitude;
    const lon = position.coords.longitude;

    document.getElementById("location").innerHTML =
        `📍 Your Location: <br>
         <a href="https://www.google.com/maps/search/hospitals/@${lat},${lon},14z"
         target="_blank">Find Nearby Hospitals</a>`;
}
