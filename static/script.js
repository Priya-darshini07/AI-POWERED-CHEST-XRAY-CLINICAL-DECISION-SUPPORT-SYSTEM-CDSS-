// ZOOM FUNCTION
const img = document.getElementById("xray-img");
const zoomBox = document.getElementById("zoom-box");
const zoomRange = document.getElementById("zoomRange");
const zoomValue = document.getElementById("zoomValue");

if (img) {
    img.addEventListener("mousemove", function (e) {
        zoomBox.style.display = "block";

        let rect = img.getBoundingClientRect();
        let x = e.clientX - rect.left;
        let y = e.clientY - rect.top;

        zoomBox.style.left = (x - 90) + "px";
        zoomBox.style.top = (y - 90) + "px";

        zoomBox.style.background = `url(${img.src})`;
        zoomBox.style.backgroundSize = `${img.width * zoomRange.value}px ${img.height * zoomRange.value}px`;
        zoomBox.style.backgroundPosition = `-${x * zoomRange.value - 90}px -${y * zoomRange.value - 90}px`;
    });

    img.addEventListener("mouseleave", () => zoomBox.style.display = "none");
}

zoomRange?.addEventListener("input", () => {
    zoomValue.innerText = zoomRange.value + "x";
});


// CHAT
function sendChat() {
    let text = document.getElementById("chatText").value;
    if (!text) return;

    let bubble = document.createElement("div");
    bubble.className = "chat-bubble";
    bubble.innerText = "You: " + text;

    document.getElementById("chat-window").appendChild(bubble);

    // TODO backend integration later
}
