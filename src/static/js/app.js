import { sendMultimodalPrompt } from "./api.js";
import {
  addMessage,
  autoResizeTextarea,
  describeUserPayload,
  renderResponseExtras,
  updateFileChip,
} from "./ui.js";
import { handleSystemButtonClick, loadSystemStatus } from "./status.js";

const chatLog = document.getElementById("chat-log");
const chatForm = document.getElementById("chat-form");
const promptInput = document.getElementById("prompt-input");
const sendButton = document.getElementById("send-button");

const toolsButton = document.getElementById("tools-button");
const toolPopover = document.getElementById("tool-popover");
const imageInput = document.getElementById("image-input");
const audioInput = document.getElementById("audio-input");
const imageButton = document.getElementById("image-button");
const audioButton = document.getElementById("audio-button");
const imageChip = document.getElementById("image-chip");
const audioChip = document.getElementById("audio-chip");

const generateImage = document.getElementById("generate-image");
const generateAudio = document.getElementById("generate-audio");
const systemButton = document.getElementById("system-button");

const SESSION_STORAGE_KEY = "bioquant-main-session-id";
const sessionId = getOrCreateSessionId();

promptInput.addEventListener("input", () => autoResizeTextarea(promptInput));

promptInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    chatForm.requestSubmit();
  }
});

toolsButton.addEventListener("click", (event) => {
  event.stopPropagation();
  toggleToolPopover();
});

document.addEventListener("click", (event) => {
  if (!toolPopover.hidden && !event.target.closest(".tool-menu")) {
    closeToolPopover();
  }
});

document.addEventListener("keydown", (event) => {
  if (event.key === "Escape") closeToolPopover();
});

imageButton.addEventListener("click", () => {
  imageInput.click();
  closeToolPopover();
});

audioButton.addEventListener("click", () => {
  audioInput.click();
  closeToolPopover();
});

imageInput.addEventListener("change", () => {
  updateFileChip(imageChip, imageInput.files[0], "Imagem");
});

audioInput.addEventListener("change", () => {
  updateFileChip(audioChip, audioInput.files[0], "Áudio");
});

imageChip.addEventListener("click", () => {
  imageInput.value = "";
  updateFileChip(imageChip, null, "Imagem");
});

audioChip.addEventListener("click", () => {
  audioInput.value = "";
  updateFileChip(audioChip, null, "Áudio");
});

chatForm.addEventListener("submit", async (event) => {
  event.preventDefault();

  const prompt = promptInput.value.trim();
  if (!prompt) return;

  const payloadDescription = describeUserPayload({
    imageFile: imageInput.files[0],
    audioFile: audioInput.files[0],
    generateImage: generateImage.checked,
    generateAudio: generateAudio.checked,
  });

  addMessage(chatLog, { role: "user", content: prompt + payloadDescription });
  const loading = addMessage(chatLog, { role: "assistant", content: "Consultando Gemini..." });

  sendButton.disabled = true;
  promptInput.value = "";
  autoResizeTextarea(promptInput);
  closeToolPopover();

  const formData = new FormData();
  formData.append("prompt", prompt);
  formData.append("top_k", "4");
  formData.append("session_id", sessionId);
  formData.append("generate_image", generateImage.checked ? "true" : "false");
  formData.append("generate_audio", generateAudio.checked ? "true" : "false");

  if (imageInput.files[0]) formData.append("image", imageInput.files[0]);
  if (audioInput.files[0]) formData.append("audio", audioInput.files[0]);

  try {
    const data = await sendMultimodalPrompt(formData);
    const isErrorMode = ["gemini_not_configured", "gemini_error", "invalid_request"].includes(data.mode);

    loading.contentNode.textContent = data.answer || "Resposta vazia.";
    loading.message.classList.toggle("message--error", isErrorMode);
    renderResponseExtras(loading.message, data);

    if (data.rag_error) {
      addMessage(chatLog, {
        role: "system",
        content: `RAG indisponível: ${data.rag_error}`,
      });
    }

    await loadSystemStatus({ probeDatabase: true, silent: true });
  } catch (error) {
    loading.contentNode.textContent = error.message || "Falha ao consultar a API.";
    loading.message.classList.add("message--error");
    await loadSystemStatus({ probeDatabase: true, silent: true });
  } finally {
    sendButton.disabled = false;
    promptInput.focus();
  }
});

systemButton.addEventListener("click", handleSystemButtonClick);

loadSystemStatus({ probeDatabase: true });
autoResizeTextarea(promptInput);

function toggleToolPopover() {
  const willOpen = toolPopover.hidden;
  toolPopover.hidden = !willOpen;
  toolsButton.setAttribute("aria-expanded", String(willOpen));
}

function closeToolPopover() {
  toolPopover.hidden = true;
  toolsButton.setAttribute("aria-expanded", "false");
}

function getOrCreateSessionId() {
  const existing = localStorage.getItem(SESSION_STORAGE_KEY);
  if (existing) return existing;

  const generated =
    window.crypto?.randomUUID?.() ||
    `session-${Date.now()}-${Math.random().toString(16).slice(2)}`;

  localStorage.setItem(SESSION_STORAGE_KEY, generated);
  return generated;
}
