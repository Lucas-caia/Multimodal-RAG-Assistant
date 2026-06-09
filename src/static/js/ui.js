export function autoResizeTextarea(textarea) {
  textarea.style.height = "auto";
  textarea.style.height = `${Math.min(textarea.scrollHeight, 180)}px`;
}

export function addMessage(chatLog, { role, content, error = false }) {
  const message = document.createElement("article");
  message.className = `message message--${role}${error ? " message--error" : ""}`;

  const roleNode = document.createElement("div");
  roleNode.className = "message__role";
  roleNode.textContent = role === "user" ? "Você" : role === "system" ? "Sistema" : "BioQuant";

  const contentNode = document.createElement("div");
  contentNode.className = "message__content";
  contentNode.textContent = content;

  message.append(roleNode, contentNode);
  chatLog.appendChild(message);
  chatLog.scrollTop = chatLog.scrollHeight;

  return { message, contentNode };
}

export function updateFileChip(chip, file, label) {
  if (!file) {
    chip.hidden = true;
    chip.textContent = "";
    return;
  }

  chip.hidden = false;
  chip.textContent = `${label}: ${file.name} ×`;
  chip.title = "Clique para remover";
}

export function describeUserPayload({ imageFile, audioFile, generateImage, generateAudio }) {
  const details = [];
  if (imageFile) details.push(`imagem: ${imageFile.name}`);
  if (audioFile) details.push(`áudio: ${audioFile.name}`);
  if (generateImage) details.push("gerar imagem");
  if (generateAudio) details.push("gerar áudio");
  return details.length ? `\n\n${details.join(" · ")}` : "";
}

export function renderResponseExtras(message, data) {
  renderSources(message, data?.sources || []);
  renderMedia(message, data);
}

function renderSources(message, sources) {
  if (!sources.length) return;

  const stack = document.createElement("div");
  stack.className = "source-stack";

  sources.slice(0, 4).forEach((source, index) => {
    const card = document.createElement("section");
    card.className = "source-card";

    const title = document.createElement("strong");
    title.textContent = `Fonte ${index + 1}: ${source.title || "Documento recuperado"}`;

    const meta = document.createElement("small");
    meta.textContent = `doc_id: ${source.doc_id || "-"} · chunk: ${source.chunk_index ?? "-"}`;

    const preview = document.createElement("p");
    preview.textContent = source.text_preview || "Trecho recuperado sem prévia.";

    card.append(title, meta, preview);
    stack.appendChild(card);
  });

  message.appendChild(stack);
}

function renderMedia(message, data) {
  const stack = document.createElement("div");
  stack.className = "media-stack";
  let hasMedia = false;

  if (data?.generated_image?.data_base64) {
    const imageCard = document.createElement("section");
    imageCard.className = "media-card";

    const image = document.createElement("img");
    image.alt = data.generated_image.description || "Imagem gerada pelo Gemini";
    image.src = `data:${data.generated_image.mime_type};base64,${data.generated_image.data_base64}`;

    imageCard.appendChild(image);
    stack.appendChild(imageCard);
    hasMedia = true;
  }

  if (data?.generated_audio?.data_base64) {
    const audioCard = document.createElement("section");
    audioCard.className = "media-card";

    const audio = document.createElement("audio");
    audio.controls = true;
    audio.src = `data:${data.generated_audio.mime_type};base64,${data.generated_audio.data_base64}`;

    audioCard.appendChild(audio);
    stack.appendChild(audioCard);
    hasMedia = true;
  }

  if (hasMedia) message.appendChild(stack);
}
