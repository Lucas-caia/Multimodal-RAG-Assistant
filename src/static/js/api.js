async function parseJsonResponse(response) {
  const text = await response.text();
  let data = null;

  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      data = { detail: text };
    }
  }

  if (!response.ok) {
    const detail = data?.detail || data?.message || `HTTP ${response.status}`;
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }

  return data ?? {};
}

export async function getSystemStatus() {
  const response = await fetch("/api/system/status", {
    headers: { Accept: "application/json" },
  });
  return parseJsonResponse(response);
}

export async function repairSystem() {
  const response = await fetch("/api/system/repair", {
    method: "POST",
    headers: { Accept: "application/json" },
  });
  return parseJsonResponse(response);
}

export async function probeVectorDatabase() {
  const params = new URLSearchParams({
    query: "quantitative biology",
    top_k: "1",
  });

  const response = await fetch(`/api/search?${params.toString()}`, {
    headers: { Accept: "application/json" },
  });
  return parseJsonResponse(response);
}

export async function sendMultimodalPrompt(formData) {
  const response = await fetch("/api/chat/multimodal", {
    method: "POST",
    body: formData,
  });
  return parseJsonResponse(response);
}
