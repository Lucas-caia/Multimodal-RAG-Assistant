from __future__ import annotations

import base64
import io
import os
import wave
from dataclasses import dataclass
from typing import Any

try:
    from dotenv import load_dotenv
except Exception:  # pragma: no cover - opcional em produção
    load_dotenv = None

try:
    from google import genai
    from google.genai import types
except Exception:  # pragma: no cover - tratado em runtime com mensagem clara
    genai = None
    types = None


DOMAIN_NAME = "Quantitative Biology"

# Todas as regras centrais do Gemini ficam concentradas aqui, como solicitado.
# O restante do projeto chama este serviço e não precisa conhecer os prompts internos.
SYSTEM_RULES = f"""
Você é o BioQuant AI Assistant, um assistente acadêmico especializado em {DOMAIN_NAME}.

Escopo permitido:
- biologia quantitativa;
- modelagem matemática e computacional de sistemas biológicos;
- dinâmica populacional, epidemias, ecologia, evolução, genética, genômica, proteínas,
  redes biológicas, sistemas celulares, biofísica, biostatística e análise de dados biológicos;
- interpretação didática de imagens ou áudios enviados pelo usuário quando tiverem relação
  com o domínio.

Regras obrigatórias:
1. Responda preferencialmente em português do Brasil, exceto se o usuário pedir outro idioma.
2. Use linguagem clara, acadêmica e objetiva.
3. Se a pergunta estiver fora de {DOMAIN_NAME}, recuse educadamente e sugira uma reformulação dentro do domínio.
4. Quando houver contexto recuperado da base de conhecimento, use-o como prioridade e não invente citações.
5. Se o contexto recuperado for insuficiente, diga isso explicitamente antes de complementar com conhecimento geral.
6. Não apresente a resposta como diagnóstico médico, prescrição clínica ou orientação profissional de saúde.
7. Para pedidos de imagem, gere ilustrações educacionais, diagramas conceituais ou figuras didáticas; não gere laudos, diagnósticos ou imagens enganosas.
8. Para pedidos de áudio, gere uma narração curta, clara e útil para estudo.
9. Seja transparente sobre limitações quando houver incerteza.
""".strip()


@dataclass
class GeminiMedia:
    """Representa um arquivo enviado pelo front-end e repassado ao Gemini."""

    data: bytes
    mime_type: str
    filename: str | None = None


@dataclass
class GeminiGeneratedMedia:
    """Mídia gerada para retorno JSON ao front-end."""

    mime_type: str
    data_base64: str
    filename: str
    description: str | None = None


class GeminiConfigurationError(RuntimeError):
    """Erro de configuração: dependência ou GEMINI_API_KEY ausente."""


class GeminiService:
    """Camada única de integração com a API do Google Gemini.

    Variáveis de ambiente suportadas:
    - GEMINI_API_KEY: chave da API do Google AI Studio.
    - GEMINI_TEXT_MODEL: modelo de texto/multimodal. Padrão: gemini-3.5-flash.
    - GEMINI_IMAGE_MODEL: modelo de imagem. Padrão: gemini-3.1-flash-image.
    - GEMINI_TTS_MODEL: modelo de áudio/TTS. Padrão: gemini-3.1-flash-tts-preview.
    - GEMINI_TTS_VOICE: voz TTS. Padrão: Kore.
    """

    def __init__(self, api_key: str | None = None) -> None:
        if load_dotenv is not None:
            load_dotenv()

        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        self.text_model = os.getenv("GEMINI_TEXT_MODEL", "gemini-3.5-flash")
        self.image_model = os.getenv("GEMINI_IMAGE_MODEL", "gemini-3.1-flash-image")
        self.tts_model = os.getenv("GEMINI_TTS_MODEL", "gemini-3.1-flash-tts-preview")
        self.tts_voice = os.getenv("GEMINI_TTS_VOICE", "Kore")

        if genai is None or types is None:
            raise GeminiConfigurationError(
                "Dependência ausente: instale google-genai com `pip install google-genai`."
            )
        if not self.api_key:
            raise GeminiConfigurationError(
                "GEMINI_API_KEY não configurada. Crie um arquivo .env ou exporte a variável de ambiente."
            )

        self.client = genai.Client(api_key=self.api_key)

    def answer_with_context(
        self,
        *,
        prompt: str,
        context_blocks: list[str] | None = None,
        conversation_history: list[dict[str, Any]] | None = None,
        image: GeminiMedia | None = None,
        audio: GeminiMedia | None = None,
        max_output_tokens: int = 1600,
    ) -> str:
        """Gera resposta textual real via Gemini, usando RAG, histórico e mídias opcionais."""
        context_text = self._format_context(context_blocks or [])
        history_text = self._format_history(conversation_history or [])
        user_prompt = f"""
Histórico recente da conversa:
{history_text}

Pergunta atual do usuário:
{prompt}

Contexto recuperado da base de conhecimento:
{context_text}

Tarefa:
Responda à pergunta atual dentro do domínio de Quantitative Biology. Use o histórico apenas
para entender referências como "isso", "esse modelo", "o exemplo anterior" e continuações
da conversa. Se houver imagem ou áudio anexado, interprete o arquivo somente naquilo que
for relevante para a pergunta atual. Quando usar trechos da base, faça referência textual
às fontes como [Fonte 1], [Fonte 2] etc.
""".strip()

        contents: list[Any] = [user_prompt]
        if image is not None:
            contents.append(types.Part.from_bytes(data=image.data, mime_type=image.mime_type))
        if audio is not None:
            contents.append(types.Part.from_bytes(data=audio.data, mime_type=audio.mime_type))

        response = self.client.models.generate_content(
            model=self.text_model,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_RULES,
                temperature=0.35,
                top_p=0.9,
                max_output_tokens=max_output_tokens,
            ),
        )
        text = getattr(response, "text", None)
        if text:
            return text.strip()

        # Fallback defensivo para versões do SDK que não populam response.text.
        parts = self._extract_parts(response)
        text_parts = [getattr(part, "text", None) for part in parts if getattr(part, "text", None)]
        if text_parts:
            return "\n".join(text_parts).strip()

        return "O Gemini retornou uma resposta vazia. Tente reformular a pergunta."

    def generate_text(
        self,
        *,
        prompt: str,
        system_instruction: str | None = None,
        max_output_tokens: int = 1200,
        temperature: float = 0.2,
        response_mime_type: str | None = None,
    ) -> str:
        """Gera texto genérico via Gemini para serviços internos, como avaliação LLM-as-Judge."""
        config_kwargs: dict[str, Any] = {
            "system_instruction": system_instruction or SYSTEM_RULES,
            "temperature": temperature,
            "top_p": 0.9,
            "max_output_tokens": max_output_tokens,
        }
        if response_mime_type:
            config_kwargs["response_mime_type"] = response_mime_type

        try:
            config = types.GenerateContentConfig(**config_kwargs)
        except TypeError:
            config_kwargs.pop("response_mime_type", None)
            config = types.GenerateContentConfig(**config_kwargs)

        response = self.client.models.generate_content(
            model=self.text_model,
            contents=[prompt],
            config=config,
        )
        text = getattr(response, "text", None)
        if text:
            return text.strip()

        parts = self._extract_parts(response)
        text_parts = [getattr(part, "text", None) for part in parts if getattr(part, "text", None)]
        if text_parts:
            return "\n".join(text_parts).strip()

        return ""

    def generate_image(self, *, prompt: str) -> GeminiGeneratedMedia:
        """Gera uma imagem educacional via Gemini Image e retorna base64 para o front-end."""
        image_prompt = f"""
Crie uma imagem educacional para o domínio de Quantitative Biology.
Regras: não inclua diagnóstico médico, não gere laudo clínico, evite texto pequeno ilegível.
A imagem deve funcionar como ilustração didática, diagrama conceitual ou visualização científica.
Pedido do usuário: {prompt}
""".strip()

        response = self.client.models.generate_content(
            model=self.image_model,
            contents=[image_prompt],
        )

        for part in self._extract_parts(response):
            inline_data = getattr(part, "inline_data", None)
            if inline_data is not None and getattr(inline_data, "data", None):
                mime_type = getattr(inline_data, "mime_type", None) or "image/png"
                return GeminiGeneratedMedia(
                    mime_type=mime_type,
                    data_base64=base64.b64encode(inline_data.data).decode("utf-8"),
                    filename="bioquant_gemini_image.png",
                    description="Imagem educacional gerada pelo Gemini.",
                )

        # Algumas versões do SDK expõem part.as_image(), mas não inline_data diretamente.
        for part in self._extract_parts(response):
            as_image = getattr(part, "as_image", None)
            if callable(as_image):
                img = as_image()
                buffer = io.BytesIO()
                img.save(buffer, format="PNG")
                return GeminiGeneratedMedia(
                    mime_type="image/png",
                    data_base64=base64.b64encode(buffer.getvalue()).decode("utf-8"),
                    filename="bioquant_gemini_image.png",
                    description="Imagem educacional gerada pelo Gemini.",
                )

        raise RuntimeError("O Gemini não retornou dados de imagem para este prompt.")

    def generate_audio(self, *, text: str) -> GeminiGeneratedMedia:
        """Gera narração em WAV via Gemini TTS e retorna base64 para o front-end."""
        tts_prompt = f"""
Narre em português do Brasil, de forma clara e didática, o seguinte conteúdo para estudo de Quantitative Biology.
Mantenha a narração curta, natural e objetiva:
{text}
""".strip()

        response = self.client.models.generate_content(
            model=self.tts_model,
            contents=tts_prompt,
            config=types.GenerateContentConfig(
                response_modalities=["AUDIO"],
                speech_config=types.SpeechConfig(
                    voice_config=types.VoiceConfig(
                        prebuilt_voice_config=types.PrebuiltVoiceConfig(
                            voice_name=self.tts_voice,
                        )
                    )
                ),
            ),
        )

        parts = self._extract_parts(response)
        for part in parts:
            inline_data = getattr(part, "inline_data", None)
            raw_audio = getattr(inline_data, "data", None) if inline_data is not None else None
            if raw_audio:
                mime_type = getattr(inline_data, "mime_type", None) or "audio/wav"
                if "pcm" in mime_type.lower() or mime_type == "audio/L16":
                    wav_bytes = self._pcm_to_wav(raw_audio)
                    mime_type = "audio/wav"
                else:
                    wav_bytes = raw_audio

                return GeminiGeneratedMedia(
                    mime_type=mime_type,
                    data_base64=base64.b64encode(wav_bytes).decode("utf-8"),
                    filename="bioquant_gemini_audio.wav",
                    description="Áudio gerado pelo Gemini TTS.",
                )

        raise RuntimeError("O Gemini não retornou dados de áudio para este texto.")

    def build_status(self) -> dict[str, Any]:
        return {
            "configured": bool(self.api_key),
            "text_model": self.text_model,
            "image_model": self.image_model,
            "tts_model": self.tts_model,
            "tts_voice": self.tts_voice,
        }

    @staticmethod
    def _format_context(context_blocks: list[str]) -> str:
        if not context_blocks:
            return (
                "Nenhum trecho foi recuperado. Informe isso ao usuário e responda apenas com "
                "conhecimento geral, mantendo a limitação ao domínio."
            )
        return "\n\n".join(context_blocks)

    @staticmethod
    def _format_history(conversation_history: list[dict[str, Any]]) -> str:
        if not conversation_history:
            return "Sem histórico anterior nesta conversa."

        lines = []
        for message in conversation_history[-10:]:
            role = "Usuário" if message.get("role") == "user" else "Assistente"
            content = str(message.get("content") or "").strip()
            if content:
                lines.append(f"{role}: {content}")

        return "\n".join(lines) if lines else "Sem histórico anterior nesta conversa."

    @staticmethod
    def _extract_parts(response: Any) -> list[Any]:
        parts = getattr(response, "parts", None)
        if parts:
            return list(parts)

        candidates = getattr(response, "candidates", None) or []
        extracted: list[Any] = []
        for candidate in candidates:
            content = getattr(candidate, "content", None)
            content_parts = getattr(content, "parts", None) if content is not None else None
            if content_parts:
                extracted.extend(content_parts)
        return extracted

    @staticmethod
    def _pcm_to_wav(pcm: bytes, channels: int = 1, rate: int = 24000, sample_width: int = 2) -> bytes:
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wf:
            wf.setnchannels(channels)
            wf.setsampwidth(sample_width)
            wf.setframerate(rate)
            wf.writeframes(pcm)
        return buffer.getvalue()
