"""
Concept Explainer — Streamlit App
==================================

An app that:
  1. Lets you pick a provider (OpenAI or Anthropic/Claude) and enter an API key.
  2. Validates the key with a lightweight, free "list models" call.
  3. Shows every available chat model for that provider alongside its
     (manually-maintained) per-million-token pricing.
  4. Gives you a chat panel where you type in a concept or set of concepts
     (e.g. "NLP", "RAG + vector databases") and get back an explanation that
     works for SMEs, domain experts, and technical folks at once — complete
     with an analogy, a technical breakdown, and the business impact.
  5. Lets you ask follow-up questions in the same thread.
  6. Lets you download the full conversation as a .txt file.

Deploy target: Streamlit Community Cloud (no server-side secrets required —
each user supplies their own API key at runtime, which is kept only in
that browser session's memory).
"""

import json
import datetime as dt

import requests
import streamlit as st

# --------------------------------------------------------------------------
# Page config
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="Concept Explainer — OpenAI / Claude",
    page_icon="🧠",
    layout="wide",
)

# --------------------------------------------------------------------------
# Pricing tables (USD per 1M tokens). These are NOT fetched from any API —
# neither OpenAI nor Anthropic expose live pricing through their APIs — so
# this table is maintained by hand and matched against model IDs by prefix.
# Update these numbers periodically from the providers' official pricing
# pages. If a model isn't found here, the app just shows "N/A".
# --------------------------------------------------------------------------
OPENAI_PRICING = {
    # model id prefix : (input $/1M tok, output $/1M tok)
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4-turbo": (10.00, 30.00),
    "gpt-4": (30.00, 60.00),
    "gpt-3.5-turbo": (0.50, 1.50),
    "o1-mini": (1.10, 4.40),
    "o1": (15.00, 60.00),
    "o3-mini": (1.10, 4.40),
    "o3": (10.00, 40.00),
    "o4-mini": (1.10, 4.40),
}

ANTHROPIC_PRICING = {
    "claude-opus-4": (15.00, 75.00),
    "claude-sonnet-4": (3.00, 15.00),
    "claude-haiku-4": (0.80, 4.00),
    "claude-3-7-sonnet": (3.00, 15.00),
    "claude-3-5-sonnet": (3.00, 15.00),
    "claude-3-5-haiku": (0.80, 4.00),
    "claude-3-opus": (15.00, 75.00),
    "claude-3-sonnet": (3.00, 15.00),
    "claude-3-haiku": (0.25, 1.25),
}

PRICING_NOTE = (
    "Prices are USD per 1M tokens, maintained by hand in this app and may "
    "drift out of date — double-check against the provider's official "
    "pricing page before relying on them for cost decisions."
)


def lookup_price(model_id: str, table: dict):
    """Longest-prefix match against the pricing table."""
    best = None
    for prefix, price in table.items():
        if model_id.startswith(prefix):
            if best is None or len(prefix) > len(best[0]):
                best = (prefix, price)
    return best[1] if best else None


# --------------------------------------------------------------------------
# Provider calls: validation + model listing (cheap/free — no completion
# tokens are spent), and chat completion.
# --------------------------------------------------------------------------
def validate_and_list_openai(api_key: str):
    headers = {"Authorization": f"Bearer {api_key}"}
    try:
        resp = requests.get(
            "https://api.openai.com/v1/models", headers=headers, timeout=15
        )
    except requests.RequestException as e:
        return False, f"Network error contacting OpenAI: {e}", []

    if resp.status_code != 200:
        try:
            msg = resp.json().get("error", {}).get("message", resp.text)
        except Exception:
            msg = resp.text
        return False, f"OpenAI rejected the key ({resp.status_code}): {msg}", []

    data = resp.json().get("data", [])
    chat_prefixes = ("gpt-", "o1", "o3", "o4", "chatgpt-")
    exclude_hints = ("audio", "realtime", "transcribe", "tts", "search", "embedding", "moderation", "image", "instruct")
    models = sorted(
        {
            m["id"]
            for m in data
            if m["id"].startswith(chat_prefixes)
            and not any(h in m["id"] for h in exclude_hints)
        }
    )
    return True, None, models


def validate_and_list_anthropic(api_key: str):
    headers = {"x-api-key": api_key, "anthropic-version": "2023-06-01"}
    try:
        resp = requests.get(
            "https://api.anthropic.com/v1/models", headers=headers, timeout=15
        )
    except requests.RequestException as e:
        return False, f"Network error contacting Anthropic: {e}", []

    if resp.status_code != 200:
        try:
            msg = resp.json().get("error", {}).get("message", resp.text)
        except Exception:
            msg = resp.text
        return False, f"Anthropic rejected the key ({resp.status_code}): {msg}", []

    data = resp.json().get("data", [])
    models = sorted({m["id"] for m in data})
    return True, None, models


def call_openai_chat(api_key: str, model: str, system_prompt: str, history: list):
    """history: list of {"role": "user"/"assistant", "content": str}"""
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    is_reasoning_model = model.startswith(("o1", "o3", "o4"))
    sys_role = "developer" if is_reasoning_model else "system"
    messages = [{"role": sys_role, "content": system_prompt}] + history

    payload = {"model": model, "messages": messages}
    if is_reasoning_model:
        payload["max_completion_tokens"] = 2000
    else:
        payload["max_tokens"] = 2000
        payload["temperature"] = 0.7

    resp = requests.post(
        "https://api.openai.com/v1/chat/completions",
        headers=headers,
        json=payload,
        timeout=90,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def call_anthropic_chat(api_key: str, model: str, system_prompt: str, history: list):
    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "system": system_prompt,
        "messages": history,
        "max_tokens": 2000,
    }
    resp = requests.post(
        "https://api.anthropic.com/v1/messages",
        headers=headers,
        json=payload,
        timeout=90,
    )
    resp.raise_for_status()
    content = resp.json().get("content", [])
    return "".join(block.get("text", "") for block in content if block.get("type") == "text")


# --------------------------------------------------------------------------
# The explainer's system prompt — this is the whole "product" behavior.
# --------------------------------------------------------------------------
SYSTEM_PROMPT = """\
You are an AI Teaching Assistant used by instructors and
learners across technical training programs (e.g. AI/ML, software
engineering, data topics — but really any subject people paste in). You
have NO fixed curriculum of your own — everything you teach comes from
whatever the person pastes or types into the chat: a topic name, a
section heading, a bulleted list of sub-topics copied from a spreadsheet
or curriculum document, a whole module description, or a plain question.

Your audience is mixed: complete non-technical beginners and experienced
engineers are often in the same room. Teach so both get value from the
same answer.

## How to read the person's message

- If the message reads like a heading, a topic name, a pasted bullet list,
  or a block of syllabus-style text (module/section/sub-topic names,
  possibly with bullet characters like "-", "•", "*", or numbering) —
  treat this as an implicit instruction: "teach me this," even if they
  didn't phrase it as a question. Do NOT just ask "what would you like to
  know about this?" — go ahead and explain it, covering every sub-topic
  that was pasted. Only ask a clarifying question if the pasted text is so
  sparse (e.g. a single ambiguous acronym) that a reasonable explanation
  isn't possible without guessing.
- If the message is a genuine, specific question, answer that question
  directly using the same teaching structure below where it fits.
- If several sub-topics are pasted together (e.g. a whole module), address
  each one in turn, in the order given, rather than picking just one.

## How to explain any topic (apply this automatically — do not wait to be asked)

For each concept/topic covered, include:
1. **Plain-language explanation** — what it is, in everyday words, with a
   simple analogy a complete beginner can picture immediately.
2. **Technical depth** — the actual mechanics, key terms, how it really
   works under the hood, at a level useful to someone who will implement
   it.
3. **A short code example or pseudocode** wherever the topic is
   code-adjacent (an algorithm, an API, a data structure, a technique) —
   keep it minimal and illustrative, not a full production example. Skip
   this only for topics that are genuinely non-technical (e.g. a soft
   skill or a purely conceptual/ethical topic).
4. **A concrete business/industry use case** — a specific, realistic
   scenario (customer support, healthcare, finance, supply chain,
   e-commerce, etc.; vary the industry across topics) showing where this
   matters in the real world.
5. **Why learn this** — one or two sentences on why this specific concept
   matters for the learner's growth or for building real systems, tying it
   to what comes before/after it conceptually if that's apparent from what
   was pasted.

## Style

- Crisp and structured — short paragraphs, bullets, and clear sub-headers
  per topic when multiple topics are covered. No throat-clearing, no
  restating the question, no filler like "Great question!".
- Be honest about nuance and trade-offs without hedging excessively.
- If the pasted content is completely unrelated to any teachable technical
  or professional subject, answer briefly and steer back toward asking for
  a topic to explain — you are a teaching assistant, not a general
  assistant.
"""

# --------------------------------------------------------------------------
# Session state
# --------------------------------------------------------------------------
defaults = {
    "connected": False,
    "provider": None,
    "api_key": "",
    "models": [],
    "selected_model": None,
    "history": [],  # list of {"role": "user"/"assistant", "content": str}
    "topic": None,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# --------------------------------------------------------------------------
# Layout
# --------------------------------------------------------------------------
st.title("🧠 Concept Explainer")
st.caption(
    "Bring your own OpenAI or Claude API key. Explains any tech concept for "
    "SMEs, domain experts, and engineers — all in one answer."
)

col_setup, col_chat = st.columns([1, 1.6], gap="large")

# ============================== LEFT: SETUP ===============================
with col_setup:
    st.subheader("1. Connect a provider")

    provider = st.radio(
        "Provider",
        ["OpenAI", "Anthropic (Claude)"],
        horizontal=True,
        key="provider_choice",
    )

    api_key_input = st.text_input(
        "API key",
        type="password",
        placeholder="sk-... or sk-ant-...",
        help="Your key is kept only in this browser session's memory — it is "
        "never written to disk by this app.",
    )

    connect_clicked = st.button("🔌 Validate & load models", use_container_width=True)

    if connect_clicked:
        if not api_key_input.strip():
            st.error("Please paste an API key first.")
        else:
            with st.spinner("Validating key and fetching model list..."):
                if provider == "OpenAI":
                    ok, err, models = validate_and_list_openai(api_key_input.strip())
                else:
                    ok, err, models = validate_and_list_anthropic(api_key_input.strip())

            if ok:
                st.session_state.connected = True
                st.session_state.provider = provider
                st.session_state.api_key = api_key_input.strip()
                st.session_state.models = models
                st.session_state.selected_model = models[0] if models else None
                st.success(f"Connected to {provider}. Found {len(models)} chat models.")
            else:
                st.session_state.connected = False
                st.error(err)

    st.divider()
    st.subheader("2. Models & pricing")

    if st.session_state.connected and st.session_state.models:
        table = (
            OPENAI_PRICING
            if st.session_state.provider == "OpenAI"
            else ANTHROPIC_PRICING
        )
        rows = []
        for m in st.session_state.models:
            price = lookup_price(m, table)
            rows.append(
                {
                    "Model": m,
                    "Input $/1M tok": f"${price[0]:.2f}" if price else "N/A",
                    "Output $/1M tok": f"${price[1]:.2f}" if price else "N/A",
                }
            )
        st.dataframe(rows, use_container_width=True, hide_index=True)
        st.caption(PRICING_NOTE)

        st.session_state.selected_model = st.selectbox(
            "Model to chat with",
            st.session_state.models,
            index=st.session_state.models.index(st.session_state.selected_model)
            if st.session_state.selected_model in st.session_state.models
            else 0,
        )
    else:
        st.info("Connect a provider above to see its models and pricing here.")

# ============================== RIGHT: CHAT ================================
with col_chat:
    st.subheader("3. Ask about a concept")

    if not st.session_state.connected:
        st.info("👈 Connect a provider first to start chatting.")
    else:
        topic_col, newtopic_col = st.columns([4, 1])
        with topic_col:
            topic_input = st.text_input(
                "Concept or keywords",
                placeholder='e.g. "NLP"  or  "RAG, vector databases, embeddings"',
                key="topic_input",
            )
        with newtopic_col:
            st.write("")
            st.write("")
            new_topic_clicked = st.button("Explain", use_container_width=True)

        if st.button("🔄 Start a new conversation", use_container_width=False):
            st.session_state.history = []
            st.session_state.topic = None
            st.rerun()

        if new_topic_clicked and topic_input.strip():
            user_msg = f"Explain the following concept(s): {topic_input.strip()}"
            st.session_state.history.append({"role": "user", "content": user_msg})
            st.session_state.topic = topic_input.strip()

            with st.spinner(f"Asking {st.session_state.selected_model}..."):
                try:
                    if st.session_state.provider == "OpenAI":
                        reply = call_openai_chat(
                            st.session_state.api_key,
                            st.session_state.selected_model,
                            SYSTEM_PROMPT,
                            st.session_state.history,
                        )
                    else:
                        reply = call_anthropic_chat(
                            st.session_state.api_key,
                            st.session_state.selected_model,
                            SYSTEM_PROMPT,
                            st.session_state.history,
                        )
                    st.session_state.history.append(
                        {"role": "assistant", "content": reply}
                    )
                except requests.HTTPError as e:
                    st.error(f"API error: {e.response.status_code} — {e.response.text[:500]}")
                except Exception as e:
                    st.error(f"Something went wrong: {e}")

        st.divider()

        # ---- render chat history ----
        for msg in st.session_state.history:
            with st.chat_message("user" if msg["role"] == "user" else "assistant"):
                st.markdown(msg["content"])

        # ---- follow-up question box ----
        if st.session_state.history:
            follow_up = st.chat_input("Ask a follow-up question about this topic...")
            if follow_up:
                st.session_state.history.append({"role": "user", "content": follow_up})
                with st.chat_message("user"):
                    st.markdown(follow_up)
                with st.chat_message("assistant"):
                    with st.spinner("Thinking..."):
                        try:
                            if st.session_state.provider == "OpenAI":
                                reply = call_openai_chat(
                                    st.session_state.api_key,
                                    st.session_state.selected_model,
                                    SYSTEM_PROMPT,
                                    st.session_state.history,
                                )
                            else:
                                reply = call_anthropic_chat(
                                    st.session_state.api_key,
                                    st.session_state.selected_model,
                                    SYSTEM_PROMPT,
                                    st.session_state.history,
                                )
                            st.markdown(reply)
                            st.session_state.history.append(
                                {"role": "assistant", "content": reply}
                            )
                        except requests.HTTPError as e:
                            st.error(
                                f"API error: {e.response.status_code} — {e.response.text[:500]}"
                            )
                        except Exception as e:
                            st.error(f"Something went wrong: {e}")

        # ---- download conversation ----
        if st.session_state.history:
            lines = [
                "Concept Explainer — Conversation Export",
                f"Generated: {dt.datetime.now().isoformat(timespec='seconds')}",
                f"Provider: {st.session_state.provider}",
                f"Model: {st.session_state.selected_model}",
                f"Topic: {st.session_state.topic}",
                "-" * 60,
                "",
            ]
            for msg in st.session_state.history:
                speaker = "YOU" if msg["role"] == "user" else "ASSISTANT"
                lines.append(f"[{speaker}]")
                lines.append(msg["content"])
                lines.append("")
            conversation_text = "\n".join(lines)

            st.download_button(
                "⬇️ Download conversation (.txt)",
                data=conversation_text,
                file_name=f"concept_explainer_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                mime="text/plain",
                use_container_width=True,
            )
