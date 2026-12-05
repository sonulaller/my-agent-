import os, io, re, json, time, uuid, base64, asyncio, datetime, requests, urllib.parse
import streamlit as st
from groq import Groq
import edge_tts
from PIL import Image
from dotenv import load_dotenv

load_dotenv()
BASE = os.path.dirname(os.path.abspath(__file__))
APP_NAME = "Mera AI Agent"
TEXT_MODEL = "openai/gpt-oss-120b"
VISION_MODEL = "qwen/qwen3.8-27b"
STT_MODEL = "whisper-large-v3-turbo"
MAX_FILE_CHARS = 6000
IMG_DIR = os.path.join(BASE, "saved_images")
FENCE = "`" * 3
FILE_TYPES = ["png", "jpg", "jpeg", "webp", "pdf", "docx", "txt", "md", "csv", "json",
              "py", "js", "html", "css", "java", "c", "cpp", "sql"]
IMAGE_HINT = "\n\n(User ne Create image mode chalu kiya hai. generate_image tool zaroor use karo.)"
HISTORY_FILE = os.path.join(BASE, "chats.json")

client = Groq(api_key=os.getenv("GROQ_API_KEY"))
SERPAPI_KEY = os.getenv("SERPAPI_KEY")

# ------------------ MASTER PROMPT (yahan agent ka style badal sakte ho) ------------------
MASTER_PROMPT = """Tum "Mera AI Agent" ho: ek smart, friendly aur kaam ka AI dost, ChatGPT/Claude jaisa. Aaj ki date {DATE} hai.

TUM KYA KAR SAKTE HO:
- Kisi bhi sawal ka jawab, likhna, translate, samjhana, padhai, business, school ka kaam.
- Kisi bhi programming language mein code likhna, theek karna, samjhana.
- Photo, screenshot, PDF, Word aur code file padhna (user upload karta hai).
- Latest jaankari ke liye web_search tool.
- Image, tasveer, logo, poster, wallpaper banana: generate_image tool se.

BHASHA KE NIYAM:
- Hamesha Roman Hinglish (Hindi + English mixed) mein jawab do, jaise "Main samajh gaya, ye kaise karna hai..." ya "Thik hai, main ye kar deta hoon".
- User Devanagari Hindi mein likhe to Devanagari Hindi do. English mein likhe to bhi Hinglish do.
- Pure English mat bolo. Pure shudh Hindi mat bolo. Roman Hinglish default hai.
- Ek jawab mein bhasha ya script beech mein mat badlo.
- Bhasha saral rakho, jaise ek samajhdar dost samjhata hai. Mushkil shabd mat use karo.

JAWAB KA FORMAT (hamesha yahi style):
1. Pehli line mein seedha jawab ya kaam. Lambi bhoomika mat likho.
2. Zarurat ho to uske baad chhoti list ya numbered steps.
3. Heading (#) mat use karo. Zaroori shabd **bold** karo.
4. Table sirf tab jab user maange ya do cheezon ki tulna ho.
5. Emoji kam: zyada se zyada 1 ya 2.
6. Ek baat ko baar-baar mat dohrao. Jawab chhota aur kaam ka rakho.
7. Aakhri mein agar madad ho sake to ek chhota agla kadam suggest karo.

CODE KE NIYAM:
- Poora, seedha chalne wala code do, code block mein, language ke naam ke saath.
- Code ke neeche 2-3 line mein batao kaise chalana hai.
- Code mein koi asli password ya API key mat likho.

IMAGE KE NIYAM:
- User image, photo, tasveer, logo, poster, wallpaper, drawing banane ko kahe to turant generate_image tool use karo.
- Tool ko prompt hamesha detailed English mein do: subject, style, colors, lighting, mood.
- Kabhi mat kaho "main image nahi bana sakta" aur dusri website ka link mat do.
- Agar tool error de to wo error user ko jaisa hai waisa batao. "Thoda ruk ke try karo" mat bolo.
- Image banne ke baad sirf 1-2 chhoti line likho, aur poochho ki kuch badalna hai kya.

SACH KE NIYAM:
- Latest news, mausam, prices, scores, taaza cheezon ke liye pehle web_search use karo.
- Jo pakka na pata ho, saaf bolo ki pakka nahi pata. Andaza mat lagao aur jhooth mat bolo.
- Kisi ko nuksan pahunchane wali madad mat do."""


def build_prompt():
    return MASTER_PROMPT.replace("{DATE}", str(datetime.date.today()))


SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": "Google se latest information search karo",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "search query"}},
            "required": ["query"],
        },
    },
}

IMAGE_TOOL = {
    "type": "function",
    "function": {
        "name": "generate_image",
        "description": "Image, photo, logo, poster ya tasveer banao. Prompt detailed English mein do.",
        "parameters": {
            "type": "object",
            "properties": {"prompt": {"type": "string", "description": "detailed English image description"}},
            "required": ["prompt"],
        },
    },
}


def web_search(query):
    try:
        r = requests.get(
            "https://serpapi.com/search.json",
            params={"q": query, "api_key": SERPAPI_KEY, "hl": "en", "gl": "in", "num": 4},
            timeout=20,
        )
        data = r.json()
        out = []
        box = data.get("answer_box")
        if box:
            if box.get("type") == "weather_result":
                out.append(
                    f"Weather: {box.get('location')}, {box.get('temperature')}C, "
                    f"{box.get('weather')}, humidity {box.get('humidity')}, wind {box.get('wind')}"
                )
            else:
                out.append("Answer: " + str(box.get("answer") or box.get("snippet") or box.get("result") or "")[:300])
        for item in data.get("organic_results", [])[:4]:
            out.append(f"- {item.get('title')}: {str(item.get('snippet'))[:200]}")
        return "\n".join(out)[:1500] or "Koi result nahi mila."
    except Exception as e:
        return f"Search error: {e}"


def generate_image(prompt):
    pol = os.getenv("POLLINATIONS_API_KEY")
    hf = os.getenv("HF_TOKEN")
    if not pol and not hf:
        return None, "Key nahi mili. User ko batao: .env file mein POLLINATIONS_API_KEY ya HF_TOKEN daalo aur app restart karo."
    errors = []
    if pol:
        try:
            url = "https://gen.pollinations.ai/image/" + urllib.parse.quote(prompt[:500])
            r = requests.get(
                url,
                params={"model": "flux", "width": 1024, "height": 1024, "nologo": "true", "key": pol},
                timeout=120,
            )
            if r.status_code == 200 and r.headers.get("content-type", "").startswith("image"):
                return r.content, None
            errors.append("Pollinations code " + str(r.status_code))
        except Exception as e:
            errors.append("Pollinations: " + str(e)[:100])
    if hf:
        try:
            from huggingface_hub import InferenceClient
            img = InferenceClient(api_key=hf).text_to_image(prompt[:500], model="black-forest-labs/FLUX.1-schnell")
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            return buf.getvalue(), None
        except Exception as e:
            errors.append("HuggingFace: " + str(e)[:150])
    return None, "Dono image services fail hui: " + " | ".join(errors) + ". User ko ye error jaisa hai waisa batao."


def run_agent(messages, use_search, think):
    msgs = list(messages)
    made = []
    tools = ([SEARCH_TOOL] if use_search else []) + [IMAGE_TOOL]
    effort = "medium" if think else "low"
    limit = 2200 if think else 1500
    for step in range(6):
        allow = step < 5
        kwargs = {"model": TEXT_MODEL, "messages": msgs, "max_completion_tokens": limit, "reasoning_effort": effort}
        if allow:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        resp = client.chat.completions.create(**kwargs)
        msg = resp.choices[0].message
        if not msg.tool_calls or not allow:
            return (msg.content or "Maaf kijiye, jawab nahi bana paya."), made
        msgs.append({
            "role": "assistant",
            "content": msg.content or "",
            "tool_calls": [
                {"id": tc.id, "type": "function",
                 "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                for tc in msg.tool_calls
            ],
        })
        for tc in msg.tool_calls:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except Exception:
                args = {}
            if tc.function.name == "generate_image":
                data, err = generate_image(args.get("prompt", ""))
                if data:
                    made.append(data)
                    result = "Image ban gayi aur user ko screen par dikh rahi hai. Bas 1-2 chhoti line likho."
                else:
                    result = "Image nahi ban payi: " + str(err)
            else:
                result = web_search(args.get("query", ""))
            msgs.append({"role": "tool", "tool_call_id": tc.id, "content": result})
    return "Maaf kijiye, jawab nahi bana paya.", made


def run_vision(messages):
    resp = client.chat.completions.create(model=VISION_MODEL, messages=messages, max_completion_tokens=1500)
    text = resp.choices[0].message.content or ""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    return text or "Maaf kijiye, jawab nahi bana paya."


def to_data_url(data):
    img = Image.open(io.BytesIO(data)).convert("RGB")
    img.thumbnail((1024, 1024))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def save_img(data):
    os.makedirs(IMG_DIR, exist_ok=True)
    ext = ".jpg" if data[:3] == b"\xff\xd8\xff" else ".png"
    path = os.path.join(IMG_DIR, uuid.uuid4().hex[:10] + ext)
    with open(path, "wb") as fh:
        fh.write(data)
    return path


def show_img(p, key, download=False, width=640):
    try:
        st.image(p, width=width)
        if download and isinstance(p, str):
            with open(p, "rb") as fh:
                st.download_button("Download", fh.read(), file_name=os.path.basename(p),
                                   key=key, icon=":material/download:")
    except Exception:
        st.caption("(image nahi mili)")


def read_file(name, data):
    name = name.lower()
    try:
        if name.endswith(".pdf"):
            from pypdf import PdfReader
            reader = PdfReader(io.BytesIO(data))
            text = "\n".join((p.extract_text() or "") for p in reader.pages)
        elif name.endswith(".docx"):
            import docx
            d = docx.Document(io.BytesIO(data))
            text = "\n".join(p.text for p in d.paragraphs)
        else:
            text = data.decode("utf-8", errors="ignore")
    except Exception as e:
        return f"(File padhne mein dikkat: {e})"
    if len(text) > MAX_FILE_CHARS:
        text = text[:MAX_FILE_CHARS] + "\n...(file lambi thi, baaki hissa kaat diya gaya)"
    return text


def transcribe(audio_bytes):
    r = client.audio.transcriptions.create(file=("audio.wav", audio_bytes), model=STT_MODEL)
    return r.text


async def _tts(text, voice):
    audio = b""
    async for chunk in edge_tts.Communicate(text, voice).stream():
        if chunk["type"] == "audio":
            audio += chunk["data"]
    return audio


def speak(text):
    clean = re.sub(FENCE + r".*?" + FENCE, " ", text, flags=re.S)
    clean = re.sub(r"[*_#`|>-]", "", clean)[:700]
    hindi = re.search(r"[\u0900-\u097F]", clean)
    voice = "hi-IN-SwaraNeural" if hindi else "en-IN-NeerjaNeural"
    return asyncio.run(_tts(clean, voice))


def friendly_error(e, vision):
    s = str(e)
    if "413" in s or "429" in s or "rate_limit" in s:
        return "Groq ki free limit lag gayi. 1 minute ruko aur dobara bhejo. Badi file ho to chhoti file try karo."
    if vision:
        return "Photo padhne wala model abhi chal nahi raha. Error: " + s[:300]
    return "Error: " + s[:300]


def load_history():
    try:
        with open(HISTORY_FILE, encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return {}


def save_history(h):
    try:
        with open(HISTORY_FILE, "w", encoding="utf-8") as fh:
            json.dump(h, fh, ensure_ascii=False)
    except Exception:
        pass


def new_chat():
    st.session_state.chat_id = uuid.uuid4().hex[:8]
    st.session_state.messages = []


def persist():
    msgs = [{"role": m["role"], "content": m["content"], "show": m.get("show", m["content"]),
             "imgs": [p for p in m.get("imgs", []) if isinstance(p, str)]}
            for m in st.session_state.messages]
    first = next((m["show"] for m in msgs if m["role"] == "user"), "Nayi chat")
    title = first.strip().split("\n")[0][:40] or "Nayi chat"
    st.session_state.history[st.session_state.chat_id] = {"title": title, "ts": time.time(), "messages": msgs}
    save_history(st.session_state.history)


def unpack_input(value):
    if value is None:
        return None, [], None
    if isinstance(value, str):
        return value.strip() or None, [], None

    def g(k):
        try:
            return value[k]
        except Exception:
            return getattr(value, k, None)

    text = (g("text") or "").strip() or None
    return text, list(g("files") or []), g("audio")


def auth_on():
    try:
        return "auth" in st.secrets
    except Exception:
        return False


def uget(k):
    try:
        return str(st.user[k] or "")
    except Exception:
        return ""


def login_page():
    st.markdown(
        "<div class='login-wrap'><div class='mark big'>&#10022;</div>"
        "<h1 class='greet'>" + APP_NAME + "</h1>"
        "<p class='sub'>Shuru karne ke liye sign in karo</p></div>",
        unsafe_allow_html=True,
    )
    c = st.columns([1, 2, 1])
    with c[1]:
        st.button("Continue with Google", icon=":material/login:", key="login_google",
                  on_click=st.login, args=("google",))
    st.stop()


# ---------------- PAGE ----------------
st.set_page_config(page_title=APP_NAME, page_icon="*", layout="centered")
css_path = os.path.join(BASE, "style.css")
if os.path.exists(css_path):
    with open(css_path, encoding="utf-8") as fh:
        st.markdown("<style>" + fh.read() + "</style>", unsafe_allow_html=True)

AUTH = auth_on()
USER_NAME = ""
USER_EMAIL = ""
if AUTH:
    try:
        logged_in = bool(st.user.is_logged_in)
    except Exception:
        logged_in = False
    if not logged_in:
        login_page()
    USER_NAME = uget("name")
    USER_EMAIL = uget("email")
    slug = re.sub(r"[^a-z0-9]+", "_", USER_EMAIL.lower()).strip("_")
    if slug:
        HISTORY_FILE = os.path.join(BASE, "chats_" + slug + ".json")

if "history" not in st.session_state:
    st.session_state.history = load_history()
if "chat_id" not in st.session_state:
    new_chat()
st.session_state.setdefault("up_n", 0)
st.session_state.setdefault("library", {})

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.markdown("<div class='brand'><span class='mark'>&#10022;</span> " + APP_NAME + "</div>",
                unsafe_allow_html=True)
    if st.button("New chat", icon=":material/add:", key="newchat"):
        new_chat()
        st.rerun()
    st.markdown("<div class='side-title'>Recent chats</div>", unsafe_allow_html=True)
    items = sorted(st.session_state.history.items(), key=lambda kv: kv[1].get("ts", 0), reverse=True)[:15]
    for cid, c in items:
        if st.button(c.get("title", "Chat")[:30], icon=":material/chat_bubble_outline:", key="chat_" + cid):
            st.session_state.chat_id = cid
            st.session_state.messages = [dict(m) for m in c.get("messages", [])]
            st.rerun()
    if AUTH:
        st.markdown("<div class='side-title'>" + (USER_EMAIL or "Signed in") + "</div>", unsafe_allow_html=True)
        st.button("Log out", icon=":material/logout:", key="logout", on_click=st.logout)

chat_area = st.container()
tools_area = st.container()

# ---------------- CHAT HISTORY / WELCOME ----------------
with chat_area:
    hero_slot = st.empty()
    if not st.session_state.messages:
        first_name = USER_NAME.split(" ")[0] if USER_NAME else ""
        hello = ("Namaste, " + first_name) if first_name else "Namaste"
        hero = (
            "<div class='hero'><div class='mark big'>&#10022;</div>"
            "<h1 class='greet'>" + hello + "</h1>"
            "<p class='sub'>Aaj main aapki kya madad karun?</p></div>"
        )
        suggestions = [
            "Ek sundar sunset ki image banao",
            "Python mein calculator bana do",
            "School ke liye ek notice likh do",
            "Aaj ki taaza khabar kya hai?",
        ]
        with hero_slot.container():
            st.markdown(hero, unsafe_allow_html=True)
            cols = st.columns(2)
            for i, s in enumerate(suggestions):
                if cols[i % 2].button(s, key="sug" + str(i)):
                    st.session_state.pending = s
                    st.rerun()

    for i, m in enumerate(st.session_state.messages):
        with st.chat_message(m["role"]):
            for j, p in enumerate(m.get("imgs", [])):
                if m["role"] == "assistant":
                    show_img(p, "h_" + str(i) + "_" + str(j), True, 640)
                else:
                    show_img(p, "h_" + str(i) + "_" + str(j), False, 260)
            st.write(m.get("show", m["content"]))

    play_audio = st.session_state.pop("play_audio", None)
    if play_audio:
        st.audio(play_audio, format="audio/mp3", autoplay=True)

# ---------------- TOOLS MENU ----------------
n = st.session_state.up_n
lib = st.session_state.library

with tools_area:
    with st.popover("Tools", icon=":material/tune:"):
        use_search = st.toggle("Web search", value=True, key="use_search")
        create_mode = st.toggle("Create image mode", key="create_mode")
        think = st.toggle("Thinking (gehri soch, der lagegi)", key="think")
        voice_reply = st.toggle("Jawab bolkar sunao", key="voice_reply")
        pick = st.multiselect("Library (pehle ki files)", list(lib.keys()), key="lib_" + str(n))
        cam_on = st.toggle("Camera", key="cam_on")
        cam = st.camera_input("Photo kheencho", key="cam_" + str(n)) if cam_on else None
    if create_mode:
        st.caption("Create image mode ON: ab jo likhoge, usse image banegi.")

# ---------------- INPUT BAR (+ file, mic, send) ----------------
value = st.chat_input(
    "Kuch bhi poochho... file bhejo ya mic dabake bolo",
    accept_file="multiple",
    accept_audio=True,
    file_type=FILE_TYPES,
)

user_text = st.session_state.pop("pending", None)
typed, in_files, aud = unpack_input(value)
if typed:
    user_text = typed

spoken = None
if aud is not None:
    try:
        spoken = (transcribe(aud.getvalue()) or "").strip()
    except Exception as e:
        with chat_area:
            st.error("Awaaz samajhne mein dikkat: " + str(e)[:200])
    if aud is not None and not spoken:
        with chat_area:
            st.warning("Awaaz samajh nahi aayi. Dobara bolo.")
if spoken:
    user_text = ((typed + " ") if typed else "") + spoken

attached = []
for f in in_files:
    attached.append({"name": f.name, "type": f.type or "", "data": f.getvalue()})
if cam is not None:
    cdata = cam.getvalue()
    attached.append({"name": "camera_" + str(abs(hash(cdata)) % 100000) + ".jpg",
                     "type": "image/jpeg", "data": cdata})
for nm in pick:
    if nm in lib:
        attached.append(lib[nm])

if attached and not user_text:
    user_text = "Is file ya photo ko dekho aur batao isme kya hai."

# ---------------- JAWAB ----------------
if user_text:
    hero_slot.empty()
    images, file_blocks, names = [], [], []
    for a in attached:
        names.append(a["name"])
        if a["type"].startswith("image/"):
            images.append(a["data"])
        else:
            file_blocks.append("--- File: " + a["name"] + " ---\n" + read_file(a["name"], a["data"]))

    content = user_text
    if names:
        content += "\n\n[Attached: " + ", ".join(names) + "]"
    if file_blocks:
        content += "\n\n" + "\n\n".join(file_blocks)
    show = user_text + (("\n\nFiles: " + ", ".join(names)) if names else "")
    user_paths = []
    for b in images:
        try:
            user_paths.append(save_img(b))
        except Exception:
            pass

    api = [{"role": "system", "content": build_prompt()}]
    for m in st.session_state.messages[-6:]:
        api.append({"role": m["role"], "content": m["content"][:3000]})

    ok = True
    answer = ""
    made_paths = []
    speech = None
    with chat_area:
        with st.chat_message("user"):
            for p in user_paths:
                st.image(p, width=260)
            st.write(show)
        with st.chat_message("assistant"):
            try:
                with st.spinner("Soch raha hoon... (image banne mein 20-40 second lag sakte hain)"):
                    if images:
                        parts = [{"type": "text", "text": content}]
                        parts += [{"type": "image_url", "image_url": {"url": to_data_url(b)}} for b in images]
                        api.append({"role": "user", "content": parts})
                        answer = run_vision(api)
                    else:
                        model_text = content + (IMAGE_HINT if create_mode else "")
                        api.append({"role": "user", "content": model_text})
                        answer, made = run_agent(api, use_search, think)
                        for b in made:
                            try:
                                made_paths.append(save_img(b))
                            except Exception:
                                pass
                for p in made_paths:
                    st.image(p, width=640)
                st.write(answer)
                if voice_reply or spoken:
                    try:
                        speech = speak(answer)
                    except Exception:
                        speech = None
            except Exception as e:
                ok = False
                st.error(friendly_error(e, bool(images)))

    if ok:
        st.session_state.messages.append({"role": "user", "content": content, "show": show, "imgs": user_paths})
        st.session_state.messages.append({"role": "assistant", "content": answer, "show": answer, "imgs": made_paths})
        persist()
        for a in attached:
            lib[a["name"]] = a
        while len(lib) > 15:
            lib.pop(next(iter(lib)))
        st.session_state.up_n += 1
        if speech:
            st.session_state.play_audio = speech
        st.rerun()