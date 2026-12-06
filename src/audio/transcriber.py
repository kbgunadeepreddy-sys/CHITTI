import re
import time
import logging
from faster_whisper import WhisperModel

logger = logging.getLogger("ChittiJarvisCore")

_MODEL_CACHE: dict[str, WhisperModel] = {}

# Domain vocabulary prompt so Whisper recognizes CHITTI and CSE terms accurately
ENGLISH_TECH_PROMPT = (
    "Hey CHITTI. Computer Science and Engineering terms: "
    "DSA, Data Structures and Algorithms, COA, Computer Organization and Architecture, "
    "OS, Operating Systems, DBMS, SQL, Python, C++, Java, JavaScript, HTML, CSS, React, "
    "Firebase, GitHub, LeetCode, YouTube, LinkedIn, VS Code, Ollama, CUDA, API, JSON, "
    "binary search, linked list, deadlock, paging, virtual memory, Dijkstra, time complexity."
)

# Common Whisper phonetic slips -> exact intended English/CSE words
PHONETIC_FIXES = [
    (r"\b(chitty|city|chiti|cheetah)\b", "CHITTI"),
    (r"\b(d\s*s\s*a|dsa|d\.s\.a\.?)\b", "DSA"),
    (r"\b(c\s*o\s*a|coa|c\.o\.a\.?)\b", "COA"),
    (r"\b(d\s*b\s*m\s*s|dbms)\b", "DBMS"),
    (r"\b(lead\s*code|leet\s*code)\b", "LeetCode"),
    (r"\b(vs\s*code|v\.s\.\s*code)\b", "VS Code"),
]

SILENCE_HALLUCINATIONS = {
    "thank you for watching",
    "thanks for watching",
    "subscribe to my channel",
    "go to www.google.com for more information.",
    "you",
    "what?",
    "bye.",
}


def get_model(model_size: str = "small") -> WhisperModel:
    if model_size not in _MODEL_CACHE:
        logger.info(f"Loading English Faster-Whisper '{model_size}' on CUDA (float16)...")
        _MODEL_CACHE[model_size] = WhisperModel(
            model_size,
            device="cuda",
            compute_type="float16",
        )
        logger.info("GPU English speech engine ready.")
    return _MODEL_CACHE[model_size]


def warmup_transcriber(model_size: str = "small") -> None:
    get_model(model_size)


def _clean_transcript(text: str) -> str:
    cleaned = text.strip()
    for pattern, replacement in PHONETIC_FIXES:
        cleaned = re.sub(pattern, replacement, cleaned, flags=re.IGNORECASE)
    return cleaned


def transcribe_audio(wav_path: str, model_size: str = "small") -> str:
    t0 = time.time()
    model = get_model(model_size)

    # language="en" + vad_filter=False ensures zero word clipping and crisp English accuracy
    segments, _info = model.transcribe(
        wav_path,
        language="en",
        beam_size=5,
        best_of=5,
        temperature=0.0,
        initial_prompt=ENGLISH_TECH_PROMPT,
        vad_filter=False,
        condition_on_previous_text=False,
    )

    raw_text = " ".join(seg.text.strip() for seg in segments).strip()
    elapsed = time.time() - t0

    if not raw_text or raw_text.lower().strip(".,!? ") in SILENCE_HALLUCINATIONS:
        return ""

    final_text = _clean_transcript(raw_text)
    logger.info(f"[cuda | en | {elapsed:.3f}s] -> {final_text}")
    return final_text