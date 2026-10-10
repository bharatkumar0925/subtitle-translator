import json
import random
import re
import time
from pathlib import Path

import ollama

# anime_character_details.py must be importable from this script's directory.
from anime_character_detail import get_anime_characters


# ----------------------------
# Configuration
# ----------------------------
MODEL_NAME = "gemma4:e4b"
ANIME_NAME = "Horimiya"

BATCH_SIZE = 50

# Number of immediately preceding English subtitle entries supplied as
# context only. They are NOT translated again and do NOT count toward BATCH_SIZE.
# Examples:
#   0  = no previous context
#   5  = batch 1 targets 1-50; batch 2 gets context 46-50 + targets 51-100
#   10 = batch 1 targets 1-50; batch 2 gets context 41-50 + targets 51-100
PREVIOUS_CONTEXT_COUNT = 5

MAX_RETRIES = 2
TEMPERATURE = 0.3
KEEP_ALIVE = "1h"

TEMP_DIR = Path("subtitle_temp")
TEMP_DIR.mkdir(parents=True, exist_ok=True)

# If True, add the main cast even when their names are not explicitly mentioned.
# This can help with implied references, but may add irrelevant profiles.
ALWAYS_INCLUDE_MAIN_CHARACTERS = False


# ----------------------------
# AniList character data
# ----------------------------
def load_anime_characters(anime_name):
    """Fetch character details through the existing module, or use its cache."""
    result = get_anime_characters(anime_name)

    characters = result.get("characters", [])
    normalized = []

    for character in characters:
        name = (character.get("name") or "").strip()
        if not name:
            continue

        gender = character.get("gender")
        if isinstance(gender, str):
            gender = gender.strip().lower()
        else:
            gender = None

        if gender not in {"male", "female", "non-binary"}:
            gender = None

        normalized.append({
            "name": name,
            "gender": gender,
            "role": character.get("role"),
            "pronoun": character.get("pronoun"),
        })

    return result.get("anime", {}).get("title", anime_name), normalized


def make_character_aliases(characters):
    """
    Create conservative aliases from AniList full names.
    Example: 'Kyouko Hori' -> 'Kyouko Hori', 'Kyouko', 'Hori'.
    Short tokens of 1-2 characters are ignored to reduce false matches.
    """
    aliases = []

    for character in characters:
        name = character["name"]
        candidates = {name}

        for token in re.findall(r"[^\W_]+(?:['’-][^\W_]+)*", name, flags=re.UNICODE):
            if len(token) >= 3:
                candidates.add(token)

        for alias in candidates:
            aliases.append({
                "alias": alias,
                "name": name,
                "gender": character["gender"],
                "role": character.get("role"),
            })

    # Prefer longer aliases first. This helps avoid matching a short name
    # before a full name when both occur in the same text.
    aliases.sort(key=lambda item: len(item["alias"]), reverse=True)
    return aliases


def find_relevant_characters(texts, characters, aliases):
    """Return character profiles whose full name or a name part occurs in text."""
    combined_text = "\n".join(texts)
    matched = {}

    for item in aliases:
        pattern = r"(?<!\w)" + re.escape(item["alias"]) + r"(?!\w)"
        if re.search(pattern, combined_text, flags=re.IGNORECASE):
            matched[item["name"]] = {
                "name": item["name"],
                "gender": item["gender"],
                "role": item.get("role"),
            }

    if ALWAYS_INCLUDE_MAIN_CHARACTERS:
        for character in characters:
            if character.get("role") == "MAIN":
                matched[character["name"]] = {
                    "name": character["name"],
                    "gender": character["gender"],
                    "role": character.get("role"),
                }

    # Stable, readable order.
    return sorted(matched.values(), key=lambda item: item["name"].casefold())


def format_character_profiles(profiles):
    if not profiles:
        return (
            "No character names could be confidently matched to the supplied "
            "dialogue. Do not invent a speaker identity or gender."
        )

    lines = []
    for character in profiles:
        gender = character["gender"] or "unknown / not listed"
        lines.append(f"- {character['name']}: gender = {gender}")

    return "\n".join(lines)


# ----------------------------
# Translation prompt and parsing
# ----------------------------
def build_prompt(target_sentences, context_sentences, character_profiles):
    """
    target_sentences: list[(local_id, English text)]
    context_sentences: list[(original_subtitle_number, English text)]
    Context entries are explicitly non-translatable.
    """
    if context_sentences:
        context_text = "\n".join(
            f"C{subtitle_number}: {text}"
            for subtitle_number, text in context_sentences
        )
    else:
        context_text = "(No previous context supplied.)"

    target_text = "\n".join(
        f"{local_id}: {text}"
        for local_id, text in target_sentences
    )

    return f"""
You are a professional English-to-Hindi subtitle translator specializing in
anime, films, and television dialogue.

Translate the TARGET SENTENCES into natural, fluent, conversational Hindi.
Use context to understand the conversation, but translate ONLY the target
sentences.

CHARACTER INFORMATION:
{format_character_profiles(character_profiles)}

PREVIOUS DIALOGUE (CONTEXT ONLY; DO NOT TRANSLATE):
{context_text}

TRANSLATION RULES:
- Translate meaning and intent, not individual words.
- Prefer natural, everyday spoken Hindi. Avoid stiff, overly formal,
  textbook-like, or word-for-word translation.
- Preserve the original tone, emotion, humor, sarcasm, slang, and relationships.
- Keep names and forms of address consistent. Use "तुम" for informal,
  familiar conversation when appropriate; use "आप" only when the relationship,
  politeness, or source dialogue supports it.
- Keep each target subtitle separate. Do not merge lines, even when a sentence
  continues into the next subtitle.
- Keep translations concise and suitable for subtitles.
- Do not add facts or details not supported by the source or context.
- Preserve the meaning of incomplete sentences and conversational fragments.
- Translate idioms and expressions by meaning, not by literal word substitution.
- Keep names in a consistent Hindi transliteration or retain their original
  spelling consistently. Do not randomly switch between scripts.

GENDER AND CHARACTER CONSISTENCY (IMPORTANT):
- Treat the character information above as reliable when a character's gender
  is listed as male or female.
- Character names may appear as a first name, surname, or full name.
- A character mentioned in a sentence is not necessarily the speaker.
  Never assume the speaker is the character whose name appears in the line.
- Never infer the speaker's gender from the gender of the person being addressed.
- Use masculine/feminine Hindi forms only when the speaker or relevant person
  is supported by character information or clear dialogue context.
- Keep a known character's gender consistent across connected dialogue.
- If a character's gender is unknown, missing, or the speaker cannot be
  identified, do not guess based on the name alone.
- In uncertain cases, prefer natural Hindi constructions that avoid unnecessary
  gender marking, such as "मुझे जाना है" instead of guessing between
  "मैं जाना चाहता हूँ" and "मैं जाना चाहती हूँ", when the meaning allows it.
- If avoiding gender would sound unnatural or change the meaning, use the most
  contextually justified wording without inventing unsupported facts.
- Use appropriate agreement for verbs, adjectives, and participles.
- Do not treat grammatical noun gender as the gender of a character.
- Recheck gender agreement and conversational naturalness before answering.

CONTEXT RULES:
- Previous dialogue is supplied only to understand references, tone, and continuity.
- Do not output translations for context-only entries.
- Do not repeat context lines in the output.
- Use context to resolve a reference only when it genuinely supports that choice.
- If context is insufficient, preserve ambiguity where possible instead of guessing.

OUTPUT REQUIREMENTS:
- Return exactly one Hindi translation for every target ID.
- Preserve each target ID exactly once.
- Do not skip, duplicate, reorder, or renumber target IDs.
- Do not include original English, context IDs, explanations, headings, or notes.
- Output only numbered Hindi translations in this format:
1: Hindi translation
2: Hindi translation

TARGET SENTENCES (TRANSLATE THESE ONLY):
{target_text}
""".strip()


def parse_response(response, expected_ids):
    translations = {}
    duplicate_ids = set()

    for line in response.splitlines():
        match = re.match(r"^\s*(\d+)\s*:\s*(.*?)\s*$", line)
        if not match:
            continue

        sentence_id = int(match.group(1))
        translated_text = match.group(2).strip()

        if sentence_id not in expected_ids or not translated_text:
            continue

        if sentence_id in translations:
            duplicate_ids.add(sentence_id)
        else:
            translations[sentence_id] = translated_text

    # Duplicate IDs are ambiguous; retry them rather than trusting one.
    for sentence_id in duplicate_ids:
        translations.pop(sentence_id, None)

    return translations


def translate_batch(target_sentences, batch_number, context_sentences, aliases,
                    characters):
    """
    target_sentences: list[(zero_based_original_index, English text)]
    context_sentences: list[(zero_based_original_index, English text)]
    Returns dict: zero_based_original_index -> Hindi translation
    """
    raw_file = TEMP_DIR / f"batch_{batch_number:04d}_raw.txt"
    prompt_file = TEMP_DIR / f"batch_{batch_number:04d}_input.txt"

    # Local IDs keep the model's output compact and easy to validate.
    local_to_original = {
        local_id: original_id
        for local_id, (original_id, _) in enumerate(target_sentences, start=1)
    }
    original_to_local = {
        original_id: local_id
        for local_id, original_id in local_to_original.items()
    }

    pending_local = set(local_to_original)
    translated = {}

    current_targets = [
        (original_to_local[original_id], text)
        for original_id, text in target_sentences
    ]

    relevant_texts = [text for _, text in context_sentences]
    relevant_texts.extend(text for _, text in target_sentences)
    profiles = find_relevant_characters(relevant_texts, characters, aliases)

    prompt = build_prompt(current_targets, context_sentences, profiles)
    prompt_file.write_text(prompt, encoding="utf-8")

    for attempt in range(MAX_RETRIES + 1):
        if not pending_local:
            break

        if attempt == 0:
            current_prompt = prompt
        else:
            retry_targets = [
                (local_id, target_text)
                for local_id, (_, target_text) in enumerate(target_sentences, start=1)
                if local_id in pending_local
            ]
            current_prompt = build_prompt(
                retry_targets, context_sentences, profiles
            )

        response = ollama.generate(
            model=MODEL_NAME,
            prompt=current_prompt,
            stream=False,
            options={
                "temperature": TEMPERATURE,
                # num_gpu controls layer offloading, not VRAM in GB.
                # Remove it to let Ollama choose automatically if preferred.
                "num_gpu": 100,
            },
            think=False,
            keep_alive=KEEP_ALIVE,
        )

        raw_text = response.get("response", "")

        with raw_file.open("a", encoding="utf-8") as file:
            file.write(f"\n\n--- Attempt {attempt + 1} ---\n")
            file.write(raw_text)

        parsed = parse_response(raw_text, set(pending_local))

        for local_id, hindi_text in parsed.items():
            original_id = local_to_original[local_id]
            translated[original_id] = hindi_text
            pending_local.discard(local_id)

    if pending_local:
        missing = [
            local_to_original[local_id] + 1
            for local_id in sorted(pending_local)
        ]
        print(f"Batch {batch_number}: missing subtitle IDs {missing}")

    return translated


def translate_sentences(english_sentences, characters):
    """Translate text while keeping context-only lines out of the output targets."""
    results = [None] * len(english_sentences)
    aliases = make_character_aliases(characters)

    for start in range(0, len(english_sentences), BATCH_SIZE):
        end = min(start + BATCH_SIZE, len(english_sentences))
        batch_number = start // BATCH_SIZE + 1

        targets = [
            (index, english_sentences[index])
            for index in range(start, end)
        ]

        context_start = max(0, start - PREVIOUS_CONTEXT_COUNT)
        context = [
            (index + 1, english_sentences[index])
            for index in range(context_start, start)
        ]

        translated = translate_batch(
            targets,
            batch_number,
            context,
            aliases,
            characters,
        )

        for original_index, hindi in translated.items():
            results[original_index] = hindi

        completed = sum(value is not None for value in results)
        print(
            f"Completed batch {batch_number}: "
            f"{completed}/{len(results)} subtitles"
            f" (context entries: {len(context)})"
        )

    return results


# ----------------------------
# Subtitle file handling
# ----------------------------
def read_srt(path):
    """Read SRT entries while preserving numbering, timestamps, and source text."""
    content = Path(path).read_text(encoding="utf-8-sig")
    content = content.replace("\r\n", "\n").replace("\r", "\n")
    entries = []

    for block in re.split(r"\n\s*\n", content.strip()):
        lines = block.split("\n")
        if len(lines) < 2:
            continue

        timing_index = next(
            (i for i, line in enumerate(lines) if "-->" in line),
            None,
        )
        if timing_index is None:
            continue

        entries.append({
            "header": lines[:timing_index],
            "timestamp": lines[timing_index],
            "text": "\n".join(lines[timing_index + 1:]),
        })

    return entries


def read_ass(path):
    """Read ASS dialogue lines while preserving non-dialogue content."""
    content = Path(path).read_text(encoding="utf-8-sig")
    lines = content.splitlines()
    entries = []
    in_events = False
    format_fields = None

    for line_index, line in enumerate(lines):
        stripped = line.strip()

        if stripped.startswith("["):
            in_events = stripped.lower() == "[events]"
            continue
        if not in_events:
            continue

        if stripped.startswith("Format:"):
            format_fields = [
                field.strip()
                for field in stripped.split(":", 1)[1].split(",")
            ]
            continue

        if not stripped.startswith("Dialogue:") or not format_fields:
            continue

        parts = line.split(",", len(format_fields) - 1)
        if len(parts) != len(format_fields):
            continue
        if "Text" not in format_fields:
            continue

        text_index = format_fields.index("Text")
        entries.append({
            "line_index": line_index,
            "parts": parts,
            "text_index": text_index,
            "text": parts[text_index],
        })

    return lines, entries


def remove_formatting(text, is_ass=False):
    """Remove formatting tags before sending dialogue to the translation model."""
    text = re.sub(r"<[^>]*>", "", text)

    if is_ass:
        text = re.sub(r"\{[^}]*\}", "", text)
        text = re.sub(r"\\[Nn]", "\n", text)

    return text.strip()


def restore_srt_formatting(original, translated):
    """Preserve common outer SRT tags such as <i>...</i>."""
    opening = []
    closing = []
    remaining = original

    while True:
        match = re.match(r"^\s*(<[^>]+>)", remaining)
        if not match:
            break
        opening.append(match.group(1))
        remaining = remaining[match.end():]

    while True:
        match = re.search(r"(</[^>]+>)\s*$", remaining)
        if not match:
            break
        closing.insert(0, match.group(1))
        remaining = remaining[:match.start()]

    return "".join(opening) + translated + "".join(closing)


def restore_ass_formatting(original, translated):
    """
    Preserve ASS override tags and convert translated line breaks to ASS \\N.
    Leading/trailing override tags are retained. Inline override tags are not
    reconstructed because their positions may no longer match translated text.
    """
    leading = re.match(r"^(?:\{[^}]*\})*", original).group(0)
    trailing = re.search(r"(?:\{[^}]*\})*$", original).group(0)

    if trailing and original.startswith(leading) and trailing == leading:
        trailing = ""

    translated = translated.replace("\r\n", "\n").replace("\r", "\n")
    translated = translated.replace("\n", r"\N")
    return leading + translated + trailing


def write_srt(entries, output_path):
    blocks = []
    for entry in entries:
        blocks.append(
            "\n".join(entry["header"] + [entry["timestamp"], entry["text"]])
        )

    Path(output_path).write_text(
        "\n\n".join(blocks) + "\n",
        encoding="utf-8-sig",
    )


def write_ass(original_lines, entries, output_path):
    for entry in entries:
        original_lines[entry["line_index"]] = ",".join(entry["parts"])

    Path(output_path).write_text(
        "\n".join(original_lines) + "\n",
        encoding="utf-8-sig",
    )


def translate_subtitle_file(input_path, output_path, anime_name=ANIME_NAME):
    input_path = Path(input_path)
    output_path = Path(output_path)
    extension = input_path.suffix.lower()

    if extension == ".srt":
        entries = read_srt(input_path)
        is_ass = False
        original_lines = None
    elif extension == ".ass":
        original_lines, entries = read_ass(input_path)
        is_ass = True
    else:
        raise ValueError("Input file must have an .srt or .ass extension.")

    if not entries:
        raise ValueError("No subtitle entries were found.")

    print(f"Loading character details for anime: {anime_name}")
    anime_title, characters = load_anime_characters(anime_name)
    print(f"Anime: {anime_title}; character profiles loaded: {len(characters)}")

    original_texts = [entry["text"] for entry in entries]
    clean_texts = [
        remove_formatting(text, is_ass=is_ass)
        for text in original_texts
    ]

    hindi_texts = translate_sentences(clean_texts, characters)

    for index, entry in enumerate(entries):
        translated = hindi_texts[index]
        if not translated:
            print(
                f"Translation failed for subtitle {index + 1}; "
                "keeping original text."
            )
            continue

        if is_ass:
            entry["parts"][entry["text_index"]] = restore_ass_formatting(
                original_texts[index], translated
            )
        else:
            entry["text"] = restore_srt_formatting(
                original_texts[index], translated
            )

    if is_ass:
        write_ass(original_lines, entries, output_path)
    else:
        write_srt(entries, output_path)

    print(f"Translated subtitles saved to: {output_path}")


if __name__ == "__main__":
    INPUT_FILE = Path(
        r"C:\Users\BHARAT\Desktop\my files\entertainment\subtitles"
        r"\horimiya_english-2515292\Horimiya.S01E01.page1."
        r"_A.Tiny.Happenstance_.WEBRip.Netflix.en.srt"
    )
    OUTPUT_FILE = Path(r"C:\Users\BHARAT\Desktop\hindi-sub.srt")

    translate_subtitle_file(
        INPUT_FILE,
        OUTPUT_FILE,
        anime_name=ANIME_NAME,
    )
