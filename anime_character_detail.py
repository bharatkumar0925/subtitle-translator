
import json
import time
import random
from pathlib import Path

import requests

API_URL = "https://graphql.anilist.co"
CACHE_FILE = Path("anilist_cache.json")

MAX_RETRIES = 6
BASE_DELAY = 2
MAX_DELAY = 120

SESSION = requests.Session()
SESSION.headers.update({
    "Content-Type": "application/json",
    "Accept": "application/json",
    "User-Agent": "AnimeCharacterLookup/1.0"
})


SEARCH_QUERY = """
query ($search: String) {
    Page(page: 1, perPage: 5) {
        media(search: $search, type: ANIME) {
            id
            title {
                romaji
                english
                native
            }
            format
        }
    }
}
"""

CHARACTERS_QUERY = """
query ($id: Int!, $page: Int!) {
    Media(id: $id, type: ANIME) {
        characters(
            page: $page,
            perPage: 25,
            sort: [ROLE, RELEVANCE]
        ) {
            pageInfo {
                hasNextPage
            }
            edges {
                role
                node {
                    id
                    name {
                        full
                        native
                    }
                    gender
                    age
                }
            }
        }
    }
}
"""


def load_cache():
    if CACHE_FILE.exists():
        try:
            return json.loads(CACHE_FILE.read_text(
                encoding="utf-8"
            ))
        except (json.JSONDecodeError, OSError):
            pass
    return {}


CACHE = load_cache()


def save_cache():
    temp_file = CACHE_FILE.with_suffix(".tmp")
    temp_file.write_text(
        json.dumps(CACHE, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    temp_file.replace(CACHE_FILE)


def api_request(query, variables):
    for attempt in range(MAX_RETRIES + 1):
        try:
            response = SESSION.post(
                API_URL,
                json={
                    "query": query,
                    "variables": variables
                },
                timeout=(10, 45)
            )
        except requests.RequestException:
            if attempt == MAX_RETRIES:
                raise

            delay = min(BASE_DELAY * (2 ** attempt), MAX_DELAY)
            time.sleep(delay + random.uniform(0, 1))
            continue

        # Successful response
        if response.ok:
            result = response.json()

            if "errors" in result:
                # GraphQL rate-limit errors can arrive with HTTP 200.
                errors = result["errors"]
                message = str(errors).lower()

                if (
                    "rate" in message
                    or "too many" in message
                    or "throttl" in message
                ):
                    if attempt == MAX_RETRIES:
                        raise RuntimeError(errors)

                    time.sleep(min(
                        BASE_DELAY * (2 ** attempt), MAX_DELAY
                    ))
                    continue

                raise RuntimeError(errors)

            return result["data"]

        # Retry rate limits and temporary server failures.
        if response.status_code == 429 or response.status_code >= 500:
            if attempt == MAX_RETRIES:
                response.raise_for_status()

            retry_after = response.headers.get("Retry-After")

            if retry_after:
                try:
                    delay = float(retry_after)
                except ValueError:
                    delay = min(
                        BASE_DELAY * (2 ** attempt), MAX_DELAY
                    )
            else:
                delay = min(
                    BASE_DELAY * (2 ** attempt), MAX_DELAY
                )

            time.sleep(min(delay, MAX_DELAY) + random.uniform(0, 1))
            continue

        response.raise_for_status()

    raise RuntimeError("AniList request failed after retries.")


def get_anime_characters(anime_name, anime_index=0):
    cache_key = anime_name.strip().casefold()

    # Return cached data without making API calls.
    if cache_key in CACHE:
        print("Using cached data.")
        return CACHE[cache_key]

    data = api_request(
        SEARCH_QUERY,
        {"search": anime_name}
    )

    anime_list = data["Page"]["media"]

    if not anime_list:
        raise ValueError(f"No anime found: {anime_name}")

    if not 0 <= anime_index < len(anime_list):
        raise ValueError(
            f"Invalid anime_index. Choose 0 to {len(anime_list) - 1}."
        )

    anime = anime_list[anime_index]
    characters = []
    page = 1

    while True:
        data = api_request(
            CHARACTERS_QUERY,
            {"id": anime["id"], "page": page}
        )

        media = data.get("Media")
        if not media:
            break

        connection = media["characters"]

        for edge in connection["edges"]:
            character = edge["node"]
            gender = character.get("gender")

            normalized = gender.strip().lower() if gender else None

            pronouns = {
                "male": "he/him",
                "female": "she/her",
                "non-binary": "they/them"
            }

            characters.append({
                "name": character["name"]["full"],
                "gender": gender,
                "pronoun": pronouns.get(normalized),
                "age": character.get("age"),
                "role": edge.get("role")
            })

        if not connection["pageInfo"]["hasNextPage"]:
            break

        page += 1

        # Conservative pacing between pages.
        time.sleep(2)

    result = {
        "anime": {
            "title": (
                anime["title"]["english"]
                or anime["title"]["romaji"]
            ),
            "id": anime["id"],
            "format": anime["format"]
        },
        "character_count": len(characters),
        "characters": characters
    }

    CACHE[cache_key] = result
    save_cache()

    return result


