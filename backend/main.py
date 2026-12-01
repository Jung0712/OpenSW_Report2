import os
from typing import List, Optional
import numpy as np
import requests
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler

app = FastAPI(title="GAME. Recommendation API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

RAWG_API_KEY = os.getenv("RAWG_API_KEY", "").strip()
RAWG_BASE_URL = "https://api.rawg.io/api"


class RecommendRequest(BaseModel):
    genres: List[str] = []
    tags: List[str] = []
    keywords: List[str] = []
    ordering: str = "-metacritic"
    top_k: int = 6


def require_api_key() -> str:
    if not RAWG_API_KEY or RAWG_API_KEY == "YOUR_RAWG_API_KEY":
        raise HTTPException(
            status_code=503,
            detail="RAWG_API_KEY 환경 변수가 설정되지 않았습니다.",
        )
    return RAWG_API_KEY


def normalize_rawg_game(item: dict) -> dict:
    return {
        "id": item.get("id"),
        "name": item.get("name", "Unknown Title"),
        "released": item.get("released") or "",
        "metacritic": item.get("metacritic") or 0,
        "rating": item.get("rating") or 0.0,
        "background_image": item.get("background_image") or "",
        "genres": [g.get("slug", "") for g in item.get("genres", []) if g.get("slug")],
        "tags": [t.get("slug", "") for t in item.get("tags", [])[:15] if t.get("slug")],
        "developers": [d.get("name", "") for d in item.get("developers", []) if d.get("name")],
        "description": item.get("description_raw") or "",
    }


def query_rawg_games(
    api_key: str,
    genres: Optional[List[str]] = None,
    tags: Optional[List[str]] = None,
    ordering: str = "-metacritic",
    page: int = 1,
    page_size: int = 40,
) -> List[dict]:
    params = {
        "key": api_key,
        "dates": "2015-01-01,2026-12-31",
        "ordering": ordering,
        "page": page,
        "page_size": page_size,
    }
    if genres:
        params["genres"] = ",".join(genres[:3])
    if tags:
        params["tags"] = ",".join(tags[:3])

    res = requests.get(f"{RAWG_BASE_URL}/games", params=params, timeout=10)
    res.raise_for_status()
    return [normalize_rawg_game(g) for g in res.json().get("results", [])]


def fetch_candidates_with_relaxation(req: RecommendRequest) -> List[dict]:
    api_key = require_api_key()
    seen = {}

    def add_items(items: List[dict]):
        for item in items:
            if item["id"] not in seen:
                seen[item["id"]] = item

    # 1단계: 장르 + 태그 동시 필터
    if req.genres or req.tags:
        add_items(query_rawg_games(api_key, req.genres, req.tags, req.ordering, page_size=40))

    # 2단계: 후보가 부족하면 장르만으로 완화
    if len(seen) < req.top_k and req.genres:
        add_items(query_rawg_games(api_key, req.genres, None, req.ordering, page_size=40))

    # 3단계: 그래도 부족하면 태그만으로 완화
    if len(seen) < req.top_k and req.tags:
        add_items(query_rawg_games(api_key, None, req.tags, req.ordering, page_size=40))

    # 4단계: 최종 안전망 (전체 인기순)
    if len(seen) < req.top_k:
        add_items(query_rawg_games(api_key, None, None, req.ordering, page_size=40))

    return list(seen.values())


def rank_games_with_sklearn(games: List[dict], req: RecommendRequest) -> List[dict]:
    """Scikit-learn(TfidfVectorizer + MinMaxScaler + cosine_similarity) 기반 5단계 취향 랭킹"""
    if not games:
        return []

    corpus = [" ".join(g["genres"] + g["tags"]) for g in games]
    user_tokens = req.genres + req.tags + req.keywords
    user_query = " ".join(user_tokens).strip() or "action adventure singleplayer"

    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(corpus + [user_query])
    text_sim = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1]).flatten()

    numeric_features = np.array(
        [[g["metacritic"] or 75, g["rating"] or 4.0] for g in games],
        dtype=float,
    )
    if len(games) > 1:
        scaler = MinMaxScaler()
        scaled_num = scaler.fit_transform(numeric_features)
    else:
        scaled_num = np.ones_like(numeric_features)

    quality_score = 0.6 * scaled_num[:, 0] + 0.4 * scaled_num[:, 1]
    final_scores = 0.75 * text_sim + 0.25 * quality_score

    ranked = []
    for idx, game in enumerate(games):
        enriched = dict(game)
        # 60~99% 구간으로 보기 좋게 정규화
        score_pct = min(99.0, max(60.0, round(60.0 + float(final_scores[idx]) * 39.0, 1)))
        enriched["match_score"] = score_pct
        ranked.append(enriched)

    ranked.sort(key=lambda x: (x["match_score"], x["metacritic"], x["rating"]), reverse=True)
    return ranked[: req.top_k]


@app.post("/api/recommend")
def recommend_games(req: RecommendRequest):
    try:
        candidates = fetch_candidates_with_relaxation(req)
        ranked = rank_games_with_sklearn(candidates, req)
        return {"source": "rawg_api", "count": len(ranked), "results": ranked}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"RAWG API 호출 실패: {str(e)}")


@app.get("/api/explore")
def explore_games(
    genres: Optional[str] = None,
    tags: Optional[str] = None,
    page: int = 1,
    page_size: int = 12,
):
    api_key = require_api_key()
    genre_list = [g for g in (genres or "").split(",") if g]
    tag_list = [t for t in (tags or "").split(",") if t]
    try:
        games = query_rawg_games(api_key, genre_list, tag_list, "-metacritic", page=page, page_size=page_size)
        return {"source": "rawg_api", "page": page, "results": games}
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"RAWG API 호출 실패: {str(e)}")


@app.get("/api/games/{game_id}")
def get_game_detail(game_id: int):
    api_key = require_api_key()
    try:
        detail_res = requests.get(f"{RAWG_BASE_URL}/games/{game_id}", params={"key": api_key}, timeout=10)
        detail_res.raise_for_status()
        game = normalize_rawg_game(detail_res.json())

        shot_res = requests.get(
            f"{RAWG_BASE_URL}/games/{game_id}/screenshots",
            params={"key": api_key},
            timeout=10,
        )
        shots = shot_res.json().get("results", []) if shot_res.ok else []
        screenshot = shots[0]["image"] if shots else game["background_image"]
        return {"source": "rawg_api", "game": game, "screenshot": screenshot}
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"RAWG 상세 조회 실패: {str(e)}")