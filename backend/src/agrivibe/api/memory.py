"""Memory management endpoints (Case 4: DELETE /memory/{user_id})."""

from fastapi import APIRouter, Request

router = APIRouter(tags=["memory"])


@router.get("/memory/{user_id}")
def get_farmer_memory(user_id: str, request: Request) -> dict:
    """Returns what AgriVibe currently remembers for `user_id`."""
    store = getattr(request.app.state, "store", None)
    if store is None:
        return {"user_id": user_id, "farm": None}
    saved = store.get(("farmers", user_id), "farm")
    return {"user_id": user_id, "farm": saved.value if saved else None}


@router.delete("/memory/{user_id}")
def delete_farmer_memory(user_id: str, request: Request) -> dict[str, str]:
    """Deletes everything saved in long-term memory for `user_id`."""
    store = getattr(request.app.state, "store", None)
    if store is not None:
        store.delete(("farmers", user_id), "farm")
    return {"status": "deleted", "user_id": user_id}
