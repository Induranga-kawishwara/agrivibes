"""What AgriVibe remembers about a farmer, and the right to have it deleted (Case 4)."""

from fastapi import APIRouter, Request

router = APIRouter(tags=["memory"])


def _namespace(user_id: str) -> tuple[str, str]:
    return ("farmers", user_id)


@router.get("/memory/{user_id}")
def get_farmer_memory(user_id: str, request: Request) -> dict:
    """Returns what AgriVibe remembers for `user_id`: the saved farm (field, crop, variety, sowing date)."""
    store = getattr(request.app.state, "store", None)
    saved = store.get(_namespace(user_id), "farm") if store is not None else None
    return {"user_id": user_id, "farm": saved.value if saved else None}


@router.delete("/memory/{user_id}")
def delete_farmer_memory(user_id: str, request: Request) -> dict:
    """Deletes everything saved under `user_id`. Other farmers are not touched."""
    store = getattr(request.app.state, "store", None)
    deleted = 0
    if store is not None:
        for item in store.search(_namespace(user_id), limit=1000):
            store.delete(item.namespace, item.key)
            deleted += 1
    return {"status": "deleted", "user_id": user_id, "items_deleted": deleted}
