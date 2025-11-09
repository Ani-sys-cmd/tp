# simple mock API for demo purposes
from fastapi import FastAPI, Response, status
from pydantic import BaseModel
from typing import Optional, Dict, Any
import itertools

app = FastAPI(title="Mock Target Server (demo)")

# simple in-memory id generator + store
_id_counter = itertools.count(1)
_STORE: Dict[int, Dict[str, Any]] = {}

class UserCreate(BaseModel):
    name: str
    email: Optional[str] = None

@app.post("/users")
def create_user(payload: UserCreate, response: Response):
    """
    Create a user and return 201 Created (with a JSON body containing id).
    This mock returns 201 to match generated tests that expect 201.
    """
    new_id = next(_id_counter)
    obj = {"id": new_id, "name": payload.name, "email": payload.email}
    _STORE[new_id] = obj
    response.status_code = status.HTTP_201_CREATED
    return obj

@app.get("/users/{user_id}")
def get_user(user_id: int):
    """
    Return user if exists else 404.
    """
    u = _STORE.get(user_id)
    if not u:
        return {"detail": "not found"}, status.HTTP_404_NOT_FOUND
    return u

@app.get("/users")
def list_users():
    """
    List users.
    """
    return list(_STORE.values())

@app.delete("/reset")
def reset_store():
    """
    Reset mock store (useful for tests).
    """
    global _STORE, _id_counter
    _STORE = {}
    _id_counter = itertools.count(1)
    return {"ok": True}
