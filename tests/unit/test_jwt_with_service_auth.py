"""AUTH_MODE=jwt accepting both user JWTs and backend system calls."""

from __future__ import annotations

import time
import uuid

import pytest
from jose import jwt as jose_jwt

from app.core.config import AuthMode, Settings
from app.core.exceptions import AuthenticationError
from app.core.security import (
    JWTAuthProvider,
    JWTWithServiceAuthProvider,
    get_auth_provider,
    require_trusted_backend,
)

SECRET = "test-access-token-secret"
SERVICE_TOKEN = "test-internal-service-token"


def _settings(**overrides) -> Settings:
    values = dict(
        AUTH_MODE=AuthMode.jwt,
        JWT_SECRET=SECRET,
        JWT_ADULT_ELIGIBLE_CLAIM="adultEligible",
        JWT_ENTITLED_CLAIM="isSubscribed",
        INTERNAL_SERVICE_TOKEN=SERVICE_TOKEN,
    )
    values.update(overrides)
    return Settings(_env_file=None, **values)


def _user_jwt(user_id: str) -> str:
    return jose_jwt.encode(
        {
            "id": user_id,
            "adultEligible": True,
            "isSubscribed": True,
            "exp": int(time.time()) + 300,
        },
        SECRET,
        algorithm="HS256",
    )


def test_provider_selection() -> None:
    assert isinstance(get_auth_provider(_settings()), JWTWithServiceAuthProvider)
    assert isinstance(get_auth_provider(_settings(INTERNAL_SERVICE_TOKEN="")), JWTAuthProvider)


async def test_user_jwt_still_works_for_chat() -> None:
    user_id = str(uuid.uuid4())
    auth = await get_auth_provider(_settings()).authenticate(
        {"authorization": f"Bearer {_user_jwt(user_id)}"}
    )
    assert str(auth.user_id) == user_id
    assert auth.adult_eligible and auth.allows("chat")


async def test_service_token_is_a_trusted_backend_call() -> None:
    user_id = str(uuid.uuid4())
    auth = await get_auth_provider(_settings()).authenticate(
        {
            "authorization": f"Bearer {SERVICE_TOKEN}",
            "x-backend-user-id": user_id,
            "x-backend-ai-features": "proactive,story_context",
        }
    )
    require_trusted_backend(auth)
    assert str(auth.user_id) == user_id
    assert auth.allows("proactive") and not auth.allows("chat")


@pytest.mark.parametrize("credential", ["user_jwt", "wrong-token", ""])
async def test_backend_headers_require_the_service_token(credential: str) -> None:
    token = _user_jwt(str(uuid.uuid4())) if credential == "user_jwt" else credential
    with pytest.raises(AuthenticationError):
        await get_auth_provider(_settings()).authenticate(
            {"authorization": f"Bearer {token}", "x-backend-user-id": str(uuid.uuid4())}
        )


async def test_service_token_without_user_header_is_rejected() -> None:
    with pytest.raises(AuthenticationError):
        await get_auth_provider(_settings()).authenticate(
            {"authorization": f"Bearer {SERVICE_TOKEN}"}
        )
