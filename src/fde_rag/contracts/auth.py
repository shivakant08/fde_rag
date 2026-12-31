from dataclasses import dataclass

@dataclass(frozen=True)
class AuthContext:
    """Verified caller identity; never construct from untrusted request payloads."""

    user_id: str
    tenant_id: str
    roles: frozenset[str]

    def __post_init__(self)->None:
        if not self.user_id.strip() or not self.tenant_id.strip() or not self.roles:
            raise PermissionError("AuthContext requires non-empty user_id, tenant_id, and roles.")

    def allows(self, allowed_roles: set[str] | frozenset[str])->bool:
        return bool(self.roles & allowed_roles)


