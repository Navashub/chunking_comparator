Add sign up, log in, and API key issuance so usage can be tracked per user.

**Acceptance criteria**
- `POST /auth/register` — create account
- `POST /auth/login` — returns JWT
- All `POST` endpoints require `Authorization: Bearer <token>` header
- Each user receives an API key on registration
- Unauthenticated requests return `401`
- Use Supabase as the auth provider — do not build auth from scratch
