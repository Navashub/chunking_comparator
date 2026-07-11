Enforce plan-based usage limits so the free tier is bounded.

**Acceptance criteria**
- Free tier: 10 document analyses per month
- Pro tier: unlimited
- `429` response with a clear human-readable message when limit is exceeded
- Usage tracked in database per user per calendar month
- Limit check runs before any file processing
