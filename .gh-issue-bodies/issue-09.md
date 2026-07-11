Add paid subscription plans so the product can generate revenue.

**Acceptance criteria**
- Free tier: 10 analyses/month, no code generation, no quality report
- Pro tier ($9/month): unlimited analyses + code generation + quality report
- `POST /billing/checkout` creates a Stripe checkout session
- Webhook handler for subscription lifecycle events (created, cancelled, renewed)
- User plan stored in database and checked on every API call
- Use Stripe test mode during development
