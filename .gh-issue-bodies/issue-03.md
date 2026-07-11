Use the Anthropic API to generate document-specific inline comments in the generated code.

**Acceptance criteria**
- Generated code includes comments explaining WHY this strategy was chosen for this document
- Comments reference actual signals detected (e.g. `# 6 headers detected — using markdown_aware`)
- Falls back to static comments gracefully if the API call fails
- API key stored in environment variable `ANTHROPIC_API_KEY`
