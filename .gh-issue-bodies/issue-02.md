Each chunking strategy needs its own parameterized code template.

**Acceptance criteria**
- One template per strategy (5 total)
- Templates accept parameters: chunk_size, overlap, file_path injected at generation time
- Semantic template includes the sentence-transformers swap comment
- Each template includes a `__main__` block so it runs standalone
