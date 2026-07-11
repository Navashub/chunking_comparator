Build a simple frontend so non-developers can use the tool without curl or Swagger.

**Acceptance criteria**
- Drag and drop file upload supporting `.txt`, `.pdf`, `.docx`, `.md`
- Displays recommendation with confidence score and plain-English reason
- Shows score table comparing all 5 strategies
- Download generated code as a `.py` file
- Built with Next.js + Tailwind CSS
- Connects to the FastAPI backend via environment variable `NEXT_PUBLIC_API_URL`
